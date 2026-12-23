"""Shared, offline gfx906 AMDHSA snapshot, ISA counters and occupancy arithmetic."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import re
import struct
import subprocess

import msgpack

OBJDUMPS = (Path('/opt/rocm/llvm/bin/llvm-objdump'), Path.home() / 'therock-7.12/bin/llvm-objdump')
SPECS = Path(__file__).resolve().parents[1] / 'specs'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_map(pairs):
    result = {}
    for key, value in pairs:
        require(isinstance(key, str) and key not in result, f'invalid or duplicate key: {key}')
        result[key] = value
    return result


def sealed_hw(path):
    # Never trust a lock next to a caller-supplied path. Hash and parse the same bytes.
    lock = json.loads((SPECS / 'LOCKFILE.json').read_bytes(), object_pairs_hook=unique_map)
    rel = 'hw/3x_mi50_gfx906.json'
    expected = lock['files'][rel]
    require(not path.is_symlink() and path.resolve() == SPECS / rel, 'unsealed HW path')
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    require(len(raw) == expected['bytes'] and digest == expected['sha256_raw'], 'HW SHA-256 mismatch')
    hw = json.loads(raw, object_pairs_hook=unique_map)
    canon = json.dumps(hw, sort_keys=True, separators=(',', ':')).encode()
    require(sha256(canon).hexdigest() == expected['sha256_canonical'] and
            (hw['spec_type'], hw['spec_id'], hw['arch']) == ('hardware', path.stem, 'gfx906'),
            'invalid HW seal or identity')
    return hw, digest


def unpack_metadata(data):
    return msgpack.unpackb(data, raw=False, object_pairs_hook=unique_map)


def metadata_note(raw):
    pos, notes = 0, []
    while pos < len(raw):
        namesz, descsz, kind = struct.unpack_from('<III', raw, pos)
        pos += 12
        owner = raw[pos:pos + namesz]
        pos += (namesz + 3) & ~3
        desc = raw[pos:pos + descsz]
        pos += (descsz + 3) & ~3
        require(pos <= len(raw), 'truncated ELF note')
        if owner == b'AMDGPU\0' and kind == 32:
            notes.append(unpack_metadata(desc))
    require(len(notes) == 1, 'expected one NT_AMDGPU_METADATA note')
    return notes[0]


def tools(blob):
    """Both tools inspect a private copy, never reopen the caller's filename."""
    objdump = next((p for p in OBJDUMPS if os.access(p, os.X_OK)), None)
    require(objdump, 'llvm-objdump not found')
    with os.fdopen(os.memfd_create('offline.hsaco'), 'wb') as f:
        f.write(blob)
        f.flush()
        def run(*cmd):
            p = subprocess.run([*cmd, f'/proc/self/fd/{f.fileno()}'], pass_fds=(f.fileno(),),
                               capture_output=True, text=True, timeout=60, env={**os.environ, 'LC_ALL': 'C'})
            require(not p.returncode and not p.stderr.strip(), p.stderr.strip() or 'ELF tool failed')
            return p.stdout
        return run('readelf', '-WhSls'), run(objdump, '-dz', '-j', '.text', '--mcpu=gfx906')


def section(header, name, kind, blob):
    rows = re.findall(r'^\s*\[\s*(\d+)\]\s+' + re.escape(name) + r'\s+' + kind +
                      r'\s+(\w+)\s+(\w+)\s+(\w+)\s+\w+\s+(\S+)', header, re.M)
    require(len(rows) == 1, f'expected one {name} section')
    index, addr, off, size, flags = rows[0]
    addr, off, size = int(addr, 16), int(off, 16), int(size, 16)
    require(size and off + size <= len(blob) and 'A' in flags and ('X' in flags) == (name == '.text'),
            f'bad {name} coverage/flags')
    # A section header must not redirect verification to bytes the loader will not use.
    segment = 'NOTE' if kind == 'NOTE' else 'LOAD'
    segments = re.findall(r'^\s*' + segment + r'\s+(\w+)\s+(\w+)\s+\w+\s+(\w+)', header, re.M)
    mappings = [(int(o, 16), int(v, 16), int(n, 16)) for o, v, n in segments]
    require(sum(o <= off and off + size <= o+n and off-o == addr-v for o, v, n in mappings) == 1,
            f'{name} segment mapping mismatch')
    return index, addr, blob[off:off+size]


INSN = re.compile(r'^\s*([a-z][\w.]*)\b(.*?)//\s*([0-9a-f]+):\s*((?:[0-9a-f]{8}\b[ \t]*)+)', re.I)


def decode(asm):
    instructions = {}
    for line in asm.splitlines():
        m = INSN.match(line)
        if m:
            op, operands, pc, words = m.groups()
            raw = b''.join(bytes.fromhex(word)[::-1] for word in words.split())
            addr = int(pc, 16)
            require(addr not in instructions, 'duplicate decoded PC')
            instructions[addr] = op, operands.strip(), raw
    return instructions


def descriptor(k, data, addr, entry, absolute, padding, xnack):
    name = k['.name']
    lds, private, args, relative = struct.unpack_from('<III4xq', data)
    rsrc1, rsrc2, properties = struct.unpack_from('<IIH', data, 48)
    require(addr + relative == entry, f'{name}: descriptor entry mismatch')
    for field, value in [('.group_segment_fixed_size', lds), ('.private_segment_fixed_size', private),
                         ('.kernarg_segment_size', args)]:
        require(type(k[field]) is int and k[field] == value, f'{name}: descriptor {field} mismatch')
    require(k['.uses_dynamic_stack'] is False and not (properties & (1 << 11)) and
            not absolute.get(name + '.has_dyn_sized_stack'), f'{name}: dynamic stack forbidden')
    require(k['.wavefront_size'] == 64 and not (properties & (1 << 10)), f'{name}: expected wave64')
    for field in ('.vgpr_count', '.sgpr_count', '.vgpr_spill_count', '.sgpr_spill_count',
                  '.max_flat_workgroup_size', '.kernarg_segment_align'):
        require(type(k[field]) is int and k[field] >= 0, f'{name}: invalid {field}')
    v, s = k['.vgpr_count'], k['.sgpr_count']
    require(0 < v <= 256 and 0 < s <= 104, f'{name}: invalid register usage')
    # GCN3-5 RSRC1 encodes SGPRs in units of *8*. Physical allocation rounds to 16.
    av, ass = 4*((rsrc1 & 63)+1), 8*(((rsrc1 >> 6) & 15)+1)
    require(av >= v and ass >= s and ass <= 104, f'{name}: COMPUTE_PGM_RSRC1 underallocation')
    # LLVM can deliberately reserve extra blocks (e.g. waves-per-EU). Only admit
    # such reservations with an explicit object-digest-bound allocation record.
    expected = padding.get(name, [rounded(v, 4), rounded(s, 8)])
    require([av, ass] == expected, f'{name}: COMPUTE_PGM_RSRC1 allocation {[av, ass]} != {expected}')
    # In unstripped gfx9 objects LLVM emits absolute usage symbols. Count
    # special SGPR pairs through the highest enabled pair (VCC/XNACK/FLAT).
    extra = 6 if absolute.get(name+'.uses_flat_scratch') else 4 if xnack else 2 if absolute.get(name+'.uses_vcc') else 0
    require(absolute.get(name+'.num_vgpr', v) == v and
            absolute.get(name+'.numbered_sgpr', s-extra) + extra == s,
            f'{name}: register symbols disagree with note')
    required = k.get('.reqd_workgroup_size')
    maximum = k['.max_flat_workgroup_size']
    require(0 < maximum <= 1024 and (required is None or (len(required) == 3 and
            all(type(n) is int and n > 0 for n in required) and prod(required) <= maximum)),
            f'{name}: invalid workgroup metadata')
    hidden, end = None, 0
    for a in k['.args']:
        start, size, kind = a['.offset'], a['.size'], a['.value_kind']
        require(type(start) is int and type(size) is int and size > 0 and end <= start and
                start + size <= args and isinstance(kind, str), f'{name}: invalid kernarg layout')
        end = start + size
        if kind == 'hidden_block_count_x':
            require(hidden is None and size == 4 and start % 4 == 0, f'{name}: invalid hidden X')
            hidden = start
    return dict(name=name, vgpr_count=v, sgpr_count=s, allocated_vgpr=av, encoded_sgpr=ass,
                allocated_sgpr=rounded(ass, 16), vgpr_spill_count=k['.vgpr_spill_count'],
                sgpr_spill_count=k['.sgpr_spill_count'], lds_bytes=lds, scratch_bytes=private,
                kernarg_bytes=args, hidden_block_count_x_offset=hidden, dynamic_stack=False,
                kernarg_layout=k['.args'], kernarg_align=k['.kernarg_segment_align'],
                wavefront_size=64, required_workgroup_size=required, max_flat_workgroup_size=maximum,
                descriptor_sha256=sha256(data).hexdigest(), compute_pgm_rsrc1=rsrc1, compute_pgm_rsrc2=rsrc2)


def snapshot(path):
    blob = Path(path).read_bytes()
    digest = sha256(blob).hexdigest()
    header, asm = tools(blob)
    for field, value in [('Class', 'ELF64'), ('Data', '.*little endian'), ('OS/ABI', 'AMD HSA'),
                         ('Type', 'DYN'), ('Machine', 'AMD GPU'), ('Flags', r'.*\bgfx906\b')]:
        require(re.search(r'^\s*' + field + r':\s+' + value, header, re.M), f'not gfx906 HSA ({field})')
    _, _, note = section(header, '.note', 'NOTE', blob)
    meta = metadata_note(note)
    require(meta['amdhsa.target'].split(':')[0] == 'amdgcn-amd-amdhsa--gfx906', 'wrong metadata target')
    text_idx, base, text = section(header, '.text', 'PROGBITS', blob)
    kd_idx, va, rodata = section(header, '.rodata', 'PROGBITS', blob)
    require(header.count("Symbol table '.dynsym'") == 1, 'expected a dynamic symbol table')
    dyn = header.split("Symbol table '.dynsym'", 1)[1].split('Symbol table', 1)[0]
    xnack = bool(re.search(r'Flags:.*\bxnack (?:any|on)\b', header))
    rows = re.findall(r'^\s*\d+:\s+(\w+)\s+(\w+)\s+(FUNC|OBJECT)\s+\S+\s+\S+\s+(\d+)\s+(\S+)', dyn, re.M)
    symbols = unique_map((n, (t, i, int(a,16), int(s,0))) for a,s,t,i,n in rows)
    absolute = unique_map((n, int(a,16)) for a,n in re.findall(
        r'^\s*\d+:\s+(\w+)\s+\d+\s+NOTYPE\s+LOCAL\s+DEFAULT\s+ABS\s+(\S+)', header, re.M))
    kernels = unique_map((k['.name'], k) for k in meta['amdhsa.kernels'])
    require(kernels and {n+'.kd' for n in kernels} == {n for n in symbols if n.endswith('.kd')},
            'descriptor inventory mismatch')
    ins = decode(asm)
    cursor = base
    for pc, (_, _, raw) in ins.items():
        require(cursor == pc and text[pc-base:pc-base+len(raw)] == raw, f'ISA coverage at {cursor:x}')
        cursor += len(raw)
    require(cursor == base + len(text), 'incomplete .text disassembly')
    padding = json.loads(Path(__file__).with_name('gfx906_reservations.json').read_bytes(),
                         object_pairs_hook=unique_map).get(digest, {})
    entries, seen, end = [], set(), base
    for name in sorted(kernels, key=lambda n: symbols[n][2]):
        k = kernels[name]
        t, idx, lo, size = symbols[name]
        hi = lo + size
        require(t == 'FUNC' and idx == text_idx and lo >= end and size > 0 and lo in ins and
                (hi in ins or hi == cursor), f'invalid or overlapping function {name}')
        end = hi
        require(k['.symbol'] == name+'.kd', f'wrong descriptor symbol for {name}')
        t, idx, addr, count = symbols[k['.symbol']]
        require(t == 'OBJECT' and idx == kd_idx and count == 64 and addr % 64 == 0 and
                va <= addr <= va+len(rodata)-64 and addr not in seen, f'invalid descriptor {name}')
        seen.add(addr)
        r = descriptor(k, rodata[addr-va:addr-va+64], addr, lo, absolute, padding, xnack)
        mix, hist = instruction_mix(ins, lo, text[lo-base:hi-base])
        entries.append(dict(**r, text_address=lo, symbol_bytes=size, text_bytes=size,
                            text_section_bytes=len(text), instruction_mix=mix, opcode_histogram=hist))
    return dict(hsaco=Path(path).name, sha256=digest, text_section_bytes=len(text), kernels=entries)


VMEM = ('global_', 'buffer_', 'tbuffer_', 'flat_', 'scratch_', 'image_')
COHERENT = re.compile(r'\b(?:glc|slc)\b')
MIX = '''vmem_x4_loads vmem_other_loads vmem_stores vmem_atomics lds_reads
lds_writes valu_dp4a valu_fma valu_other salu smem scalar_control s_waitcnt
s_waitcnt_vmcnt0 s_waitcnt_lgkmcnt0 s_barrier global_atomics_or_bar0_ops
coherent_vmem_candidates other'''.split()


def ds_range(op, raw):
    """Byte displacement and exclusive end at base zero, not a lane-address proof."""
    m = re.search(r'_(?:b|u|i)(8|16|32|64|96|128)(?:_|$)', op)
    require(m, f'unknown DS width {op}')
    width = int(m[1]) // 8
    if op.startswith(('ds_read2', 'ds_write2')):
        offset = max(raw[:2]) * width * (64 if 'st64' in op else 1)
    else:
        offset = int.from_bytes(raw[:2], 'little')
    return offset, offset + width


def instruction_mix(instructions, start, code):
    c = dict.fromkeys(MIX, 0)
    hazard = dict.fromkeys(('flat_*', 's_bfe_i64', 'v_mul_lo_u32'), 0)
    hist = Counter()
    offset = max_offset = max_end = 0
    while offset < len(code):
        pc = start + offset
        require(pc in instructions, f'undecoded instruction at 0x{pc:x}')
        op, args, raw = instructions[pc]
        require(raw and code[offset:offset+len(raw)] == raw, f'disassembly/ELF mismatch at 0x{pc:x}')
        offset += len(raw)
        hist[op] += 1
        if op.startswith('flat_'):
            hazard['flat_*'] += 1
        elif op in hazard:
            hazard[op] += 1
        key = 'other'
        if op.startswith(VMEM):
            if '_load_' in op or op.startswith(('image_sample', 'image_gather')):
                key = 'vmem_x4_loads' if '_load_dwordx4' in op else 'vmem_other_loads'
            elif '_store_' in op:
                key = 'vmem_stores'
            elif '_atomic_' in op:
                key = 'vmem_atomics'
            if key == 'vmem_atomics':
                c['global_atomics_or_bar0_ops'] += 1
            elif key != 'other' and len(set(COHERENT.findall(args))) == 2:
                c['coherent_vmem_candidates'] += 1
                c['global_atomics_or_bar0_ops'] += 1
        elif op.startswith(('ds_read', 'ds_write')) and 'gds' not in args.split():
            key = 'lds_reads' if op.startswith('ds_read') else 'lds_writes'
            displacement, end = ds_range(op, raw)
            max_offset, max_end = max(max_offset, displacement), max(max_end, end)
        elif op.startswith('v_'):
            if op == 'v_dot4_i32_i8':
                key = 'valu_dp4a'
            elif op.startswith(('v_fma_', 'v_mac_', 'v_mad_')):
                key = 'valu_fma'
            else:
                key = 'valu_other'
        elif op == 's_waitcnt':
            key = op
            imm = int.from_bytes(raw[:2], 'little')
            c['s_waitcnt_vmcnt0'] += (imm & 0xc00f) == 0
            c['s_waitcnt_lgkmcnt0'] += (imm & 0x0f00) == 0
        elif op == 's_barrier':
            key = op
        elif op.startswith('s_'):
            if raw[3] & 0xfc == 0xc0:
                key = 'smem'
                if op.startswith(('s_atomic_', 's_buffer_atomic_')):
                    c['global_atomics_or_bar0_ops'] += 1
            elif raw[3] == 0xbf and raw[2] >= 0x80:
                key = 'scalar_control'
            else:
                key = 'salu'
        c[key] += 1
    c.update(total_instructions=hist.total(), hazards=hazard, max_ds_offset=max_offset, max_ds_end=max_end)
    return c, dict(hist)


def missing_drains(c):
    if not c['s_waitcnt_vmcnt0'] and any(c[n] for n in ('vmem_x4_loads', 'vmem_other_loads', 'vmem_atomics', 'vmem_stores')):
        yield 'vm_waits'
    if not c['s_waitcnt_lgkmcnt0'] and (c['smem'] or c['lds_reads'] or c['lds_writes']):
        yield 'lgkm_waits'


def ratio(c):
    waits = c['s_waitcnt_vmcnt0']
    return Fraction(c['vmem_x4_loads'], waits) if waits else None


# Static dispatch evidence from Round 1 audit P1-5, not inferred from max_flat.
HOST_WG = {'vj_ds41_fitq_down_h128_m': 512, 'vj_ds41_fitq_t3_gu_m': 512,
           'vj_ds41_fitq_gu_bridge_m': 384, 'vj_ds41_fitq_w4_gu_act': 1024,
           'vj_ds41_verify_trunk_mega_pre': 192, 'vj_ds41_verify_trunk_mega_post': 256,
           'vj_verify_dense_v5_m12_q8': 192, 'vj_verify_dense_v5_m12_w4a8': 192}


def rounded(value, unit):
    return (value + unit - 1) // unit * unit


def occupancy(hw, vgpr):
    rows = [r for r in hw['vgpr_occupancy_table'] if r['vgpr_min'] <= vgpr <= r['vgpr_max']]
    require(len(rows) == 1, 'invalid VGPR occupancy bin')
    return rows[0]['waves_per_simd']


def residency(hw, vgpr, sgpr, lds, threads, dynamic=0):
    a = hw['isa_constants']
    require(all(type(n) is int and n >= 0 for n in (vgpr, sgpr, lds, dynamic, threads)) and
            0 < threads <= 1024 and vgpr and sgpr, 'invalid residency inputs')
    w = rounded(threads, a['wavefront_size']) // a['wavefront_size']
    v, s, l = rounded(vgpr, 4), rounded(sgpr, 16), rounded(lds + dynamic, 512)
    physical = min(10, a['vgpr_per_simd']//v, a['sgpr_per_simd']//s)
    limit = min(physical, occupancy(hw, v))
    groups = min(16, limit*a['simd_per_cu']//w)
    lds_groups = a['lds_bytes_per_cu']//l if l else 16
    resident = min(groups, lds_groups)
    physical_groups = min(16, physical*a['simd_per_cu']//w, lds_groups)
    cap = None
    if resident < groups:
        target = min(groups, max(resident + 1, (16 + w - 1)//w))
        candidate = a['lds_bytes_per_cu']//target//512*512 - dynamic
        if candidate >= 0:
            cap = candidate
    return dict(threads_per_wg=threads, waves_per_wg=w, resident_wgs=resident,
                waves_per_cu=resident*w, lds_target_bytes=cap, dynamic_lds_bytes=dynamic,
                vgpr_alloc=v, sgpr_alloc=s, lds_alloc=l, physical_register_waves_per_simd=physical,
                physical_waves_per_cu=physical_groups*w, register_waves_per_simd=limit)
