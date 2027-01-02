"""A launch on the simulated card: launch(code, name, args, grid, block, memory) -> forecast in us, optional real results. Uses emu.so."""
import ctypes as C
import functools
import json
import os
import resource
import struct
import subprocess
import threading

import numpy as np

import isa

HERE = os.path.dirname(os.path.abspath(__file__))
PAR = ['clock', 'launch', 'group', 'group_wave', 'dram', 'l2', 'l1', 'lat_l1', 'lat_l2', 'lat_dram', 'lat_lds', 'lat_sm', 'lat_sm_miss', 'branch', 'fetch', 'valu_gap', 'valu_cost', 'cus', 'l2_bytes', 'l2_ways', 'ta', 'first', 'lat_salu', 'skew', 'lds_gap', 'vm_gap', 'chan', 'chan_shift', 'chan_hash', 'l2chan', 'tlb', 'tlb_page', 'tlb_miss', 'l1_plain', 'l2_shift', 'l2_hash', 'fair', 'sm_port', 'sm_miss', 'sm_ways', 'sm_map', 'sm_bytes', 'sm_ret', 'sm_line']
# cycles at 1725 MHz unless stated. launch, group: launch bench; valu_cost, local memory: ops1.log; dram 897 GB/s and 2 x that from L2: per card
DEFAULT = dict(clock=1725., launch=1.27, group=0., group_wave=.72e-3, dram=560., l2=1200., l1=64., lat_l1=145, lat_l2=245, lat_dram=545, lat_lds=64, lat_sm=45, lat_sm_miss=190,
               branch=16, fetch=0, valu_gap=5, valu_cost=1.06, cus=60, l2_bytes=4194304, l2_ways=16, ta=4, first=100, lat_salu=0, skew=0, lds_gap=8, vm_gap=8, chan=32, chan_shift=6, chan_hash=1, l2chan=16, tlb=0, tlb_page=12, tlb_miss=3, l1_plain=0, l2_shift=-1, l2_hash=-1, fair=0, sm_port=0, sm_miss=0, sm_ways=4, sm_map=0, sm_bytes=0, sm_ret=0, sm_line=0)
OUT = ['us', 'alu', 'lds', 'dram_b', 'l2_b', 'l1_b', 'vmem', 'start_us', 'instr', 'at_once', 'waves_simd', 'stall_mem', 'stall_lds', 'ta', 'tlb_miss', 'sm_lines', 'sm_miss']


class Src(C.Structure):
    _fields_ = [('kind', C.c_uint8), ('neg', C.c_uint8), ('abs', C.c_uint8), ('sext', C.c_uint8), ('idx', C.c_int32), ('lo', C.c_uint32), ('hi', C.c_uint32)]


class Op(C.Structure):
    _fields_ = [(k, C.c_int32) for k in 'code pc size target na unit nbytes bits'.split()]+[('a', Src*6)]+[(k, C.c_int32) for k in 'offset offset0 offset1 glc idxen offen clamp dst_sel dst_keep'.split()] + \
        [('sel', C.c_int32*2)]+[(k, C.c_int32) for k in 'dpp opsel opsel_hi vm lgkm stride64 two isfloat'.split()]


class Seg(C.Structure):
    _fields_ = [('va', C.c_uint64), ('size', C.c_uint64), ('p', C.c_void_p), ('remote', C.c_uint64)]


class Launch(C.Structure):
    _fields_ = [('va', C.c_uint64*4), ('block', C.c_uint32*3), ('groups', C.c_uint32*3), ('lds', C.c_uint32), ('entry', C.c_uint32), ('nsg', C.c_uint32), ('at', C.c_int32*3), ('sg', C.c_uint32*32),
                ('pid', C.c_int32), ('dry', C.c_int32), ('threads', C.c_int32), ('vgpr', C.c_uint32), ('limit', C.c_uint64), ('first', C.c_uint32), ('count', C.c_uint32), ('stride', C.c_uint32), ('timed', C.c_uint32)]


def version():
    """fixed when this process starts: a folder published during a run must not relabel its results"""
    return VERSION


def _version():
    import hashlib
    h = hashlib.sha256(json.dumps(DEFAULT, sort_keys=True).encode())
    for f in ('emu.cpp', 'card.py', 'isa.py', 'record.py', 'fakekfd.cpp', 'fakehip.inc'):     # everything that can change a value, a time or a check
        h.update(open(f'{HERE}/{f}', 'rb').read())
    return h.hexdigest()[:12]


VERSION = _version()


def build():
    src, so = f'{HERE}/emu.cpp', f'{HERE}/emu.so'
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(['g++', '-O3', '-march=native', '-fno-math-errno', '-ffp-contract=off', '-shared', '-fPIC', '-std=c++20', '-o', so+'.new', src, '-lpthread'], check=True)
        os.replace(so+'.new', so)
    x = C.CDLL(so)
    x.emu_prog.restype = C.c_void_p
    assert x.emu_op_bytes() == C.sizeof(Op), 'emu.so and card.py disagree'
    return x


LIB = build()
DS = {k: n for n, k in enumerate('ds_add_u32 ds_sub_u32 ds_rsub_u32 ds_inc_u32 ds_dec_u32 ds_min_i32 ds_max_i32 ds_min_u32 ds_max_u32 ds_and_b32 ds_or_b32 ds_xor_b32 ds_mskor_b32 ds_cmpst_b32 ds_cmpst_f32 ds_min_f32 ds_max_f32 ds_add_f32 ds_wrxchg_b32'.split())}
UNIT = dict(salu=0, valu=1, lds=2, load=3, store=4, atomic=5, smem=6, wait=7, branch=8, barrier=9, end=10, nop=11)
REL = {'eq': 0, 'ne': 1, 'lg': 1, 'neq': 1, 'nlg': 0, 'gt': 2, 'ge': 3, 'lt': 4, 'le': 5, 'ngt': 6, 'nge': 7, 'nlt': 8, 'nle': 9, 'u': 10, 'o': 11}
TYPE = {'u32': 0, 'i32': 1, 'f32': 2, 'u64': 3, 'i64': 4, 'u16': 5, 'i16': 6}


def sel(x):
    return 0 if x in (None, 'DWORD', True) else 1+int(x[-1]) if x.startswith('BYTE') else 5+int(x[-1])


def flags(x):
    return sum(int(t) << k for k, t in enumerate(x.strip('[]').split(',')))


def dpp_map(m):
    # -1: source lane does not exist, value 0 (bound_ctrl:0 written). -2: lane switched off, keeps its old value
    # (row_mask, bank_mask, or source lane does not exist without bound_ctrl).
    n = np.arange(64)
    r = dpp_source(m)
    if 'bound_ctrl' not in m:
        r = np.where(r < 0, -2, r)
    rows, banks = int(str(m.get('row_mask', '0xf')), 16), int(str(m.get('bank_mask', '0xf')), 16)
    return np.where((rows >> (n//16) & 1) & (banks >> (n % 4) & 1), r, -2)


def dpp_source(m):
    n = np.arange(64)
    if 'quad_perm' in m:
        return n//4*4+np.array([int(t) for t in m['quad_perm'].strip('[]').split(',')])[n % 4]
    k = next(k for k in m if k.startswith(('row_', 'wave_')) and k != 'row_mask')
    s, row, p = int(m[k]) if m[k] is not True else 0, n//16*16, n % 16
    zero = lambda idx, ok: np.where(ok, idx, -1)
    return {'row_shr': lambda: zero(row+p-s, p >= s), 'row_shl': lambda: zero(row+p+s, p+s < 16), 'row_ror': lambda: row+(p-s) % 16, 'row_mirror': lambda: row+15-p, 'row_half_mirror': lambda: n ^ 7,
            'wave_shl': lambda: zero(n+1, n < 63), 'wave_shr': lambda: zero(n-1, n > 0), 'wave_rol': lambda: (n+1) % 64, 'wave_ror': lambda: (n-1) % 64, 'row_bcast': lambda: zero(row-1, row > 0) if s == 15 else zero(0*n+31, n > 31)}[k]()


def swizzle(text):
    import re
    t, n = re.search(r'offset:(.*)$', text)[1], np.arange(64)
    q = re.findall(r'-?\d+', t)
    if t.startswith('swizzle(QUAD_PERM'):
        return n//4*4+np.array([int(z) for z in q[:4]])[n % 4]
    if t.startswith('swizzle(BITMASK_PERM'):
        i = n.copy()
        for b, z in enumerate(reversed(re.search(r'"(\w+)"', t)[1])):
            i = i & ~(1 << b) if z == '0' else i | 1 << b if z == '1' else i ^ 1 << b if z == 'i' else i
        return i
    if t.startswith('swizzle(BROADCAST'):
        return n//int(q[0])*int(q[0])+int(q[1])
    if t.startswith('swizzle(SWAP'):
        return n ^ int(q[0])
    if t.startswith('swizzle(REVERSE'):
        return n ^ int(q[0])-1
    z = int(t.split()[0], 0)
    return n//4*4+np.array([z >> 2*b & 3 for b in range(4)])[n % 4] if z & 0x8000 else n & ~31 | ((n & (z & 31) | z >> 5 & 31) ^ z >> 10 & 31)


def compile_code(code):
    """Decoded instructions -> program for emu.so (cached on the code object)."""
    if hasattr(code, 'prog'):
        return code.prog
    import re
    ops, maps = (Op*len(code.ins))(), []
    for o, i in zip(ops, code.ins):
        b, m, a = i.base, i.mods, i.a
        o.pc, o.size, o.dpp, o.target, o.vm, o.lgkm = i.pc, i.size, -1, -1, 63, 15
        name, unit = b, 'salu' if b[0] == 's' else 'valu'
        if b == 's_waitcnt':
            w = {k: int(n) for k, n in re.findall(r'(\w+)cnt\((\d+)\)', a)}
            o.vm, o.lgkm, unit, a = w.get('vm', 63), w.get('lgkm', 15), 'wait', []
        elif b == 's_endpgm':
            unit = 'end'
        elif b == 's_barrier':
            unit = 'barrier'
        elif b.startswith(('s_nop', 's_setprio', 's_sethalt', 's_inst_prefetch', 's_sendmsg', 's_dcache', 's_sleep', 's_ttrace', 's_setreg', 's_icache')):
            name, unit, a = 's_nop', 'nop', []
        elif b.startswith(('s_load_', 's_buffer_load_')):
            o.nbytes, o.two, name, unit = 4*int(b.split('dword')[1].lstrip('x') or 1), 'buffer' in b, 's_load', 'smem'
            o.offset = int(m.get('offset', '0'), 0)
        elif b.startswith('s_store') or b.startswith('s_scratch'):
            name = '?'
        elif b == 's_branch' or b.startswith('s_cbranch'):
            unit = 'branch'
            o.target = code.at.get(i.pc+4+4*isa.signed(a[0][1], 16), -1)
        elif b.startswith(('ds_read', 'ds_write')):
            t = re.match(r'ds_(read|write)(2?)(st64)?_([biu])(\d+)(_d16)?(_hi)?$', b)
            if t:
                name, o.two, o.stride64, o.nbytes, o.bits = f'ds_{t[1]}', bool(t[2]), bool(t[3]), int(t[5])//8, (t[4] == 'i')+2*bool(t[6])+4*bool(t[7])
                o.offset, o.offset0, o.offset1 = (int(m.get(k, 0)) for k in ('offset', 'offset0', 'offset1'))
            unit = 'lds'
        elif b in ('s_memtime', 's_memrealtime'):
            name, o.offset = 's_memtime', b == 's_memrealtime'
        elif b.startswith('ds_') and b.replace('_rtn', '') in DS:
            name, unit, o.offset0, o.glc, o.offset = 'ds_atomic', 'lds', DS[b.replace('_rtn', '')], '_rtn' in b, int(m.get('offset', 0))
        elif b.startswith('ds_'):
            unit = 'lds'
            o.offset = int(m.get('offset', 0)) if str(m.get('offset', 0)).isdigit() else 0
            if b == 'ds_swizzle_b32':
                o.dpp = len(maps)
                maps.append(swizzle(i.text))
        elif b.startswith('buffer_wb'):
            name, unit, a = 's_nop', 'nop', []
        elif b.startswith(('global_', 'flat_', 'buffer_')):
            k = b.split('_')
            o.offset, o.glc, o.idxen, o.offen, o.two = int(m.get('offset', 0)), 'glc' in m, 'idxen' in m, 'offen' in m, k[0] == 'buffer'
            if k[1] == 'atomic':
                name, unit, o.nbytes = f'm_atomic_{k[2]}', 'atomic', 4
                if b.endswith('_x2') or k[0] == 'buffer':
                    name = '?'
            else:
                size = {'dwordx4': 16, 'dwordx3': 12, 'dwordx2': 8, 'dword': 4, 'ubyte': 1, 'sbyte': 1, 'ushort': 2, 'sshort': 2, 'short': 2, 'byte': 1}
                name, unit, o.nbytes = f'm_{k[1]}', k[1], size.get(k[2], 0)
                o.bits = (k[2] in ('sbyte', 'sshort'))+2*('d16' in b)+4*('hi' in k)
                if not o.nbytes or k[1] not in ('load', 'store'):
                    name, unit = '?', 'load'
        elif b[0] != 's' and b[0] != 'v' or b.startswith('v_interp'):
            name = '?'
        if b.startswith('v_cmp'):
            _, _, rel, ty = b.split('_')
            name, o.offset, o.bits = b.split('_')[0]+'_'+b.split('_')[1], REL.get(rel, 0), TYPE.get(ty, 0)
            if rel == 'class' and (ty == 'f32' or ty == 'f64' and not b.startswith('v_cmpx')):
                name = b
            elif ty == 'f64' and rel in REL and not b.startswith('v_cmpx'):
                name = 'v_cmp_f64'
            elif rel not in REL or ty not in TYPE:
                name = '?'
        if unit == 'valu':
            # which operands are 32-bit numbers with a sign bit; v_cndmask and v_mov have no type in their name and take neg and abs all the same
            o.isfloat = b in ('v_cndmask_b32', 'v_mov_b32') or b.endswith('f32') and not b.startswith('v_cvt_f64') or b.startswith('v_cvt') and b.endswith('_f32') or b == 'v_cvt_f16_f32'
            if b in ('v_dot2_f32_f16', 'v_dot2c_f32_f16', 'v_fma_mix_f32', 'v_cvt_f32_f16') or b.startswith('v_cvt_f32'):
                o.isfloat = 0
            if any(x[3] or x[4] is True for x in a[1:]) and not (o.isfloat or b.startswith('v_fma_mix') or b == 'v_cvt_f32_f16' or '_f64' in b) or b in ('v_cndmask_b32', 'v_mov_b32') and 'clamp' in m:
                name = '?'                       # a sign flag that nobody applies: stop instead of a wrong value
            if 'clamp' in m and not (o.isfloat and b != 'v_cvt_f16_f32' or b in ('v_fma_mix_f32', 'v_add_u32', 'v_sub_u32', 'v_subrev_u32')):
                name = '?'
            o.clamp, o.dst_sel, o.dst_keep = 'clamp' in m, sel(m.get('dst_sel')), m.get('dst_unused') == 'UNUSED_PRESERVE'
            o.sel[0], o.sel[1] = sel(m.get('src0_sel')), sel(m.get('src1_sel'))
            pk = b.startswith('v_pk_')
            o.opsel, o.opsel_hi = flags(m['op_sel']) if 'op_sel' in m else 0, flags(m['op_sel_hi']) if 'op_sel_hi' in m else (7 if pk else 0)
            if 'dpp' in i.op:
                o.dpp = len(maps)
                maps.append(dpp_map(m))
            if 'neg_lo' in m or 'neg_hi' in m or (o.sel[0] or o.sel[1]) and '_co_' in b or 'omod' in m or ('mul' in m or 'div' in m):
                name = '?'
            if b.endswith('_f16') and b != 'v_dot2_f32_f16' and any(x[3] or x[4] for x in a[1:]) and b not in ('v_fma_mixlo_f16', 'v_fma_mixhi_f16', 'v_cvt_f32_f16'):
                name = '?'
        o.unit, o.na = UNIT[unit], len(a)
        mix = b.startswith('v_fma_mix')
        for k, x in enumerate(a[:6]):
            s = o.a[k]
            s.neg, s.abs, s.sext = bool(x[3]), x[4] is True, x[4] == 'sext'
            if x[0] == 's':
                s.kind, s.idx, s.lo = 1, x[1], x[2]
            elif x[0] == 'v':
                s.kind, s.idx, s.lo = 2, x[1], x[2]
            elif x[0] == 'i':
                s.kind, s.lo, s.hi = 3, x[1] & 0xffffffff, 0xffffffff if x[1] < 0 else 0
            elif x[0] == 'f':
                half = b.endswith('_f16') and not mix or mix and o.opsel_hi >> k-1 & 1
                s.kind = 3
                s.lo = struct.unpack('<H', struct.pack('<e', x[1]))[0] if half else struct.unpack('<I', struct.pack('<f', x[1]))[0]
                if b.endswith(('f64', 'b64')) and not b.startswith('v_cvt_f64'):
                    s.lo, s.hi = 0, struct.unpack('<Q', struct.pack('<d', x[1]))[0] >> 32
            else:
                s.kind = {'scc': 4, 'src_scc': 4, 'vccz': 5, 'src_vccz': 5, 'execz': 6, 'src_execz': 6}.get(x[1], 0)
                if x[1] in ('src_shared_base', 'src_private_base'):
                    s.kind, s.lo, s.hi = 3, 0, 0x10000000 if 'shared' in x[1] else 0x20000000
        o.code = LIB.emu_code(name.encode())
    d = np.ascontiguousarray(np.array(maps, np.int8).reshape(-1, 64)) if maps else np.zeros((1, 64), np.int8)
    code.prog = C.c_void_p(LIB.emu_prog(ops, len(ops), d.ctypes.data_as(C.c_void_p), len(d)))
    return code.prog


_seen = [0.0, False]


def cards_busy():
    """A program holds memory on two or more cards: a whole-step run, whose timing our CPU load would disturb."""
    import glob, time
    if time.time()-_seen[0] > 2:
        busy = False
        for p in glob.glob('/sys/class/kfd/kfd/proc/*'):
            n = 0
            for f in glob.glob(p+'/vram_*'):
                try:
                    n += int(open(f).read()) > 1 << 28
                except (OSError, ValueError):
                    pass
            busy = busy or n > 1
        _seen[:] = [time.time(), busy]
    return _seen[1]


def wait_for_cards(limit=900):
    """Pause while such a run is on the cards, at most `limit` seconds. SIM_NOPAUSE=1 switches it off."""
    import time
    t = time.time()
    while not os.environ.get('SIM_NOPAUSE') and time.time()-t < limit and cards_busy():
        time.sleep(3)


MEMORY = dict(lock=threading.Lock(), n=0, old=None)


def memory_limited(f):
    """on 2026-12-25 one launch with a wrong grid took 45 GB and the whole PC with it: a launch may take SIM_MEM_GB (8) more than the process has, then it dies alone"""
    @functools.wraps(f)
    def g(*a, **k):
        with MEMORY['lock']:                     # launches may run in several threads: the first sets the limit, the last removes it
            if MEMORY['n'] == 0:
                MEMORY['old'] = old = resource.getrlimit(resource.RLIMIT_DATA)
                used = next(int(x.split()[1])*1024 for x in open('/proc/self/status') if x.startswith('VmData'))
                new = used+int(float(os.environ.get('SIM_MEM_GB', 8))*2**30)
                if old[0] == resource.RLIM_INFINITY or new < old[0]:
                    resource.setrlimit(resource.RLIMIT_DATA, (new, old[1]))
            MEMORY['n'] += 1
        try:
            return f(*a, **k)
        finally:
            with MEMORY['lock']:
                MEMORY['n'] -= 1
                if MEMORY['n'] == 0:
                    resource.setrlimit(resource.RLIMIT_DATA, MEMORY['old'])
    return g


@memory_limited
def launch(code, name, args, grid, block, segs=(), pid=0, par=None, lds_extra=0, dry=True, timed=True, threads=8, limit=20_000_000, base=None, save=None, gaps=None):
    """grid and block in work items; segs: (address, numpy array) or (address, size, address in process pid). Returns dict(us=..., ...)."""
    wait_for_cards()
    prog, kd = compile_code(code), code.kd[name]
    lds, scratch = struct.unpack_from('<II', kd)
    if scratch:
        raise NotImplementedError('kernel with scratch memory')
    most = code.max_block(name) if hasattr(code, 'max_block') else 0
    if most and block[0]*block[1]*block[2] > most:
        raise ValueError(f'{name}: groups of {block[0]*block[1]*block[2]} work items launched, compiled for at most {most} (.max_flat_workgroup_size): wrong values on the card')
    r1, r2, prop = struct.unpack_from('<IIH', kd, 48)
    a = Launch()
    if base is None:                             # constants next to the code
        base = 0x500000000000
        segs = list(segs)+[(base, code.image())]
    a.va[0] = base
    ka, dp = 0x700000000000, 0x710000000000
    s = []
    for bit, val in ((0, [0]*4), (1, [dp & 0xffffffff, dp >> 32]), (2, [0, 0]), (3, [ka & 0xffffffff, ka >> 32]), (4, [0, 0]), (5, [0, 0]), (6, [0])):
        s += val if prop >> bit & 1 else []
    s += [0]*((r2 >> 1 & 31)-len(s))
    for k in range(3):
        a.at[k] = -1
        if r2 >> 7+k & 1:
            a.at[k] = len(s)
            s.append(0)
    s += [0]*(r2 >> 10 & 1)
    a.nsg = len(s)
    for k, x in enumerate(s):
        a.sg[k] = x
    n = [-(-g//b) for g, b in zip(grid, block)]
    for k in range(3):
        a.block[k], a.groups[k] = block[k], n[k]
    total = n[0]*n[1]*n[2]
    a.lds, a.entry, a.pid, a.dry, a.threads, a.vgpr, a.limit = max(lds, lds_extra), code.at[code.start[name]], pid, dry, threads, ((r1 & 63)+1)*4, limit
    a.first, a.count, a.stride, a.timed = 0, total, 1, timed
    packet = struct.pack('<HHHHHHIIIIIQQQQ', 0, 3, *block, 0, *grid, 0, a.lds, 0, ka, 0, 0)+bytes(64)
    hidden = struct.pack('<IIIHHHHHH', *n, *block, *(g % b for g, b in zip(grid, block)))
    args = bytes(args)
    meta = code.hidden(name) if hasattr(code, 'hidden') else None
    if meta is not None:                         # block counts and sizes that newer compilers read from behind the arguments
        args = args[:meta].ljust(meta, b'\0')+hidden
    args = args.ljust(max(len(args), 512), b'\0')
    seg = (Seg*max(1, len(segs)))()
    for q, x in zip(seg, segs):
        q.va = x[0]
        if len(x) == 2:
            q.size, q.p = len(x[1]), x[1].ctypes.data
        else:
            q.size, q.p, q.remote = x[1], None, x[2]
    p = dict(DEFAULT, **(par or {}))
    pv = (C.c_double*(len(PAR)+2))(*[p[k] for k in PAR])
    if gaps is not None and len(gaps):
        gv = np.ascontiguousarray(np.array(gaps, np.uint64).reshape(-1, 2))
        LIB.emu_gaps(gv.ctypes.data_as(C.c_void_p), len(gv))
    out, err = (C.c_double*32)(), C.create_string_buffer(300)
    if LIB.emu_run(prog, C.byref(a), seg, len(segs), args, len(args), packet, len(packet), pv, out, err, 300, save.encode() if save else None):
        raise NotImplementedError(f'{name}: {err.value.decode()}')
    LIB.emu_soft.restype = C.POINTER(C.c_uint64)
    soft.last = list(LIB.emu_soft()[:4])
    return dict(zip(OUT, out[:len(OUT)]), groups=total, vgpr=a.vgpr, lds_size=a.lds) if timed else dict(groups=total)


soft = threading.local()                         # .last: reads and writes behind the end of a buffer in the last launch of this thread


def footprint():
    """(pages read, 64-byte lines written) by the last timed launch of this thread"""
    LIB.emu_did.restype, LIB.emu_did.argtypes = C.c_uint64, [C.c_int, C.POINTER(C.POINTER(C.c_uint64))]
    out = []
    for w in (0, 1):
        p = C.POINTER(C.c_uint64)()
        n = LIB.emu_did(w, C.byref(p))
        out.append(np.ctypeslib.as_array(p, (n,)).copy() if n else np.zeros(0, np.uint64))
    return out


class Stored:
    """a launch stored by launch(save=FILE): replay it with any number of parameter sets"""
    def __init__(self, path):
        LIB.emu_load.restype, LIB.emu_load.argtypes = C.c_void_p, [C.c_char_p]
        self.p = LIB.emu_load(path.encode())
        if not self.p:
            raise ValueError(f'{path}: written by another version')

    def play(self, pars, threads=1):
        wait_for_cards()
        n = len(PAR)+2
        pv, out = (C.c_double*(n*len(pars)))(), (C.c_double*(24*len(pars)))()
        for k, x in enumerate(pars):
            p = dict(DEFAULT, **x)
            pv[k*n:k*n+len(PAR)] = [p[q] for q in PAR]
        LIB.emu_replay(C.c_void_p(self.p), pv, out, len(pars), threads)
        return [dict(zip(OUT, out[24*k:24*k+len(OUT)])) for k in range(len(pars))]

    def __del__(self):
        if getattr(self, 'p', None):
            LIB.emu_free(C.c_void_p(self.p))
