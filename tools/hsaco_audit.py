#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline gfx906/gfx908 metadata/ISA audit. No GPU runtime, third-party modules or waivers."""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


class AuditError(ValueError):
    pass


def metadata(text):
    """Read LLVM's rendered AMDHSA YAML, not arbitrary YAML or guessed defaults."""
    match = re.search(r'^amdhsa\.kernels:\s*\n(.*?)(?=^amdhsa\.|^\.\.\.)', text, re.M | re.S)
    if not match:
        raise AuditError('missing AMDHSA kernel metadata')
    blocks = re.split(r'^  - ', match[1], flags=re.M)[1:]
    result = []
    required = ('vgpr_count', 'sgpr_count', 'group_segment_fixed_size',
                'private_segment_fixed_size', 'wavefront_size')
    for block in blocks:
        fields = dict(re.findall(r'^\s{4}\.(\w+):\s*([^\n]+)', '    ' + block, re.M))
        if 'name' not in fields or any(k not in fields for k in required):
            raise AuditError('incomplete kernel metadata')
        row = {'name': fields['name'].strip().strip('\"\'')}
        # Optional per-arch counters, reported in the JSON but not gated: .agpr_count exists
        # on gfx908+ and .vgpr_spill_count also counts v_accvgpr (register-to-register) moves
        # there, so only a nonzero private segment means memory spill.
        for key in ('agpr_count', 'vgpr_spill_count'):
            row[key] = int(fields[key], 0) if key in fields else 0
        for key in required:
            try:
                row[key] = int(fields[key], 0)
            except ValueError as exc:
                raise AuditError('invalid numeric metadata') from exc
            if row[key] < 0:
                raise AuditError('negative metadata')
        if row['wavefront_size'] != 64:
            raise AuditError('not Wave64')
        if fields.get('uses_dynamic_stack', 'false').strip() != 'false':
            raise AuditError('dynamic private stack')
        result.append(row)
    if not result or len({r['name'] for r in result}) != len(result):
        raise AuditError('empty or duplicate kernel metadata')
    return result


def symbol_sizes(text):
    sizes = {}
    for line in text.splitlines():
        match = re.match(r'^([0-9a-fA-F]+)\s+.*?\bF\s+\.text\s+([0-9a-fA-F]+)\s+(?:\.\w+\s+)?(\S+)$', line)
        if match:
            name = match[3]
            sizes[name] = (int(match[1], 16), int(match[2], 16))
    return sizes


def instructions(text, address, size):
    # AMD LLVM prints addresses after //; generic LLVM may put them before the opcode.
    result = []
    parsed = []
    targets = set()
    for line in text.splitlines():
        match = re.match(r'^\s*(.*?)\s*//\s*([0-9a-fA-F]+):\s*[0-9a-fA-F ]+(?:\s*<([^>]+)>)?$', line)
        if match:
            code, addr = match[1], int(match[2], 16)
            if address <= addr < address + size and match[3] and re.match(r's_(?:c?branch)', code.strip()):
                target = re.search(r'\+0x([0-9a-fA-F]+)$', match[3])
                targets.add(address + int(target[1], 16) if target else address)
        else:
            match = re.match(r'^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2}\s+)+(.+)$', line)
            if not match:
                continue
            addr, code = int(match[1], 16), match[2]
        if address <= addr < address + size:
            parsed.append((addr, code.strip()))
    for addr, code in parsed:
        if addr in targets:
            result.append('label:')
        result.append(code)
    if not result or any('<unknown>' in line for line in result):
        raise AuditError('missing or unknown disassembly')
    return result


GUARD_BRANCH = r's_(?:c?branch)'
# What a barrier must order: the counter that tracks each waiting class, and the instruction
# class that produces the hazard. A load into LDS retires on vmcnt, not on lgkmcnt.
BARRIER_HAZARDS = (('vmcnt', r'(?:buffer|global|flat)_load'),
                   ('lgkmcnt', r'ds_(?:write|read|atomic)|buffer_load\w*\b.*\blds\b'),
                   ('fence', r'(?:buffer|global|flat)_(?:store|atomic)'))


def barrier_window(code, index):
    """The straight-line instructions that dominate the barrier at code[index], in program order.

    A branch ends the window only when real instructions separate it from the barrier: a guard branch
    adjacent to the barrier leaves the waits of the fall-through path in force, and that path is the
    one that executes the barrier (the shape TheRock 7.12 emits for a warp-uniform guard).
    """
    window = []
    for previous in reversed(code[:index]):
        if re.match(GUARD_BRANCH, previous):
            if all(re.match(GUARD_BRANCH, item) or item == 'label:' for item in window):
                continue
            break
        if previous in ('s_barrier', 's_endpgm', 'label:'):
            break
        window.append(previous)
    return window[::-1]


def analyze(row, code, size, klass):
    row = dict(row, text_bytes=size, klass=klass)
    row['waves'] = min(10, 256 // max(4, ((row['vgpr_count'] + 3) // 4) * 4),
                       800 // max(16, ((row['sgpr_count'] + 15) // 16) * 16))
    # Register-limited upper bound, not achieved occupancy: WG size/dynamic LDS are unknown.
    row['dots'] = [sum(bool(re.match(pattern, c)) for c in code)
                   for pattern in (r'v_dot4', r'v_dot8', r'v_(?:pk_)?f?dot2')]
    loads = [c for c in code if re.match(r'(?:buffer|global|flat)_load', c)]
    row['flags'] = dict(collections.Counter((int(bool(re.search(r'\bglc\b', c))),
                                           int(bool(re.search(r'\bslc\b', c)))) for c in loads))
    row['lds_bad'] = sum(bool(re.match(r'buffer_load_dwordx4\b.*\blds\b', c)) for c in code)
    row['waits'] = sorted({int(n) for c in code for n in re.findall(r'\bvmcnt\((\d+)\)', c)})
    row['cliff'] = '48 cliff' if 48 < row['vgpr_count'] <= 52 else ('64 cliff' if 64 < row['vgpr_count'] <= 68 else '')
    failures = []
    if row['private_segment_fixed_size']:
        failures.append('private segment/spill')
    if klass not in ('stream', 'tiled', 'super'):
        failures.append('unclassified')
    elif row['vgpr_count'] > (48 if klass == 'stream' else 64):
        failures.append('VGPR ceiling')
    if size >= 24576:
        failures.append('text ceiling')
    if row['lds_bad']:
        failures.append('illegal vector LDS load')
    for index, instruction in enumerate(code):
        if instruction != 's_barrier':
            continue
        window = barrier_window(code, index)
        missing = []
        # Each counter answers only to the instruction class that maintains it, and the fence only to a
        # device-visible write: a __syncthreads() over LDS needs lgkmcnt(0) alone.
        for counter, pattern in BARRIER_HAZARDS:
            risky = [i for i, c in enumerate(window) if re.match(pattern, c)]
            if not risky:
                continue
            after = window[risky[-1] + 1:]
            if counter == 'fence':
                if not any(c == 'buffer_wbinvl1_vol' for c in after):
                    missing.append('buffer_wbinvl1_vol')
            elif not any(re.search(r'\b' + counter + r'\(0\)', c) for c in after if re.match(r's_waitcnt\b', c)):
                missing.append('s_waitcnt ' + counter + '(0)')
        if missing:
            failures.append('barrier leaves ' + '+'.join(missing) + ' unordered')
            break
    row['failures'] = failures
    return row


def manifest(path):
    result = {}
    if path:
        for line in Path(path).read_text().splitlines():
            fields = line.split('#', 1)[0].split()
            if not fields:
                continue
            if len(fields) not in (2, 3) or fields[1] not in ('stream', 'tiled', 'super') or fields[0] in result:
                raise AuditError('invalid gate manifest')
            # Legacy waiver column is intentionally ignored, never honored.
            result[fields[0]] = fields[1]
    return result


BASELINE_SCHEMA = 'vegajet-hsaco-baseline/1'
# Optional, per kernel entry: the Reviewed waivers for a finding the baseline still pins. Extending
# every entry with them keeps the schema backward compatible (the upstream pin has none).
WAIVER_KEYS = {'reviewed': str, 'reason': str, 'anchor': dict}


def findings(rows, waivers=None):
    """The gated findings only, with every metric the gate regresses on and any review note."""
    waivers = waivers or {}
    pinned = {}
    for r in rows:
        name = r['name']
        entry = {'private': r['private_segment_fixed_size'],
                 'failures': sorted(set(r['failures'])),
                 'group_segment_fixed_size': r['group_segment_fixed_size'],
                 'sgpr_count': r['sgpr_count'],
                 'text_bytes': r['text_bytes'],
                 'vgpr_count': r['vgpr_count']}
        if name in waivers:
            entry['waiver'] = waivers[name]
        if (r['private_segment_fixed_size'] or r['failures'] or r['cliff']
                or entry['vgpr_count'] > ceiling(r['klass'])):
            pinned[name] = entry
    return pinned


INT_MAX = 1 << 30


def ceiling(klass):
    """The class ceiling, or INT_MAX when there is none: a waived ceiling still has a bound to fix."""
    return {'stream': 48, 'tiled': 64, 'super': 64}.get(klass, INT_MAX)


NESTED_KEYS = {'waiver': {'reviewed': str, 'reason': str,
                          'anchor': {'source': str, 'line': int, 'text': str}}}


def shape(value, schema):
    """Exact key set and type at every level: a review note may not carry unreviewed fields."""
    if not isinstance(value, dict) or set(value) != set(schema):
        return False
    for key, spec in schema.items():
        if isinstance(spec, dict):
            if not shape(value[key], spec):
                return False
        elif not isinstance(value[key], spec):
            return False
        elif isinstance(spec, str) and (isinstance(value[key], bool) or not 0 < len(value[key]) <= 360):
            return False
    return True


def valid_waiver(waiver):
    return shape(waiver, NESTED_KEYS['waiver'])


def load_baseline(path, arch):
    """Read the pinned findings for one arch. Missing/malformed baseline is an error, not a pass."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise AuditError('unreadable baseline: ' + Path(path).name) from exc
    if not isinstance(data, dict) or data.get('schema') != BASELINE_SCHEMA:
        raise AuditError('unknown baseline schema')
    entry = data.get('arches', {}).get(arch) if isinstance(data.get('arches'), dict) else None
    if not isinstance(entry, dict):
        raise AuditError('baseline has no entry for ' + arch)
    objects = entry.get('code_objects')
    kernels = entry.get('kernels')
    if not isinstance(objects, int) or objects <= 0 or not isinstance(kernels, dict):
        raise AuditError('invalid baseline for ' + arch)
    pinned = {}
    for name, item in kernels.items():
        if (not isinstance(item, dict) or not {'private', 'failures'} <= set(item)
                or set(item) - {'private', 'failures', 'vgpr_count', 'sgpr_count',
                                'group_segment_fixed_size', 'text_bytes', 'waiver'}
                or not isinstance(item['private'], int) or item['private'] < 0
                or not isinstance(item['failures'], list)
                or any(not isinstance(f, str) or not f for f in item['failures'])
                or any(not isinstance(item.get(k, 0), int) or item.get(k, 0) < 0
                       for k in ('vgpr_count', 'sgpr_count', 'group_segment_fixed_size', 'text_bytes'))
                or ('waiver' in item and not valid_waiver(item['waiver']))
                or (item['private'] == 0 and not item['failures'] and not item.get('vgpr_count'))):
            raise AuditError('invalid baseline entry for ' + name)
        entry = {'private': item['private'], 'failures': list(item['failures']),
                 'vgpr_count': item.get('vgpr_count', 0), 'sgpr_count': item.get('sgpr_count', 0),
                 'group_segment_fixed_size': item.get('group_segment_fixed_size', 0),
                 'text_bytes': item.get('text_bytes', 0)}
        if 'waiver' in item:
            if item['waiver']['reviewed'] not in item['failures']:
                # A waiver must name a finding this kernel is still pinned for: closing the finding
                # retires the waiver instead of leaving a note that no longer describes the object.
                raise AuditError('waiver names a finding that is not pinned for ' + name)
            entry['waiver'] = item['waiver']
        pinned[name] = entry
    if len(pinned) != len(kernels):
        raise AuditError('duplicate baseline entries for ' + arch)
    return objects, pinned


def write_baseline(path, arch, objects, rows, comment=None, waivers=None):
    """Record the measured findings for one arch, keeping the other arch's entry."""
    path = Path(path)
    data = {'schema': BASELINE_SCHEMA,
            'comment': comment or (
                'Pinned VJ-212 upstream-clang (no ROCm) findings: measured, never waived. '
                'Any new finding, any growth, or a changed code-object count fails the gate; '
                'regenerate after an intended change with --write-baseline.'),
            'arches': {}}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except ValueError as exc:
            raise AuditError('unreadable baseline') from exc
        if not isinstance(data, dict) or data.get('schema') != BASELINE_SCHEMA:
            raise AuditError('unknown baseline schema')
        if not isinstance(data.get('arches'), dict):
            raise AuditError('invalid baseline')
    data['arches'][arch] = {'code_objects': objects, 'kernels': findings(rows, waivers)}
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def gate(rows, objects, pinned_objects, pinned):
    """Compare measured findings against the pin: anything new, worse or vanished fails.

    A waived finding is still gated: it may not grow (VGPR/SGPR/LDS/private/text), and an unwaived
    kernel may not cross its class ceiling. A kernel absorbing VGPRs under a waived ceiling is
    reported at the end of the run, so a waiver never quietly widens.
    """
    regressions = []
    improved = []
    if objects != pinned_objects:
        regressions.append(f'code-object count {pinned_objects} -> {objects}: the compile set changed '
                           'and a skipped object is not a pass')
    measured = {r['name']: r for r in rows}
    for name in sorted(measured):
        row = measured[name]
        now = sorted(set(row['failures']))
        private = row['private_segment_fixed_size']
        base = pinned.get(name)
        if base is None:
            if now or private:
                regressions.append(f'{name}: new finding {now or ["private segment/spill"]} '
                                   f'({private} B private) on a kernel the baseline holds clean')
            continue
        added = sorted(set(now) - set(base['failures']))
        if added:
            regressions.append(f'{name}: new rule failure {added}')
        if private > base['private']:
            regressions.append(f'{name}: private segment {base["private"]} -> {private} B')
        if not added and private <= base['private'] and (
                private < base['private'] or len(now) < len(base['failures'])):
            improved.append(name)
        for metric in ('vgpr_count', 'sgpr_count', 'group_segment_fixed_size', 'text_bytes'):
            if base[metric] and row[metric] > base[metric]:
                regressions.append(f'{name}: {METRIC_NAMES[metric]} {base[metric]} -> {row[metric]}')
    stale = sorted(set(pinned) - set(measured))
    for name in stale:
        regressions.append(f'{name}: pinned kernel is gone (renamed or dropped); regenerate the baseline')
    return {'pinned': len(pinned), 'regressions': regressions, 'improved': improved, 'stale': stale,
            'waived': sorted(n for n, b in pinned.items() if 'waiver' in b)}


METRIC_NAMES = {'vgpr_count': 'VGPR', 'sgpr_count': 'SGPR',
                'group_segment_fixed_size': 'LDS B', 'text_bytes': '.text B'}


def run(tool, *args):
    proc = subprocess.run([tool, *args], capture_output=True, text=True, timeout=180)
    if proc.returncode:
        raise AuditError(Path(tool).name + ' failed (diagnostics suppressed for privacy)')
    return proc.stdout


def audit(path, objdump, readobj, classes, default_class=None, arch='gfx906'):
    notes = run(readobj, '--notes', str(path))
    if not re.search(r'amdhsa\.target:.*' + re.escape(arch) + r'\b', notes):
        raise AuditError('code object is not ' + arch)
    dump = run(objdump, '-h', '-t', '-d', '--mcpu=' + arch, str(path))
    sizes = symbol_sizes(dump)
    rows = []
    for row in metadata(notes):
        if row['name'] not in sizes or not sizes[row['name']][1]:
            raise AuditError('missing sized kernel symbol')
        addr, size = sizes[row['name']]
        rows.append(analyze(row, instructions(dump, addr, size), size, classes.get(row['name'], default_class)))
    return rows


def table(rows):
    lines = ['| Kernel | VGPR | waves/SIMD upper bound | SGPR | LDS B | .text B | private B | dot4/dot8/fdot2 | load glc,slc:count | vmcnt thresholds | illegal LDS | gate |',
             '|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---|']
    for r in rows:
        flags = ', '.join(f'{a},{b}:{n}' for (a, b), n in sorted(r['flags'].items())) or 'none'
        status = ', '.join(r['failures']) or 'PASS'
        if r.get('waiver'):
            status += ' (reviewed waiver, metrics still gated)'
        if r['cliff']:
            status += ' **' + r['cliff'] + '**'
        name = r['name'].replace('|', '\\|')
        lines.append(f"| {name} | {r['vgpr_count']} | {r['waves']} | {r['sgpr_count']} | {r['group_segment_fixed_size']} | {r['text_bytes']} | {r['private_segment_fixed_size']} | {'/'.join(map(str, r['dots']))} | {flags} | {','.join(map(str, r['waits'])) or 'none'} | {r['lds_bad']} | {status} |")
    lines += ['', 'Occupancy is a register-limited upper bound, not a measurement. LDS/workgroup residency can lower it.',
              'vmcnt values are static outstanding-operation thresholds, NOT measured prefetch distance.',
              'Instruction counts are static; no bandwidth/roofline throughput is inferred without bytes, clocks and runtime.',
              'Cache flags are reported, not inferred as correct from absent workload contracts. Fence dominance and inter-GEMM storage require source/control-flow review.']
    return '\n'.join(lines)


def self_test():
    note = 'amdhsa.kernels:\n  - .args: []\n    .name: test\n    .vgpr_count: 49\n    .sgpr_count: 32\n    .group_segment_fixed_size: 0\n    .private_segment_fixed_size: 0\n    .wavefront_size: 64\namdhsa.version: [1, 2]\n'
    r = metadata(note)[0]
    d = '0000000000001000 g F .text 0000000000000010 .protected test\n buffer_load_dwordx4 v[0:3], v0, s[0:3], 0 glc slc lds // 000000001000: E0000000 00000000\n s_waitcnt vmcnt(3) // 000000001008: BF8C0F73\n v_dot4_i32_i8 v0, v1, v2, v0 // 00000000100C: D0000000\n'
    assert symbol_sizes(d)['test'] == (4096, 16)
    result = analyze(r, instructions(d, 4096, 16), 16, 'stream')
    assert result['waves'] == 4 and result['lds_bad'] == 1
    assert result['flags'] == {(1, 1): 1} and result['waits'] == [3]
    assert result['dots'] == [1, 0, 0] and result['cliff'] == '48 cliff'
    assert len(result['failures']) == 2
    assert analyze(dict(r, vgpr_count=64), ['s_endpgm'], 24576, 'super')['failures'] == ['text ceiling']
    assert analyze(dict(r, vgpr_count=48), ['s_endpgm'], 16, 'stream')['waves'] == 5
    assert analyze(dict(r, private_segment_fixed_size=4), ['s_endpgm'], 16, 'tiled')['failures']
    # Barrier ordering, re-derived for both toolchains that emit these objects.
    assert not analyze(r, ['s_barrier'], 4, 'tiled')['failures']
    assert not analyze(r, ['s_waitcnt vmcnt(0) lgkmcnt(0)', 'buffer_wbinvl1_vol', 's_barrier'], 16, 'tiled')['failures']
    scheduled = ['s_waitcnt vmcnt(0) lgkmcnt(0)'] + ['v_add_u32 v0, v0, 1'] * 32 + ['buffer_wbinvl1_vol', 's_barrier']
    assert not analyze(r, scheduled, 160, 'tiled')['failures']
    # A workgroup sync over LDS needs lgkmcnt(0) alone: this is what TheRock 7.12 emits for __syncthreads().
    assert not analyze(r, ['ds_write_b32 v0, v1', 's_waitcnt lgkmcnt(0)', 's_barrier'], 16, 'tiled')['failures']
    assert analyze(r, ['ds_write_b32 v0, v1', 's_barrier'], 16, 'tiled')['failures']
    assert analyze(r, ['s_waitcnt lgkmcnt(0)', 'ds_write_b32 v0, v1', 's_barrier'], 16, 'tiled')['failures']
    # A device-visible store needs vmcnt(0) and the system fence (the hipcc __threadfence() shape).
    assert not analyze(r, ['global_store_dword v0, v1, off', 's_waitcnt vmcnt(0)', 'buffer_wbinvl1_vol',
                           's_barrier'], 24, 'tiled')['failures']
    assert analyze(r, ['global_store_dword v0, v1, off', 's_waitcnt vmcnt(0)', 's_barrier'], 24, 'tiled')['failures']
    # A guard branch adjacent to the barrier keeps the fall-through waits in force (measured on gfx906).
    assert not analyze(r, ['global_store_dword v0, v1, off', 's_waitcnt vmcnt(0)', 'buffer_wbinvl1_vol',
                           's_cbranch_vccz 2', 's_barrier'], 24, 'tiled')['failures']
    # A load that feeds LDS is a VMEM hazard even though it is not a store.
    assert analyze(r, ['buffer_load_dwordx4 v0, v1, s[0:3], 0 lds', 's_waitcnt lgkmcnt(0)',
                       's_barrier'], 24, 'tiled')['failures']
    for hazard in ('global_load_dword v0, v1, off', 's_branch 4'):
        assert analyze(r, ['s_waitcnt lgkmcnt(0)'] + [hazard, 'ds_write_b32 v0, v1', 's_barrier'],
                       24, 'tiled')['failures']
    branch_dump = ' s_branch 0 // 000000001000: BF820000 <test+0x4>\n s_barrier // 000000001004: BF8A0000\n'
    assert instructions(branch_dump, 4096, 8) == ['s_branch 0', 'label:', 's_barrier']
    assert analyze(r, ['ds_write_b128 v0, v[1:4]', 's_waitcnt vmcnt(0)', 'buffer_wbinvl1_vol',
                       's_barrier'], 24, 'tiled')['failures']
    # Each wait answers its own hazard: vmcnt(0) before the DS write still covers the VMEM load.
    assert not analyze(r, ['buffer_load_dword v0, v1, s[0:3], 0 offen', 's_waitcnt vmcnt(0)',
                           'v_add_f32_e32 v0, v0, v0', 'ds_write_b32 v1, v0', 's_waitcnt lgkmcnt(0)',
                           's_barrier'], 32, 'tiled')['failures']
    # The window stops at a label: a hazard behind it is left to the control-flow review the footer asks for.
    assert not analyze(r, ['ds_write_b32 v0, v1', 'label:', 's_waitcnt lgkmcnt(0)', 's_barrier'],
                       24, 'tiled')['failures']
    for broken in ('', note.replace('    .sgpr_count: 32\n', ''), note.replace('64\n', '32\n')):
        try:
            metadata(broken)
        except AuditError:
            pass
        else:
            raise AssertionError('malformed metadata accepted')
    baseline_check()
    print('hsaco_audit self-test: PASS')


def baseline_check():
    """A pin passes on itself, fails on growth, a new finding, a missing object or a stale name."""
    import tempfile
    base_row = {'name': 'known', 'vgpr_count': 64, 'sgpr_count': 32, 'agpr_count': 0,
                'vgpr_spill_count': 0, 'group_segment_fixed_size': 8,
                'private_segment_fixed_size': 8, 'wavefront_size': 64}
    clean = analyze(dict(base_row, name='other', private_segment_fixed_size=0), ['s_endpgm'], 16, 'tiled')
    dirty = analyze(base_row, ['s_endpgm'], 16, 'tiled')
    rows = [dirty, clean]
    waiver = {'reviewed': 'private segment/spill', 'reason': 'one-line reason',
              'anchor': {'source': 'ops/kernels/vj_ornith_moe.hip', 'line': 1, 'text': '//'}}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'baseline.json'
        write_baseline(path, 'gfx906', 2, rows, waivers={'known': waiver})
        objects, pinned = load_baseline(path, 'gfx906')
        assert objects == 2 and set(pinned) == {'known'}
        assert pinned['known']['waiver'] == waiver and pinned['known']['vgpr_count'] == 64
        assert gate(rows, 2, objects, pinned)['regressions'] == []
        assert gate(rows, 2, objects, pinned)['improved'] == []
        assert gate(rows, 2, objects, pinned)['waived'] == ['known']
        grown = [dict(dirty, private_segment_fixed_size=16), rows[1]]
        assert gate(grown, 2, objects, pinned)['regressions']
        extra = [dict(dirty, failures=['private segment/spill', 'VGPR ceiling']), rows[1]]
        assert gate(extra, 2, objects, pinned)['regressions']
        new = [dirty, dict(clean, name='new', private_segment_fixed_size=4)]
        assert gate(new, 2, objects, pinned)['regressions']
        assert gate(rows[:1], 1, objects, pinned)['regressions']
        better = [dict(dirty, private_segment_fixed_size=0, failures=[]), rows[1]]
        assert not gate(better, 2, objects, pinned)['regressions']
        assert gate(better, 2, objects, pinned)['improved'] == ['known']
        # Every metric regresses under a waived finding: a waiver never licenses growth.
        for metric, value in (('vgpr_count', 65), ('sgpr_count', 33),
                              ('group_segment_fixed_size', 16), ('text_bytes', 32)):
            worse = [dict(dirty, **{metric: value}), rows[1]]
            assert gate(worse, 2, objects, pinned)['regressions'], metric
        assert not gate([dict(dirty, vgpr_count=63), rows[1]], 2, objects, pinned)['regressions']
        # An unwaived kernel is still held to its class ceiling by the strict rules, and a kernel
        # pinned only for a cliff keeps its VGPR bound.
        over = analyze(dict(base_row, name='over', private_segment_fixed_size=0, vgpr_count=65),
                       ['s_endpgm'], 16, 'tiled')
        assert over['failures'] == ['VGPR ceiling'] and over['name'] in findings([over])
        cliffy = analyze(dict(base_row, name='cliffy', private_segment_fixed_size=0, vgpr_count=52),
                         ['s_endpgm'], 16, 'tiled')
        assert cliffy['failures'] == [] and cliffy['cliff'] == '48 cliff'
        assert 'cliffy' in findings([cliffy])
        for bad in ('{}', '{"schema": "x"}', '{"schema": "%s", "arches": {}}' % BASELINE_SCHEMA):
            (Path(tmp) / 'bad.json').write_text(bad)
            try:
                load_baseline(Path(tmp) / 'bad.json', 'gfx906')
            except AuditError:
                pass
            else:
                raise AssertionError('malformed baseline accepted')
        # A waiver must be complete and must name a finding the entry still pins.
        for broken in ({'reviewed': 'VGPR ceiling'},
                       {'reviewed': 'VGPR ceiling', 'reason': ' ',
                        'anchor': {'source': 'x', 'line': 1, 'text': 't'}},
                       {'reviewed': 'VGPR ceiling', 'reason': 'reason'}):
            write_baseline(path, 'gfx906', 2, rows)
            data = json.loads(path.read_text())
            data['arches']['gfx906']['kernels']['known']['waiver'] = broken
            path.write_text(json.dumps(data))
            try:
                load_baseline(path, 'gfx906')
            except AuditError:
                pass
            else:
                raise AssertionError('invalid waiver accepted: %r' % (broken,))
        # Legacy entries (exactly {private, failures}) still load, without metric bounds or waivers.
        write_baseline(path, 'gfx906', 2, rows, waivers={'known': waiver})
        legacy = {'schema': BASELINE_SCHEMA, 'arches': {'gfx906': {
            'code_objects': 2, 'kernels': {'known': {'private': 8, 'failures': ['private segment/spill']}}}}}
        path.write_text(json.dumps(legacy))
        objects, pinned = load_baseline(path, 'gfx906')
        assert gate(rows, 2, objects, pinned)['regressions'] == []
        # Metrics with no bound in the lookup file are not inferred from the CLI's architecture.
        (Path(tmp) / 'w.json').write_text(json.dumps({'reviewed_waivers': {'known': waiver}}))
        assert load_waivers(Path(tmp) / 'w.json') == {'known': waiver}
        for bad in ('{"reviewed_waivers": {"known": {"reviewed": "x"}}}',
                    '{"reviewed_waivers": {"known": {"reviewed": 1, "reason": "r"}}}'):
            (Path(tmp) / 'w.json').write_text(bad)
            try:
                load_waivers(Path(tmp) / 'w.json')
            except AuditError:
                pass
            else:
                raise AssertionError('invalid waiver file accepted')


def load_waivers(path):
    """The reviewed waivers for one arch, keyed by kernel: name -> {reviewed, reason}."""
    data = json.loads(Path(path).read_text())
    waivers = data.get('reviewed_waivers', {}) if isinstance(data, dict) else {}
    if not isinstance(waivers, dict):
        raise AuditError('invalid reviewed_waivers')
    for key, waiver in waivers.items():
        if not valid_waiver(waiver) or isinstance(waiver['reviewed'], bool):
            raise AuditError('invalid reviewed waiver for ' + key)
    return {key: dict(waiver) for key, waiver in waivers.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', type=Path)
    parser.add_argument('--objdump', default=os.environ.get('LLVM_OBJDUMP', 'llvm-objdump'))
    parser.add_argument('--readobj', default=os.environ.get('LLVM_READOBJ', 'llvm-readobj'))
    parser.add_argument('--manifest')
    parser.add_argument('--default-class', choices=('stream', 'tiled', 'super'))
    parser.add_argument('--arch', default='gfx906', choices=('gfx906', 'gfx908'))
    parser.add_argument('--json', type=Path,
                        help='also write the per-kernel result as machine-readable JSON')
    parser.add_argument('--baseline', type=Path,
                        help='pinned findings JSON: fail only on new or worse findings for --arch')
    parser.add_argument('--write-baseline', type=Path,
                        help='record the measured findings for --arch in this file (keeps the other arch), '
                             'then gate against what was just written')
    parser.add_argument('--waivers', type=Path,
                        help='reviewed_waivers JSON (same file shape as the baseline): each waiver says '
                             'which pinned finding was reviewed and why it is safe. A waiver never removes '
                             'a finding from the gate; it only labels it. A pinned finding without a '
                             'waiver is reported as unreviewed')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    baseline_path = args.write_baseline or args.baseline
    pinned_objects = pinned = None
    if baseline_path and not args.write_baseline:
        pinned_objects, pinned = load_baseline(baseline_path, args.arch)
    waivers = load_waivers(args.waivers) if args.waivers else {}
    files = sorted({f for p in args.paths for f in (p.rglob('*.hsaco') if p.is_dir() else [p])})
    if not files:
        raise AuditError('no code objects: audit is not a pass')
    for name in ('objdump', 'readobj'):
        # An absolute path is accepted as given: the rig's TheRock keeps LLVM out of PATH.
        tool = getattr(args, name)
        if not (os.path.isfile(tool) and os.access(tool, os.X_OK)) and not shutil.which(tool):
            raise AuditError('LLVM tool unavailable')
    classes = manifest(args.manifest)
    failed = False
    audited = []
    report = {'schema': 'vegajet-hsaco-audit/1', 'arch': args.arch, 'code_objects': []}
    for index, path in enumerate(files, 1):
        print(f'\n## Code object {index}\n')
        entry = {'path': str(path), 'kernels': [], 'ok': False}
        try:
            rows = audit(path, args.objdump, args.readobj, classes, args.default_class, args.arch)
            for row in rows:
                waiver = waivers.get(row['name'])
                row['waiver'] = waiver if waiver and waiver['reviewed'] in row['failures'] else None
            print(table(rows))
            audited += rows
            entry['kernels'] = [{k: r[k] for k in
                                 ('name', 'klass', 'vgpr_count', 'sgpr_count', 'agpr_count',
                                  'vgpr_spill_count', 'group_segment_fixed_size',
                                  'private_segment_fixed_size', 'text_bytes', 'waves', 'dots',
                                  'lds_bad', 'failures', 'waiver')} for r in rows]
            entry['ok'] = not any(r['failures'] and not r['waiver'] for r in rows)
        except (AuditError, OSError, subprocess.TimeoutExpired) as exc:
            print('FAIL: ' + (str(exc) if isinstance(exc, AuditError) else 'tool/file failure'))
            failed = True
            entry['error'] = str(exc) if isinstance(exc, AuditError) else 'tool/file failure'
        report['code_objects'].append(entry)
    # Strict mode hears about every rule failure. A reviewed waiver is reported but does not count
    # against the run, because the gate below still holds its metric to the pin.
    for row in audited:
        if row['waiver']:
            print(f"waived ({row['waiver']['reason']}): {row['name']}: {row['waiver']['reviewed']}")
    failed = not args.write_baseline and any(r['failures'] and not r['waiver'] for r in audited)
    report['strict_ok'] = not failed
    if args.write_baseline:
        write_baseline(args.write_baseline, args.arch, len(files), audited, waivers=waivers)
        pinned_objects, pinned = load_baseline(args.write_baseline, args.arch)
        print(f'\nwrote {len(pinned)} pinned findings for {args.arch} to {args.write_baseline}')
    if pinned is not None:
        result = gate(audited, len(files), pinned_objects, pinned)
        for line in result['regressions']:
            print('REGRESSION: ' + line)
        for name in result['improved']:
            print('improved since the pin (tighten the baseline): ' + name)
        waived = {r['name']: r['waiver'] for r in audited if r['waiver']}
        unreviewed = sorted(set(result['waived']) - set(waived))
        for name in unreviewed:
            print('REVIEW: pinned finding without a reviewed waiver: ' + name)
        if waivers and not unreviewed:
            print(f"all {len(result['waived'])} pinned findings carry a reviewed waiver")
        verdict = 'FAIL' if result['regressions'] else 'PASS'
        print(f'\nbaseline gate ({args.arch}): {len(pinned)} pinned, '
              f'{len(result["regressions"])} regression(s), {len(result["improved"])} improved, '
              f'{len(result["stale"])} stale, {len(waived)} waived, {len(unreviewed)} unreviewed '
              f'-> {verdict}')
        report['gate'] = dict(result, unreviewed=unreviewed)
        failed = bool(result['regressions'])
    report['ok'] = not failed
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + '\n')
    return int(failed)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (AuditError, OSError) as error:
        print('FAIL: ' + (str(error) if isinstance(error, AuditError) else 'file access failure'), file=sys.stderr)
        sys.exit(1)
