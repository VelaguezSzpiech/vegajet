#!/usr/bin/env python3
"""CPU build checks for prefill; not a substitute for the pre-silicon strict gate."""
import re
import struct
import subprocess
import sys
from pathlib import Path


def inspect(path, readelf):
    data = path.read_bytes()
    run = lambda *args: subprocess.check_output([readelf, *args, path], text=True)
    sections = run('-SW')
    offsets = {int(i): int(off, 16) - int(addr, 16) for i, addr, off in
               re.findall(r'\[\s*(\d+)\]\s+\S+\s+PROGBITS\s+(\w+)\s+(\w+)', sections)}
    sizes, modes = {}, {}
    for line in run('-Ws').splitlines():
        parts = line.split()
        if len(parts) != 8 or not parts[-1].startswith('vj_hy41_pre_'):
            continue
        _, addr, size, kind, _, _, section, name = parts
        if kind == 'FUNC':
            sizes[name] = int(size, 0)
        elif kind == 'OBJECT' and name.endswith('.kd') and int(size) == 64:
            # gfx906 AMDHSA kernel descriptor: compute_pgm_rsrc1 at +48.
            rsrc1, = struct.unpack_from('<I', data, offsets[int(section)] + int(addr, 16) + 48)
            modes[name[:-3]] = (rsrc1 >> 12) & 255
    notes = run('--notes')
    info = {}
    for kernel in notes.split('  - .args:')[1:]:
        fields = dict(re.findall(r'^    \.(\w+):\s+(\S+)', kernel, re.M))
        info[fields['name']] = fields
    if not sizes or sizes.keys() != modes.keys() or sizes.keys() != info.keys():
        raise ValueError(f'{path}: incomplete descriptor coverage')
    ok = True
    for name in sorted(sizes):
        fields = info[name]
        spills = [int(fields[key]) for key in ('private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count')]
        # RN for both widths, input/output denormals preserved (FP32 and FP16/64).
        passed = modes[name] == 0xf0 and not any(spills) and 0 < sizes[name] < 24576
        # DERIVED static residency ceiling, not a measured occupancy. GFX906:
        # four SIMDs, 256 VGPRs and 800 SGPRs per SIMD, 64 KiB LDS per CU.
        v, s = int(fields['vgpr_count']), int(fields['sgpr_count'])
        lds = int(fields['group_segment_fixed_size'])
        waves = int(fields['max_flat_workgroup_size']) // 64
        per_simd = min(10, 256 // ((v + 3) & ~3), 800 // ((s + 15) & ~15))
        groups = min(16, 4 * per_simd // waves, 65536 // ((lds + 511) & ~511) if lds else 16)
        passed &= groups > 0
        print('PASS' if passed else 'FAIL', name, 'bytes', sizes[name], 'mode', hex(modes[name]),
              'vgpr', v, 'sgpr', s, 'lds', lds, 'DERIVED_waves_CU_max', groups * waves,
              'private/vspill/sspill', *spills)
        ok &= passed
    return ok


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: hy41_prefill_objects.py LLVM-READELF BUILD-DIR')
    mods = ['gemm', 'expert', 'moe', 'attn']
    if (Path(sys.argv[2]) / 'vj_hy41_prefill_step.hsaco').exists():
        mods.append('step')
    results = [inspect(Path(sys.argv[2]) / f'vj_hy41_prefill_{k}.hsaco', sys.argv[1])
               for k in mods]
    sys.exit(not all(results))
