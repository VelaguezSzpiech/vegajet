#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Check gfx906 Down disassembly, not CPU emulation, for slot.weight use.

Usage: llvm-objdump -d ONE_DOWN.hsaco | python3 tests/check_iq_down_slot.py
Fail closed for other code shapes. Revisit for a different compiler/slot ABI.
"""
import re
import sys


def check(isa):
    loads = re.findall(r'\bs_load_dword\s+(s\d+),\s*s\[\d+:\d+\],\s*0x1c\b', isa)
    tails = re.findall(r'\bs_load_dwordx4\s+s\[\d+:(\d+)\],\s*s\[\d+:\d+\],\s*0x10\b', isa)
    loads.extend('s' + last for last in tails)
    combine = re.findall(r'\bv_fmac_f32_e32\s+v\d+,\s*(s\d+),\s*v\d+\b', isa)
    if len(loads) != 1 or combine != loads * 2:
        raise ValueError(f'expected slot+28 SGPR feeding both FMAs: {loads=} {combine=}')
    return loads[0]


if __name__ == '__main__':
    print('MEASURED slot.weight scalar load and both FMAs:', check(sys.stdin.read()))
