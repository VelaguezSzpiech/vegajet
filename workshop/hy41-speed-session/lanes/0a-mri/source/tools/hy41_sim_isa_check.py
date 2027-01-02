#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Reject value proofs relying on DS permutation offsets ignored by simulator 3d90b9a1ce3b.

This is NOT a hardware hazard. Recheck the simulator version before applying
this test to later releases. Use the same disassembler as hy41_hazard_check.
"""
import argparse
import re

from hy41_hazard_check import kernels


def unsupported(code):
    for pc, op, args in code:
        if op not in ('ds_bpermute_b32', 'ds_permute_b32'):
            continue
        offset = re.search(r'\boffset:\s*(\S+)', args)
        if offset and int(offset[1], 0) != 0:
            yield pc, op, args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module', nargs='+')
    args = parser.parse_args()
    count = errors = 0
    for path in args.module:
        entries = kernels(path)
        if not entries or not any(entries.values()):
            parser.error(f'no kernel instructions in {path}')
        for name, code in entries.items():
            count += 1
            for pc, op, operands in unsupported(code):
                errors += 1
                print(f'{path}:{name}+0x{pc-code[0][0]:x}: {op} {operands}')
    print(f'{"FAIL" if errors else "PASS"}: {errors} unsupported DS offsets in {count} symbols')
    return int(errors != 0)


if __name__ == '__main__':
    raise SystemExit(main())
