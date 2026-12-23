#!/usr/bin/env python3
"""Exact static contract for gfx906 HSA code objects. No loading or device calls."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

if __package__:
    from . import gfx906 as isa
else:
    import gfx906 as isa


def extract(path):
    obj = isa.snapshot(path)
    result = dict(arch='gfx906', sha256=obj['sha256'], text_bytes=obj['text_section_bytes'],
                  kernels={}, s_barrier=0, s_bfe_i64=0)
    for kernel in obj['kernels']:
        k = kernel.copy()
        name = k.pop('name')
        c = k.pop('instruction_mix')
        k.pop('opcode_histogram')
        for missing in isa.missing_drains(c):
            raise ValueError(f'{name}: missing {missing} drain')
        for old, new in [('vgpr_count', 'vgpr'), ('sgpr_count', 'sgpr'),
                         ('vgpr_spill_count', 'vgpr_spills'), ('sgpr_spill_count', 'sgpr_spills'),
                         ('hidden_block_count_x_offset', 'hidden_x_offset'), ('symbol_bytes', 'code_bytes')]:
            k[new] = k.pop(old)
        k.update(s_barrier=c['s_barrier'], s_bfe_i64=c['hazards']['s_bfe_i64'],
                 vm_waits=c['s_waitcnt_vmcnt0'], lgkm_waits=c['s_waitcnt_lgkmcnt0'])
        result['kernels'][name] = k
        for op in ('s_barrier', 's_bfe_i64'):
            result[op] += k[op]
    return result


def differences(expected, actual, path='$'):
    if type(expected) is dict and type(actual) is dict:
        for key in sorted(expected.keys() | actual.keys()):
            where = f'{path}.{key}'
            if key not in actual:
                yield f'{where}: absent from ELF/ISA'
            elif key not in expected:
                yield f'{where}: unspecified, actual {actual[key]!r}'
            else:
                yield from differences(expected[key], actual[key], where)
    elif type(expected) is not type(actual) or expected != actual:
        yield f'{path}: expected {expected!r}, actual {actual!r}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hsaco', type=Path)
    parser.add_argument('proposal', type=Path, nargs='?', default=Path('proposal.json'))
    parser.add_argument('--dump', action='store_true', help='inspect only, print JSON')
    args = parser.parse_args()
    try:
        actual = extract(args.hsaco)
        if args.dump:
            print(json.dumps(actual, indent=2, sort_keys=True))
            return 0
        expected = json.loads(args.proposal.read_bytes(), object_pairs_hook=isa.unique_map)
        isa.require(type(expected) is dict, 'proposal must be a JSON object')
        drift = list(differences(expected, actual))
        if drift:
            print('DRIFT\n' + '\n'.join(drift), file=sys.stderr)
            return 2
        print(f"MATCH {args.hsaco.name}: {len(actual['kernels'])} kernel(s), .text={actual['text_bytes']} B")
        return 0
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OSError, struct.error,
            RecursionError, subprocess.SubprocessError) as error:
        print(f'DRIFT: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
