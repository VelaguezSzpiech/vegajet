#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run only the CPU planner extracted by cpu_bounded.py on real GGUF metadata."""
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canary_slots as probe  # noqa: E402


def main():
    root = Path(sys.argv[1]).absolute()
    out = root / 'slots/cpu-room-v2c'
    room = out / 'room'
    if probe.sha(room) != 'a281672f59781c1d1c844ea61229aea22910be977387ed8affa71cdf2f083de6':
        raise ValueError('unknown CPU planner binary')
    names = subprocess.check_output(['nm', '-C', str(room)], text=True)
    if re.search(r'kfd::Device::(?!PackItem)|unused_main|kfd_ioctl', names):
        raise ValueError('unexpected device dependency in CPU planner')
    pack = Path(os.environ['VEGAJET_HY41_PIN']).absolute()
    sources = [Path(row.split(maxsplit=1)[1]) for row in (pack / 'models.size').read_text().splitlines()][:5]
    # Build matching argv for the CPU-only executable. It reads kernel packing
    # lists, GGUF metadata, and the same two short inputs. No KFD library linked.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        for label, n in probe.CASES.items():
            (folder / (label + '.ids')).write_bytes(struct.pack(f'<{n}I', *probe.boundary(n)))
        expected = [str(room), '--independent-raw', '2', '--model', str(sources[0]),
                    '--table', str(sources[1]), '--table-copy', str(sources[2]),
                    '--mod', str(pack / 'mod'), '--prompt-mod', str(pack / 'pmod'),
                    '--prompt-way', '31', '--prompt-rows', '128', '--context', '262144', '--cache',
                    'q8', '--router-bf16', '--check-bounds', '--code-list',
                    ','.join(str(pack / (name + '.txt')) for name in probe.CODE),
                    '--draft', str(sources[3]), '--draft-q8', str(sources[4]), '--spec-conf', '0.80',
                    '--arm', (pack / 'arm.txt').read_text().strip()]
        for label in probe.CASES:
            expected.extend(['--case', f'{label}:{folder}/{label}.ids:12'])
        settings = {'HY41_TRACE_COMMITTED': '2', 'HY41_RESET_FAR_PADDING': '1',
                    'VJ_HY41_FAR_QUERY': '1', 'VJ_HY41_LOAD': 'fast'}
        def run(cmd, extra):
            return subprocess.run(cmd, env={**settings, **extra}, check=False, timeout=12,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True)
        a = run(expected, {})
        print(a.stdout, end='')
        if a.returncode or a.stderr:
            sys.exit(f'CPU planner failure rc={a.returncode} {a.stderr}')
        ranks = re.findall(r'^CPU rank=(\d+) sum=(\d+) expected=(\d+)$', a.stdout, re.M)
        assert [int(r) for r, _, _ in ranks] == [0, 1, 2]
        for c, planned, expected_bytes in ranks:
            assert int(expected_bytes) == probe.BASE[int(c)] + probe.EXTRA
            assert abs(int(planned) - int(expected_bytes)) <= 2**20
        cases = [
            (expected, {'HY41_RESET_FAR_PADDING': '0'}),
            (expected, {'HY41_TRACE_COMMITTED': '1'}),
            (expected, {'ROOM_COUNT': '1'}),
            (expected, {'HY41_BEST': 'disabled'}),
            (expected + ['--arena', '0'], {}),
            (expected + ['--arena', '30.05'], {}),
            ([s for s in expected if s != '--check-bounds'], {}),
            ([s if s != '262144' else '1048576' for s in expected], {}),
            ([s if s != 'q8' else 'q5' for s in expected], {}),
            ([s if not s.endswith('.ids:12') else s[:-2] + '13' for s in expected], {}),
            *[(expected[:2] + [str(w)] + expected[3:], {}) for w in (1, 3, 4)]
        ]
        for cmd, extra in cases:
            b = run(cmd, extra)
            assert b.returncode == 1 and 'CPU REJECT' in b.stderr and 'BOUNDED_ROOM' not in b.stdout, b
        print(f'PASS CPU planner only, three exact room plans and {len(cases)} negative admissions, no KFD')


if __name__ == '__main__':
    main()
