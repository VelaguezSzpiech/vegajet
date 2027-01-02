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
    out = Path(sys.argv[1]).absolute()
    room = out / 'room'
    if room.is_symlink() or out.resolve().parent.name != 'slots' or __debug__ is False:
        raise ValueError('unknown planner provenance or assertions disabled')
    subprocess.run(['sha256sum', '-c', '--quiet', str(out / 'binary.sha256')], check=True)
    pack_rows = (262144 - 2048) // 4
    record_bytes = 576 * 4 + 9 * 4 * 2  # Q8 payload and FP16 scales
    packed = 12 * pack_rows * record_bytes
    assert packed == 1853964288
    local = 3 * (probe.EXTRA - packed) + 2 * 12 * ((record_bytes + 255) // 256 * 256)
    assert local == 1458456576
    private = dict(a2633=2633, b3497=3497, c2177=2177, d2306=2306)
    names = subprocess.check_output(['nm', '-C', str(room)], text=True)
    if re.search(r'kfd::Device::(?!PackItem)|unused_main|kfd_ioctl', names):
        raise ValueError('unexpected device dependency in CPU planner')
    pack = Path(os.environ['VEGAJET_HY41_PIN']).absolute()
    sources = [Path(row.split(maxsplit=1)[1]) for row in (pack / 'models.size').read_text().splitlines()][:5]
    # Build matching argv for the CPU-only executable. It reads kernel packing
    # lists, GGUF metadata, and four distinct short inputs. No KFD library linked.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        for label, n in private.items():
            (folder / (label + '.ids')).write_bytes(struct.pack(f'<{n}I', *probe.boundary(n)))
        expected = [str(room), '--striped-raw', '4', '--model', str(sources[0]),
                    '--table', str(sources[1]), '--table-copy', str(sources[2]),
                    '--mod', str(pack / 'mod'), '--prompt-mod', str(pack / 'pmod'),
                    '--prompt-way', '31', '--prompt-rows', '128', '--context', '262144', '--cache',
                    'q8', '--router-bf16', '--check-bounds', '--code-list',
                    ','.join(str(pack / (name + '.txt')) for name in probe.CODE),
                    '--draft', str(sources[3]), '--draft-q8', str(sources[4]), '--spec-conf', '0.80',
                    '--arm', (pack / 'arm.txt').read_text().strip()]
        for label in private:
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
        cap, = re.findall(r'^BOUNDED_ROOM slots=4 context=262144 bytes=(\d+) reserve=209715200$', a.stdout, re.M)
        assert int(cap) <= 30.05 * 2**30 + (2 << 20)
        assert (int(cap) - packed) % (2 << 20) == 0
        for c, planned, expected_bytes in ranks:
            assert int(cap) - int(expected_bytes) >= 200 * 2**20
            assert int(expected_bytes) == probe.BASE[int(c)] + local + packed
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
            *[(expected[:2] + [str(w)] + expected[3:], {}) for w in (1, 2, 3, 5)],
            (expected[:-2], {}),
            (expected[:-2] + expected[-4:-2], {}),
            ([s.replace('--striped-raw', '--independent-raw') for s in expected], {})
        ]
        for cmd, extra in cases:
            b = run(cmd, extra)
            assert b.returncode == 1 and 'CPU REJECT' in b.stderr and 'BOUNDED_ROOM' not in b.stdout, b
        print(f'PASS CPU planner only, three exact room plans and {len(cases)} negative admissions, no KFD')


if __name__ == '__main__':
    main()
