#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Reuse sealed-stripes-v4-p1's reviewed scalar checks for arbitrary active sets."""
import hashlib
from pathlib import Path
import re
import sys
import textwrap

HERE = Path(__file__).resolve().parent
PIN = '00ec35c13909ed91167aa00a8806c42f3c9505acf440bec39a8b4135f1d303c3'


def main(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError('wrong sealed graph fixture')
    lines = raw.decode().splitlines(keepends=True)
    src = (HERE / 'test_graph.cpp.in').read_text()

    def insert(label, lo, hi, *, adjust=(), indent=0):
        nonlocal src
        body = textwrap.dedent(''.join(lines[lo - 1:hi])).rstrip()
        for original, replacement in adjust:
            if original not in body:
                raise ValueError(('wrong fixture fragment', label, original))
            body = body.replace(original, replacement)
        key = '@' + label + '@'
        if src.count(key) != 1:
            raise ValueError(label)
        src = src.replace(key, textwrap.indent(body, ' ' * indent))

    insert('PREAMBLE', 1, 31)
    insert('PLAN', 129, 170)
    insert('REPLAY', 231, 235)
    insert('PREPARE', 220, 227, indent=8)
    insert('ALLOCATE', 250, 295, indent=8)
    insert('SCALAR', 377, 408, indent=12, adjust=(
        ('rows.row(x0, m)', 'extra[m]'), ('rows.row(fb0, m)', 'fbs[m]')))
    insert('BUILD', 422, 430, indent=12)
    insert('SERIAL', 436, 476, indent=12)
    insert('MERGE', 478, 557, indent=12)
    insert('RECORD', 561, 564, indent=12)
    insert('PREMERGE', 566, 571, indent=16)
    insert('ROUTE', 586, 622, indent=24, adjust=(
        ('if (q.row && !std::strcmp(a.kernel,"vj_hy41_far_pack"))',
         'if (!std::strcmp(a.kernel,"vj_hy41_far_pack") && run.slot(q.row))'),
        ('if (q.row && !std::strcmp(a.kernel,"vj_hy41_far_gather") &&',
         'if (!std::strcmp(a.kernel,"vj_hy41_far_gather") && run.slot(q.row) &&'),
        ('Store::owner(q.row,l)', 'Store::owner(run.slot(q.row),l)'),
        ('stripes.home(q.row,l)', 'stripes.home(run.slot(q.row),l)')))
    if re.search('@[A-Z]+@', src):
        raise ValueError('incomplete graph fixture')
    sys.stdout.write(src)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
