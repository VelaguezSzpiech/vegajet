#!/usr/bin/env python3
# pack1_gates.py: write the runtime gate table header for the probe build from this source tree.
import re
from pathlib import Path
R = Path('/srv/dev/projects/hy41-flash/dsexp')
B = Path('/srv/dev-bulk/builds/hy41/dsexp/pack1')
out = B / 'core/generated'
out.mkdir(parents=True, exist_ok=True)
lines = []
for l in (R / 'src/ops/kernels/hsaco_gates.txt').read_text().splitlines():
    m = re.match(r'^([A-Za-z0-9_]+)\s+(stream|tiled)(?:\s+(\d+))?\s*$', l)
    if m:
        lines.append('    {"%s", KernelClass::%s, %su},\n' % (m.group(1), m.group(2).capitalize(), m.group(3) or 0))
(out / 'hsaco_gates.inc').write_text(''.join(lines))
print('gates:', len(lines))
