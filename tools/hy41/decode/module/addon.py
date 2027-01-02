# SPDX-License-Identifier: AGPL-3.0-only
"""Select only the two new entry points from the pinned F-01 translation unit."""
from pathlib import Path


def lines(filename, *ranges):
    src = (Path('src/ops/kernels') / ('vj_hy41_' + filename)).read_text().splitlines(True)
    return ''.join(''.join(src[first-1:last]) for first, last in ranges)


# Input revision fixed by apply.sh. Keep shared helpers, not the seven M3 definitions.
text = (lines('stripe_index.hip', (1, 3)) + lines('index.hip', (1, 18)) +
        lines('stripe_scan.hiph', (1, 52), (59, 60), (114, 317), (319, 319)) +
        lines('stripe_index.hip', (6, 6)))
Path('addon.hiph').write_text(text.replace('// Alternative module to vj_hy41_index, not to be loaded alongside it.', '// D02 companion to the pinned stripe module.'))
Path('addon.hip').write_text('#include "addon.hiph"\n')
