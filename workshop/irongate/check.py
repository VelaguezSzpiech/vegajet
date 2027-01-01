#!/usr/bin/env python3
"""How good is the kernel law? Every model is predicted by a fit that has never seen it (catalogs/KERNEL_OBS.json)."""
import json
import statistics as st
import sys
sys.path.insert(0, '/srv/dev/projects/ds41-iq1m/gate/math_engine')
from engine import kernel_model as k  # noqa: E402
obs = [o for o in json.loads((k.CAT/'KERNEL_OBS.json').read_text()) if o['cls'] == 'q8_dense' and o['model'] not in k.EARLY]
for m in sorted({o['model'] for o in obs}):
    c = k.solve([o for o in obs if o['model'] != m])
    for name, some in (('one row', [o for o in obs if o['model'] == m and o['rows'] == 1]), ('several rows', [o for o in obs if o['model'] == m and o['rows'] > 1])):
        e = [abs(k.dense_us(o, c)/o['us']-1) for o in some]
        if e:
            print(f'{m:12} {name:13} {len(e):2} kernels, mean error {100*st.mean(e):3.0f} %, largest {100*max(e):3.0f} %')
f = k.load()
print(f'experts, each kernel left out: mean {100*f["error"]["iq_expert"]:.0f} %, median {100*f["error_median_expert"]:.0f} %. No other model has the same expert formats, so transfer is untested.')
