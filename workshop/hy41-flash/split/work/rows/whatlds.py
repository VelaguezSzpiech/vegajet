#!/usr/bin/env python3
# whatlds.py TRACE...   local memory costs scaled in a copy of a stored trace, alone and with other limits; the simulator itself is not touched
import os, sys
sys.path.insert(0, '/srv/dev/projects/irongate/sim')
import numpy as np, card
V = [('as is', {}), ('arithmetic half', dict(valu_cost=.53)), ('memory 857', dict(dram=857., l2=1e4)), ('memory free', dict(dram=1e7, l2=1e7)), ('launch start free', dict(launch=0, group=0, group_wave=0)),
     ('arithm half + memory free', dict(valu_cost=.53, dram=1e7, l2=1e7)), ('no latency', dict(lat_l1=4, lat_l2=4, lat_dram=4, lat_lds=4, lat_sm=4, lat_sm_miss=4))]
for f in sys.argv[1:]:
    b = bytearray(open(f, 'rb').read()); h = np.frombuffer(b, np.uint64, 8); zo, no, ng, ze = int(h[1]), int(h[2]), int(h[6]), int(h[7]); assert ze == 12
    ops = np.frombuffer(b, np.uint8, zo * no, 64).reshape(no, zo); unit = ops[:, 20:24].copy().view(np.int32)[:, 0]
    print(f.split('/')[-1], 'default dram', card.DEFAULT['dram'])
    for s in [float(x) for x in os.environ.get("LOCAL", "1,.66,.4").split(",")]:
        c = bytearray(b); p = 64 + zo * no
        n = 0
        while p < len(c):
            e, l = np.frombuffer(c, np.uint64, 2, p); e, l = int(e), int(l); p += 16
            ev = np.frombuffer(c, np.uint32, 3 * e, p).reshape(e, 3); m = unit[ev[:, 0]] == 2; ev[m, 1] = np.maximum(20, ev[m, 1] * s); p += 12 * e + 8 * l; n += 1
        t = os.environ['TMPDIR'] + '/whatlds.trc'; open(t, 'wb').write(c); r = card.Stored(t).play([v for _, v in V], 4)
        print(f'  local x{s}', n, ' '.join(f'| {k} {x["us"]:.2f}' for (k, _), x in zip(V, r)), '| busy', round(r[0]['lds'] / 60 / 1725, 1), round(r[0]['alu'] * 4 / 240 / 1725, 1))
