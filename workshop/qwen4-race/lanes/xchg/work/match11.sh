#!/bin/bash
# Diagnostic only. Verify small-M correctness of using the already gated
# split kernel, before changing dispatch. No simulator timing includes PCIe.
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SIM_WORKERS=3
nice -n 19 python3 -B - "$O" <<'PY'
import sys,pathlib
O=pathlib.Path(sys.argv[1]);exec(open('work/vectors.py').read().split('x.tofile')[0]);x.tofile(O/'match.bin')
p=pathlib.Path('src/swarm-probe/xchg.cpp').read_text();p=p.replace('for (unsigned M:{9,16,17,30,32,33,65,96})','for (unsigned M:{1,2,3,4,5,6,7,8,9})').replace('M==9 || M==33 || M==65','M%3==0')
(O/'match.cpp').write_text(p)
p=pathlib.Path('work/ready.cpp').read_text().replace('a.hc.M=8; vj_q4_ar_hc_ahead<<<dim3(4,8)','vj_q4_ar_hc_ahead<<<dim3(4,m)')
(O/'smalls.cpp').write_text(p)
PY
nice -n 19 g++ -ffp-contract=off -std=c++20 -O2 -Isrc $O/match.cpp -o $O/check-match
nice -n 19 $O/check-match $O/match.bin stripe
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -std=c++20 $O/smalls.cpp -o $O/smalls -Wl,-rpath,$R/lib
for m in 8 4 1; do
 tail -1 /srv/dev/projects/irongate/sim/VERSIONS
 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/smalls $m
done
