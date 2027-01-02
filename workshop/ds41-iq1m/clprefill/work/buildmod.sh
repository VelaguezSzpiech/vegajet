#!/bin/bash
# all tile kernels -> $1 (default mod)
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export OUT=$PWD/${1:-mod}; mkdir -p $OUT
python3 -I - <<'P' | xargs -P3 -L1 ./hc.sh | grep -v 'sgpr_spill_count:0 .*vgpr_spill_count:0'
import re
t=open('/srv/dev/projects/ds41-iq1m/clprefill/src/cmake/hsaco_manifest.cmake').read()
for m in re.finditer(r'^vj_hsaco_register\(NAME (vj_ds41_tile_\S+|vj_kfd_base)\s+SRC (\S+)([^)]*)\)',t,re.M):
    f=re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',m[3],re.S)
    print(m[1],m[2],*(f[1].split() if f else []))
P
cd $OUT; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS; wc -l SHA256SUMS
