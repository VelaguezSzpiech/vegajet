#!/bin/bash
O=/srv/dev-bulk/builds/hy41/ffn/s3; cd /srv/dev/projects/hy41-flash/ffn/codepack
for r in 8 6; do timeout 900 ../../light.sh bash $O/b$r.sh 2>&1 | /usr/bin/grep -E "VGPR|rror"; done; echo BUILDS DONE; ls $O/parts8 $O/parts6 $O/parts_probe*
exec ../../sim.sh bash ../work/parts-sweep.sh
