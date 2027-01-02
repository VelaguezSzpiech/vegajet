#!/bin/bash
# parts-final.sh   object from the source of the branch, equal to the simulated one; then lists, engine, waits, code list
O=/srv/dev-bulk/builds/hy41/ffn; cd /srv/dev/projects/hy41-flash/ffn/parts
timeout 900 ../../light.sh bash -c "OUT=$O/parts VJ_HY_ROCM=/srv/dev/opt/therock-7.12 ONLY=out_parts bash tools/hy41_ffn_build.sh kernels" 2>&1 | tail -2
cmp $O/parts/mod/out_parts.hsaco $O/s3/parts8/out_parts.hsaco && echo SAME OBJECT
timeout 900 ../../light.sh bash ../work/parts-test.sh build
timeout 1500 ../../heavy.sh bash ../work/parts-engine.sh | tail -1
timeout 900 ../../light.sh bash ../work/parts-waits.sh > ../work/parts-waits.log 2>&1; tail -9 ../work/parts-waits.log
timeout 2400 ../../sim.sh bash ../work/parts-test.sh lists > ../work/parts-lists.log 2>&1; /usr/bin/grep -E "PASS|FAIL|rc" ../work/parts-lists.log; echo FINAL DONE
