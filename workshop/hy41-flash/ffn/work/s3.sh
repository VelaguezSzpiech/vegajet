#!/bin/bash
# s3.sh build | sim    today's ffn_out over fewer rows: what a launch of 3.3 MB (either split of routed_up) would take. Simulator, bits checked by the probe.
O=/srv/dev-bulk/builds/hy41/ffn; cd /srv/dev/projects/hy41-flash/ffn
if [ $1 = build ]; then cd codepack; sed 's/hy41_rows_probe.cpp/s3_out_probe.cpp/; s#-o $O/rows/probe#-o $O/s3/probe#' ../work/rows/probe.sh > ../work/s3-probe.sh; timeout 900 ../../light.sh bash ../work/s3-probe.sh; exit; fi
export ITERS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 TMPDIR=$O/s3 ONLY=routed KS=1
for v in "3072 240" "3072 180" "3072 120"; do set -- $v; OUTR=$1 OUTG=$2 timeout 900 ../sim.sh python3 -B ../../irongate/sim/record.py --out work/s3-$1-$2.jsonl -- $O/s3/probe $O/join/mod-next $O/rows/run-walk/mod $O/rows/real14.bin > work/s3-$1-$2.log 2>&1; echo "$v rc $?"; grep -E "one row|k=1|PASS|FAIL" work/s3-$1-$2.log; python3 -B work/rows/per_launch.py work/s3-$1-$2.jsonl; done
