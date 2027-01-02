#!/bin/bash
# s3-warm.sh sim | run    launches with a warm and a cold L2. sim: bits and addresses in the published simulator (its L2 is empty at every start, so no difference there); run: inside card.sh
B=/srv/dev-bulk/builds/hy41/ffn; F=$B/s3/run; export VJ_VA_SLIDE=${VJ_VA_SLIDE:-1} VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1; cd /srv/dev/projects/hy41-flash/ffn/work
if [ $1 = sim ]; then mkdir -p $F; cp $B/s3/warm_probe $F/probe; (cd $F; sha256sum probe ../../join/mod-next/{vj_kfd_base,vj_hy41_q8s_attn,ffn_in,out}.hsaco > ALL.sha256)
  ITERS=1 SIM_WORKERS=4 TMPDIR=$B/s3 timeout 1500 ../../sim.sh python3 -B ../../../irongate/sim/record.py --summary $PWD/s3-warm.json --out $PWD/s3-warm.jsonl -- $F/probe $B/join/mod-next $B/rows/real14.bin > s3-warm-cpu.log 2>&1; echo "rc $?" >> s3-warm-cpu.log
  { echo "simulator $(tail -1 ../../../irongate/sim/VERSIONS | cut -d' ' -f1)"; python3 -B rows/per_launch.py s3-warm.jsonl; cat s3-warm.json; } > s3-warm-sim.json.txt; exit; fi
(cd $F && sha256sum --quiet -c ALL.sha256) || exit 3; grep -qa VJ_VA_SLIDE $F/probe && [ "$VJ_VA_SLIDE" = 1 ] || { echo 'no address slide'; exit 3; }
exec env ITERS=60 timeout 40 $F/probe $B/join/mod-next $B/rows/real14.bin
