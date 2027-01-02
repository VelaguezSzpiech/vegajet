#!/bin/bash
# e2e.sh FOLDER OUT: the same real programs on one version of the simulator; compare with e2e_cmp.py
S=$1; O=$2; mkdir -p $O; D=/srv/dev/projects/ds41-iq1m; export SIM_WORKERS=3; R=/srv/dev-bulk/irongate/scripts/run.sh
r(){ n=$1; shift; /usr/bin/time -f "$n %e s %M KB" -a -o $O/time.txt timeout 600 $R python3 $S/record.py --out $O/$n.jsonl -- "$@" > $O/$n.out 2>&1; echo "$n rc $?"; }
cd $D/dsdense/work/trials/mixm6 && r mixm6 ./probe_mixm6 mod/vj_ds41_iq1m_state.hsaco mod/vj_ds41_iq1m_dense_m6_f32.hsaco mod/vj_ds41_iq1m_mixpair_m6.hsaco
r ops3 stdbuf -oL /srv/dev/projects/irongate/sim/bench/ops3
B=/srv/dev-bulk/builds/hy41/ffn; cd /srv/dev/projects/hy41-flash/ffn/work/rows; export ONLY="ffn_in ffn_out" KS=14 ITERS=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1; r lane12 $B/rows/probe $B/join/mod-next $B/rows/mod $B/rows/real14.bin
