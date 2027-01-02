set -e
S=vj_hy41_exp_row1.hip
./hs.sh base vj_kfd_base vj_kfd_base.hip
for A in 1 2 3; do V=48; [ $A = 3 ] && V=64; W=$V; [ $A -ge 2 ] && W=64
for F in "23 iq4xs" "21 iq3s"; do set -- $F
./hs.sh e$A gu$1 $S -DVJ_HY_FMT=$1 -DVJ_HY_NAME=vj_hy41_gu_row1_$2 -DVJ_HY_AHEAD=$A -DVJ_HY_VGPR=$V
./hs.sh e$A down$1 $S -DVJ_HY_FMT=$1 -DVJ_HY_DOWN=1 -DVJ_HY_NAME=vj_hy41_down_row1_$2 -DVJ_HY_AHEAD=$A -DVJ_HY_VGPR=$W
done; done
./probe.sh hy41_exp_probe; ./probe.sh hy41_row1_probe
