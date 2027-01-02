set -e
S=vj_hy41_q8_row1.hip; N=vj_hy41_q8_row1
./hs.sh m1 nb12 $S -DVJ_HY_FMTS=5 -DVJ_HY_VGPR=48
./hs.sh h1 nb12 $S -DVJ_HY_FMTS=2 -DVJ_HY_VGPR=48
./hs.sh a1x nb12 $S
./probe.sh hy41_row1_probe hy41_row1_probe2
