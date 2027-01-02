set -e
S=vj_hy41_q8_row1.hip
for n in 8 12 24; do ./hs.sh b1 nb$n $S -DVJ_HY_NB=$n -DVJ_HY_NAME=vj_hy41_q8_row1_nb$n; done
./hs.sh b1r nb12 $S -DVJ_HY_READONLY
./hs.sh m2 nb12 $S -DVJ_HY_FMTS=5 -DVJ_HY_VGPR=48
./hs.sh m3 nb12 $S -DVJ_HY_FMTS=5 -DVJ_HY_VGPR=48 -DVJ_HY_WIDE=2
./hs.sh h2 nb12 $S -DVJ_HY_FMTS=2 -DVJ_HY_VGPR=48
./hs.sh h3 nb12 $S -DVJ_HY_FMTS=2 -DVJ_HY_VGPR=48 -DVJ_HY_WIDE=2
./probe.sh hy41_exp_probe; ./probe.sh hy41_row1_probe
