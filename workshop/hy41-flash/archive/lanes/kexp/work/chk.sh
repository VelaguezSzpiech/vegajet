# same code after the move of the primitives into vj_hy41_simd.hiph?
for f in "23 gu23 gu_row1_iq4xs 0" "21 down21 down_row1_iq3s 1"; do set -- $f; ./hs.sh s2 $2 vj_hy41_exp_row1.hip -DVJ_HY_FMT=$1 -DVJ_HY_DOWN=$4 -DVJ_HY_NAME=vj_hy41_$3 -DVJ_HY_AHEAD=2 -DVJ_HY_VGPR=$([ $4 = 1 ] && echo 64 || echo 48); done
./hs.sh s2 nb12 vj_hy41_q8_row1.hip
