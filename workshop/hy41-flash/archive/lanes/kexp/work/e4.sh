set -e
S=vj_hy41_exp_row1.hip
for F in "23 iq4xs" "21 iq3s"; do set -- $F
./hs.sh ero gu$1 $S -DVJ_HY_FMT=$1 -DVJ_HY_NAME=vj_hy41_gu_row1_$2 -DVJ_HY_AHEAD=1 -DVJ_HY_READONLY
./hs.sh ero down$1 $S -DVJ_HY_FMT=$1 -DVJ_HY_DOWN=1 -DVJ_HY_NAME=vj_hy41_down_row1_$2 -DVJ_HY_AHEAD=1 -DVJ_HY_READONLY
done
./probe.sh hy41_exp_probe
