set -e
S=vj_hy41_q8_row1.hip; N=vj_hy41_q8_row1
for a in "a1 " "a2 -DVJ_HY_AHEAD=2" "ro -DVJ_HY_READONLY"; do set -- $a; l=$1; shift
 ./hs.sh $l nb12 $S "$@"; ./hs.sh $l nb8 $S -DVJ_HY_NB=8 -DVJ_HY_NAME=${N}_nb8 "$@"; ./hs.sh $l nb24 $S -DVJ_HY_NB=24 -DVJ_HY_NAME=${N}_nb24 "$@"
done
./probe.sh hy41_row1_probe
