cd /srv/dev-bulk/builds/hy41/ffn/trips2; q(){ python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/q.py vj_hy41_q8_row1_nb8 - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/out.hsaco hand/mod/vj_hy41_out_t.hsaco o4851.hsaco o4842.hsaco o4841.hsaco; }
q; echo "dram 450"; PAR=dram=450 q
for d in 0 1; do [ $d = 1 ] && { export LS_PAR='{"dram": 450.0}'; echo "dram 450"; }
for c in "3 3" "3 2" "2 3"; do set -- $c; echo "== 48 registers, router $1, routed_down $2 ahead"; bash /srv/dev/projects/hy41-flash/ffn/work/trips2/crit.sh c48$1$2_$d -DVJ_HY_FLAT -DVJ_HY_VGPR=48 -DVJ_HY_WIDE=$1u -DVJ_HY_DOWN=$2u; done; done
