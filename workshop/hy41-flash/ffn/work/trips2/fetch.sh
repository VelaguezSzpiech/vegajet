cd /srv/dev-bulk/builds/hy41/ffn/trips2; for F in 100 200; do export PAR="fetch=$F" LS_PAR="{\"fetch\": $F}"; echo "fetch $F"
python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/q.py vj_hy41_q8_row1_nb8 - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/out.hsaco hand/mod/vj_hy41_out_t.hsaco o42.hsaco
python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/q.py vj_hy41_lin_qk - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_lin.hsaco hand/mod/vj_hy41_trips2.hsaco
[ $F = 100 ] && { bash /srv/dev/projects/hy41-flash/ffn/work/trips2/crit.sh fbase; bash /srv/dev/projects/hy41-flash/ffn/work/trips2/crit.sh fnew -DVJ_HY_FLAT -DVJ_HY_VGPR=64; }; done
