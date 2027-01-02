cd /srv/dev-bulk/builds/hy41/ffn/trips2; export PAR="dram=450" LS_PAR='{"dram": 450.0}'; echo "dram 450"
python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/q.py vj_hy41_q8_row1_nb8 - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/out.hsaco hand/mod/vj_hy41_out_t.hsaco o42.hsaco o84.hsaco
python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/q.py vj_hy41_lin_qk - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_lin.hsaco hand/mod/vj_hy41_trips2.hsaco
bash /srv/dev/projects/hy41-flash/ffn/work/trips2/crit.sh dbase; bash /srv/dev/projects/hy41-flash/ffn/work/trips2/crit.sh dnew -DVJ_HY_FLAT -DVJ_HY_VGPR=64
