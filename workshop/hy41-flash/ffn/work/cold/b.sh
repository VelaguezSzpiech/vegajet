cd /srv/dev-bulk/builds/hy41/ffn/trips2; for f in 0 -1 -2; do echo "fetch $f dram 450"; export PAR=dram=450,fetch=$f
python3 -B /srv/dev/projects/hy41-flash/ffn/work/cold/q.py vj_hy41_q8_row1_nb8 - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/out.hsaco hand/mod/vj_hy41_out_t.hsaco hand48/mod/vj_hy41_out_t.hsaco o4842.hsaco
python3 -B /srv/dev/projects/hy41-flash/ffn/work/cold/q.py vj_hy41_lin_qk - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_lin.hsaco hand48/mod/vj_hy41_trips2.hsaco; done
