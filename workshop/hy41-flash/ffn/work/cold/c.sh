cd /srv/dev-bulk/builds/hy41/ffn/trips2; run(){ # kernel what mod name
 rm -f tl/*; for d in 560 450; do SIM_TL=/srv/dev-bulk/builds/hy41/ffn/trips2/tl/x$d SIM_TLW=0 PAR=dram=$d python3 -B /srv/dev/projects/hy41-flash/ffn/work/cold/q.py $1 $2 $3${4:+:$4} | sed 's/(start[^)]*)//g'; done
 for f in tl/x560.*; do awk '{l=int($2/64); if(!(l in s)){s[l]=1;n++} k=$1" "l; if(!(k in g)){g[k]=1; c[$1]++}} END{m=0; for(i in c) if(c[i]>m) m=c[i]; print "   lines all groups",n,"longest wave",m}' $f; done; }
run vj_hy41_q8_row1_nb8 - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/out.hsaco; run vj_hy41_q8_row1_nb8 - hand48/mod/vj_hy41_out_t.hsaco
run vj_hy41_lin_qk - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_lin.hsaco; run vj_hy41_lin_in4 - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_trips.hsaco vj_hy41_lin_in4_t
run vj_hy41_q8s_one_l16 out /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_q8s_attn.hsaco; run vj_hy41_q8s_one_l8 out /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_q8s_attn.hsaco; run vj_hy41_q8s_val - /srv/dev-bulk/builds/hy41/draft2/eng14/mod/vj_hy41_trips.hsaco vj_hy41_q8s_val_t
