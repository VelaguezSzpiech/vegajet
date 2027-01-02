# arms.sh  sourced: ARMS of round 1 (kexp's b1 = burst arguments as the baseline, and mine)
B=/srv/dev-bulk/builds/hy41/q8/hs; K=/srv/dev-bulk/builds/hy41/kexp/hs; A=""
for n in 8 12 24; do A="$A,b1_$n:$K/b1/nb$n.hsaco:vj_hy41_q8_row1_nb$n:k:$n"; done
for g in 4 8 16; do A="$A,l$g:$B/s/l$g.hsaco:vj_hy41_q8s_l$g:s:$g"; done
A="$A,m8:$B/s/m8.hsaco:vj_hy41_q8s_m8:s:8,m16:$B/s/m16.hsaco:vj_hy41_q8s_m16:s:16,f1x3:$B/s/f1x3.hsaco:vj_hy41_q8s_f1x3:f3:1,f4x2:$B/s/f4x2.hsaco:vj_hy41_q8s_f4x2:f2:4"
A="$A,f8x2:$B/s/f8x2.hsaco:vj_hy41_q8s_f8x2:f2:8,f16x3:$B/s/f16x3.hsaco:vj_hy41_q8s_f16x3:f3:16"; 
A="$A,x2:$B/s/x2.hsaco:vj_hy41_q8s_x2:f3x2:8,x3:$B/s/x3.hsaco:vj_hy41_q8s_x3:f2x3:8,x4:$B/s/x4.hsaco:vj_hy41_q8s_x4:f3x4:4,x6:$B/s/x6.hsaco:vj_hy41_q8s_x6:f2x6:4"; ARMS=${A#,}
