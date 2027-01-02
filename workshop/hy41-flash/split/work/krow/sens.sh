cd /srv/dev-bulk/builds/hy41/split9/krow; T="timeout 900 python3 -B /srv/dev/projects/hy41-flash/split/work/krow/ksens.py"; M=/srv/dev-bulk/builds/hy41/split9/engk/mod
echo "== 1 row"; $T d1.txt $M lin_qk q8s_val lin_in4 q8_row1_nb8 one_l16
for k in 4 2; do echo "== $k rows, today"; $T d$k.txt $M rm_qk rm_val rm_in4 rows_lane8 rows_q8s16; echo "== $k rows, new q_b"; $T d${k}n.txt $M rmq; done
