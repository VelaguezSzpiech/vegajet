S=/tmp/claude-1000/s/004247853335/scratchpad; T=/srv/dev-bulk/irongate/traces; R="nice -n 19 timeout 900 python3 /srv/dev/projects/irongate/sim/record.py"; D=/srv/dev/projects/ds41-iq1m
rm -rf $T/q8 $T/mixm6 $T/fold $T/off $T/hist $T/ops2 $T/ops3 $S/corpus.done; export SIM_WORKERS=6
python3 $S/t3tr.py > $S/p2t.out 2>&1 &
(cd $D/dsdense/work/trials/mixm6; SIM_TRACES=$T/mixm6 $R --out $S/mixm6.jsonl -- ./probe_mixm6 mod/vj_ds41_iq1m_state.hsaco mod/vj_ds41_iq1m_dense_m6_f32.hsaco mod/vj_ds41_iq1m_mixpair_m6.hsaco > $S/mixm6.out 2>&1) &
(cd $D/clunlock/work; SIM_TRACES=$T/fold timeout 150 nice -n 19 python3 /srv/dev/projects/irongate/sim/record.py --out $S/fold.jsonl -- fold/probe --run $PWD/fold/mod $PWD/lut/experts_l7.bin $D/experts/work/q1lut/experts_l4_q1.bin > $S/fold.out 2>&1) &
timeout 400 bash $S/q8tr.sh &
(cd $D/clunlock/work/opus; K=vj_ds41_iq1m_down_m6_f32_iq1s; for x in v9:$K:320 noact_v9:$K:320 v11:$K:320 offs:vj_ds41_iq1m_down_offsets_iq1s:320 v12:$K:240 v13:$K:360 even:vj_ds41_iq1m_down_even_f32_iq1s:360; do IFS=: read f k g <<<"$x"; ADD0=1 SIM_TRACES=$T/hist/$f $R --out $S/h_$f.jsonl -- $PWD/down_probe $PWD/sim/hist 1 $PWD/fix/L7.bin -- $f@$k:$g:256 > $S/h_$f.out 2>&1; done) &
(cd /srv/dev/projects/irongate/sim/bench; for o in ops2 ops3; do SIM_TRACES=$T/$o $R --out $S/$o.jsonl -- stdbuf -oL ./$o > $S/$o.sim 2>&1; done) &
wait; touch $S/corpus.done
