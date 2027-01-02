cd /srv/dev-bulk/builds/m5n/batch2/work
P=vj_m5n_push.hip
sh mut.sh p_none $P 'slot[e] = i - q * 3u;' 'slot[e] = i - q * 3u;' &
sh mut.sh p_order $P 'me == 1u ? 0.0f + x0 + own + x1' 'me == 1u ? 0.0f + x0 + x1 + own'
wait
