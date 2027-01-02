cd /srv/dev/projects/hy41-flash/split/work/prefill128; P="timeout 2000 python3 -B g.py"
for x in '{"chan_hash":0}' '{"l2_shift":6,"l2_hash":0}' '{"chan_hash":0,"l2_shift":6,"l2_hash":0}'; do echo "$x"; PX="$x" $P router,kv_a,sh_down base; done; echo DONE
