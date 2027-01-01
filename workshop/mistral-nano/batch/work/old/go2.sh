W=/srv/dev-bulk/builds/m5n; B=$W/batch/work; cd $B
q() { sh $W/wins/work/gq.sh "$@" > q.out; cat q.out; grep -q "^rc=0 " q.out && ! gpuq status | grep -q "HOLD"; }  # gq.sh itself always exits 0
while pgrep -f 'work/go1.sh$' >/dev/null; do sleep 4; done
rm -f l_*.log l_*.check r_*.log r_*.check
q m5n-lanes-small 295 env K=2048 sh syn_k.sh || { echo "stopped here"; exit 1; }
q m5n-lanes-small64 295 env K=64 sh syn_k.sh || { echo "stopped here"; exit 1; }
q m5n-lanes-eos 90 sh syn_eos.sh || { echo "stopped here"; exit 1; }
sh syn_check.sh | tee syn.verdict
[ "$(grep -c ' 0 failures' syn.verdict)" = 9 ] || { echo "small model not clean: real weights not started"; exit 1; }
q m5n-lanes-real 290 env LANES="1 4" sh real_run.sh || { echo "stopped here"; exit 1; }
q m5n-lanes-real8 150 env LANES=8 sh real_run.sh || { echo "stopped here"; exit 1; }
sh real_check.sh
