W=/srv/dev-bulk/builds/m5n; B=$W/batch/work; cd $B
q() { sh $W/wins/work/gq.sh "$@" > $0.out; cat $0.out; grep -q "^rc=0 " $0.out && ! gpuq status | grep -q "HOLD"; }  # gq.sh itself always exits 0
stop() { echo "stopped here"; exit 1; }
while pgrep -f 'work/go2.sh$' >/dev/null; do sleep 4; done
gpuq status | grep -q HOLD && stop
[ "$(grep -c ' 0 failures' syn.verdict)" = 9 ] && [ -s r_1.log ] || { echo "phase 1 not clean: drafts not started"; exit 1; }
rm -f s_*.log st_*.log s_*.check st_*.check rs_*
q m5n-lanes-mtp-small 295 env K=2048 sh spk.sh || stop
q m5n-lanes-mtp-small64 295 env K=64 sh spk.sh || stop
q m5n-lanes-mtp-eos 90 sh spe.sh || stop
sh spc.sh | tee spec.verdict
[ "$(grep -c ' 0 failures' spec.verdict)" = 13 ] || { echo "small model not clean: real weights not started"; exit 1; }
q m5n-lanes-mtp-real 290 sh lanes_spec_real.sh || stop
cat rs_1.check rs_3.check | tail -20
