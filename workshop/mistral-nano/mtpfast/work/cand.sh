cd /srv/dev-bulk/builds/m5n/mtpfast/work; C="python3 ../src/tests/m5n_fast_emu/requests.py check"
sed 's#/t1/#/t2/#g; s#fast.log#t2.log#; s#fast64.log#t2_64.log#' synth.sh > synth2.sh
sh ../../wins/work/gq.sh m5n-mtpfast2-smoke 170 sh synth2.sh
for f in t2.log t2_64.log; do $C $f > $f.check; echo "$f: $(tail -1 $f.check)"; grep -E 'DIFFERS|FAIL' $f.check | head -8; done
