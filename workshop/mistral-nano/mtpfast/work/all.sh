cd /srv/dev-bulk/builds/m5n/mtpfast/work; C="python3 ../src/tests/m5n_fast_emu/requests.py check"
sh ../../wins/work/gq.sh m5n-mtpfast-smoke 170 sh synth.sh
for f in fast.log fast64.log; do $C $f > $f.check; echo "$f: $(tail -1 $f.check)"; grep -E 'DIFFERS|FAIL' $f.check | head -8; tail -1 $f | cut -c1-140; done
sh ../../wins/work/gq.sh m5n-mtpfast-real 298 sh real.sh; $C real.log; tail -1 real.log | cut -c1-140
