cd /srv/dev-bulk/builds/m5n/mtpfast/work; C="python3 ../src/tests/m5n_fast_emu/requests.py check"
sh ../../wins/work/gq.sh m5n-mtpfast3-smoke 170 sh synth3.sh; for f in t3.log t3_64.log; do $C $f > $f.check; echo "$f: $(tail -1 $f.check)"; done
sh ../../wins/work/gq.sh m5n-mtpfast3-real 298 sh real3.sh; $C real3.log
sh ../../wins/work/gq.sh m5n-mtpfast3-old 298 sh real3old.sh; $C real3old.log
