cd /srv/dev-bulk/builds/m5n/mtpfast/work; sh ../../wins/work/gq.sh m5n-mtpfast4-smoke 170 sh synth4.sh
for f in t4.log t4_64.log; do python3 ../src/tests/m5n_fast_emu/requests.py check $f > $f.check; echo "$f: $(tail -1 $f.check)"; grep -E 'DIFFERS|FAIL|NOT ON' $f.check | head; tail -2 $f | cut -c1-200; grep -o '"fast_steps":[0-9]*' $f | sort | uniq -c | sort -rn | head -4; done
