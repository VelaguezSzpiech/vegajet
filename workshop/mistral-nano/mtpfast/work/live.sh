cd /srv/dev-bulk/builds/m5n/mtpfast/work; C="python3 ../src/tests/m5n_fast_emu/requests.py check"; Q="sh ../../wins/work/gq.sh"
$Q m5n-final-smoke 170 sh synth5.sh; for f in t5.log t5_64.log; do $C $f > $f.check; echo "$f: $(tail -1 $f.check)"; done
$Q m5n-live-A 298 sh liveA.sh; $C liveA.log
$Q m5n-live-B 298 sh liveB.sh; tail -1 liveB.log | cut -c1-150
