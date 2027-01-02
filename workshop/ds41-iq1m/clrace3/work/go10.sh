cd /srv/dev/projects/ds41-iq1m; W=$PWD/clrace3/work; rm -f $W/v9held.out
while pgrep -f "build.sh c5" >/dev/null; do sleep 3; done
touch clrace3/src/tools/iq_spec_decode.hpp
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 bash $W/build.sh c6 $PWD/clmega/work/mod/m15 2>&1 | grep -E "error|built"
[ $(strings $W/b/c6/iq | grep -c "early-timeline\|costs-lazy") -ge 2 ] || { echo "build has not both arms"; exit 1; }
cd clrace3/src; git add -A; git commit -q --author="VegaJet Coordinator <vegajet@local>" -m "Draft: rows of steps without a draft are committed together before the next draft (arm 37)" -m "Proof: none off by default, joins the draft run" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: <session-link> cd ../..
export PFILE=$PWD/accept/work/prompts_held20.txt BODY=$W/mods/body_v9 BIN=c6 ARMS=31,37,36 N=64 PROMPTS=en_kitchen_chat,en_travel_thinking,en_moving_chat,de_wohnung_chat,de_reise_thinking,de_werkstatt_chat EXTRA="VJ_STEP_TIMELINE=1 VJ_DRAFT_TIMELINE_FILE=$W/draft_tl.tsv"
export DESC="Is writing prose with drafts faster with the repaired new draft model kernels than with the old ones, six new texts in one load"
for i in $(seq 60); do
  while gpuq status | python3 -c "
import json,sys
sys.exit(not any(j['state']=='waiting' and j['purpose'].startswith(('lane-clmega-','lane-clint-')) for j in json.load(sys.stdin)['jobs']))"; do sleep 20; done
  $W/run_ab.sh v9held > $W/v9held.out 2>&1; grep -q "goes first" $W/v9held.out || break; sleep 20
done
tail -4 $W/v9held.out | cut -c1-300; python3 $W/ab_tot.py $W/cards/v9held.log; grep "draft cost" $W/cards/v9held.log | cut -c1-250
