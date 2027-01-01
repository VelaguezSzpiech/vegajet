#!/bin/bash
# Each explicitly reviewed arm only; card.sh/pytest run all gates again. Stop on any nonzero outcome.
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spd/src
w=../work
case $1 in
 I) trial=M2-exact; slug=hy41_far_query,hy41-direct4,hy41-reader-pair; ref=Q-A1; block=integrated; from=20403; to=18632; delta=1771; why='A-direct4 + B-query plus C reader; recheck unchanged 6/6 and final combined speed, no additive claim';;
 T) trial=B-both-01; slug=hy41-rmp,hy41-far-one; ref=Q-B1; block=rmp_one; from=18637; to=17881; delta=756; why='Separate widths: private attention for 2-4 rows and shipped far-one forms for 1, vs B-query only, do not add forecasts';;
 G) trial=A-merges-01; slug=hy41-merges; ref=Q-A1; block=index_merge; from=1287; to=901.44; delta=385.56; why='Batch independent sender list triplets with wave masks; simulator sees full lists, card must cover polling too';;
 R) trial=B-rmp-01; slug=hy41-rmp; ref=Q-B1; block=private_attention; from=18637; to=17881; delta=756; why='B-query baseline, batch per-row private gathered regions plus gate; independent rows must retain exact bits';;
 M) trial=M1-exact; slug=hy41_far_query,hy41-direct4; ref=Q-A1; block=scan_query; from=20403; to=18632; delta=1771; why='Combined far query and direct scan vs installed A; require at least single-query patch gain, not additive';;
 *) exit 2;;
esac
if [[ ! -e $w/cards/$trial.log ]]; then bash $w/run_one.sh "$trial" > "$w/$trial.out" 2>&1; fi
grep -q '^1 passed' "$w/$trial.runner"; grep -q '^PASS tokens and best logits' "$w/$trial.runner"
python3 -B ../../loop.py spd MEASURE "spd/work/cards/$ref.log" "$why"
python3 -B ../../loop.py spd RANK "$block" "$from" "$to" "$why"
python3 -B ../../loop.py spd LOOKUP "Exact first and continuation streams passed in $trial; no previous paired result for $block in this configuration. $why"
python3 -B ../../loop.py spd PROVE "$slug"
python3 -B ../../loop.py spd CPU "$slug"
for arm in A1 B1 A2; do
  args=(); if [[ $arm == B1 ]]; then args=("$1-A1" 1 "$delta"); fi
  bash $w/run_one.sh "$1-$arm" "${args[@]}" > "$w/$1-$arm.out" 2>&1
done
python3 -B $w/pair.py "$1" 1 "$delta"
