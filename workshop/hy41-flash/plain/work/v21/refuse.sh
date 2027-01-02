#!/bin/bash
# refuse.sh   what the release must refuse without a card: every trial switch without --trial, wrong batch, both ways back at once, too long prompts. And --help must name no trial way.
cd "$(dirname "$0")"; O=/srv/dev-bulk/builds/hy41/prefill/engine_v21; STATE=/tmp DEC=/tmp; . ./engine_args21.sh; bad=0; n=0; T=$(mktemp -d)
t() { local want=$1 p=$2 b=$3; shift 3; PROMPTS=$p engine_args $b read $T "$@"; o=$(timeout 100 ../../../light.sh $O/hy41_prefill_engine --dry "${A[@]}" 2>&1); rc=$?; n=$((n+1)); if [ "$want" = ok ]; then [ $rc = 0 ] && grep -q '^DRY PASS' <<< "$o"; else [ $rc != 0 ] && grep -q "FATAL.*$want" <<< "$o" && ! grep -q '^DRY PASS' <<< "$o"; fi && echo "ok  $p $b $* | $(grep -m1 -E 'FATAL|^DRY PASS' <<< "$o" | cut -c1-140)" || { bad=$((bad+1)); echo "BAD $p $b $* rc=$rc | $(tail -1 <<< "$o" | cut -c1-200)"; }; }
t ok 200 64; t ok 200 64 --same8; t ok 200 64 --exact64; t ok 2040 64
S=$(grep -oE 'a == "--[a-z0-9-]+"' /srv/dev-bulk/builds/hy41/plain/v21/tools/hy41_prefill_engine.cpp | sed 's/.*"\(--.*\)"/\1/' | sort -u); m=0
for s in $S; do case $s in --help|--trial|--model|--table|--mod|--case|--decode-after|--batch|--allow-large-batch|--context|--repeat|--arena|--expect|--dry|--same8|--exact64) continue;; esac; m=$((m+1)); v=(); case $s in
  --decodings|--state|--out) v=($T);; --trace) v=($T/x);; --budget|--pause|--layers|--against) v=(1);; --ends) v=(129);; --ends-also) v=(same8);; --arm-list) v=(exact64,rows128all);; --trace-at) v=(0:64);; esac; t "$s belongs to trials\|--all meant" 200 64 $s "${v[@]}"; done
t "one of " 200 64 --same8 --exact64; t "the release reads with --batch 64" 200 32; t "the release reads with --batch 64" 200 128; t "exceeds context 2048" 2041 64; t "exceeds context 2048" 2049 64; t "unknown argument" 200 64 --nonsense
h=$($O/hy41_prefill_engine --help); rc=$?; for w in rows128 bundle attend attsmall split arm-list ends relay all64 trial; do grep -q -- "$w" <<< "$h" && { bad=$((bad+1)); echo "BAD help names $w"; }; done; [ $rc = 0 ] && grep -q -- '--case NAME' <<< "$h" || { bad=$((bad+1)); echo "BAD help"; }
rm -r $T; echo "REFUSALS bad=$bad of $n, $m trial switches"
