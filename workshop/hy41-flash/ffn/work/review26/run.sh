#!/bin/bash
# run.sh   dry runs of the mutated copy: a switch of way 26 left off, a launch deleted, a flag changed; plus the lists with addresses of both ways
D=/srv/dev-bulk/builds/hy41/ffn/review26; R=/srv/dev/projects/hy41-flash; cd $D; export TMPDIR=$D TRACEAT=0:1920 PAUSE=0; . $R/ffn/work/trace/engine_args.sh; mkdir -p out
go() { local n=$1 w=$2; shift 2; mkdir -p out/$n; WAY=$w engine_args 64 trace $D/out/$n; env "$@" $R/light.sh timeout 300 ./engine --dry "${A[@]}" > out/$n.log 2>&1; echo "$n rc=$? | $(/usr/bin/grep -m1 '^REVIEW' out/$n.log) | $(/usr/bin/grep -m1 -E 'FATAL|^DRY PASS' out/$n.log | cut -c1-150)"; }
go attsmall attsmall X=1; go bundle bundle X=1
for k in wide joined same5 same8 attend small lat rest; do go off-$k bundle RV_OFF=$k; rm -rf out/off-$k; done
for k in "index k" "engram kv" "dense gate+up" "dense down" q_b "routed up" "values" out latents attend "query norm" "top 16" "site attn" "expert up"; do go "del-${k// /_}" bundle "RV_DEL=$k"; rm -rf "out/del-${k// /_}"; done
for k in "index k" "engram kv"; do go "flag-${k// /_}" bundle "RV_FLAG=$k"; rm -rf "out/flag-${k// /_}"; done; echo RUN-DONE
