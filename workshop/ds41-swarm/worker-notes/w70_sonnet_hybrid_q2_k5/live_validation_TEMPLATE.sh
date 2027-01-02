#!/usr/bin/env bash
# NOT RUN by this task (offline-only brief).  Coordinator template for the live A/B once a 3-card lease is granted.
# Each arm: 40L, `vegajet bench`/serve --raw, same prompts.  Quality = tools/ds41_quality_eval.py (>= 95.0% gate).
set -euo pipefail
W=/srv/dev-bulk/vj-ds41-swarm/w70_sonnet_hybrid_q2_k5
BIN=/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet
PACK=$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d
arm() { # $1 = env file
  env -i HOME="$HOME" PATH="$PATH" bash -c ". $W/env/$1; exec gpuq run --cards 0,1,2 --wait 30 --max-sec 420 --purpose w70-$1 -- \
    $BIN bench $PACK --tp 3 --ctx 512 --hsaco-dir /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco --prompt {prompt}"; }
# python3 -I /srv/dev-bulk/vj-ds41-swarm/repo/tools/ds41_quality_eval.py --prompts all \
#   --baseline-cmd "<arm common.sh> ... {prompt}" --run-cmd "<arm A_k5.sh> ... {prompt}" --json-out $W/results/qeval_A_k5.json
# Order: common -> A_k5 -> B_k5_hcbf16 -> C_k5_q2a8_auto13.  Stop at the first arm below 95.0% or with a repetition FAIL.
echo "template only"
