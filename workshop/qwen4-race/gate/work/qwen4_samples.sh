#!/bin/bash
# qwen4_samples.sh [STATES_DIR] : take, seal and simulate the real Qwen4 samples (race copy only)
set -eo pipefail
G=/srv/dev/projects/qwen4-race/gate; D=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; P=$G/work/p.sh
H=/srv/dev/projects/qwen4-race/claude/work/meta/q4head.bin
[ -f $D/SHA256SUMS ] || { echo "no $D/SHA256SUMS yet"; exit 1; }
F=$(ls $D/*Q4_K_XL*.gguf | head -1)
cmp -n $(stat -c %s $H) $H "$F" || { echo "the file does not start with the header the draft spec was built from"; exit 1; }
cd $G/math_engine
$P python3 -B tools/sample_weights.py qwen4 --model qwen4_35b_a3b_udq4kxl --spec qwen4_35b_a3b_udq4kxl_replica --other-specs qwen4_35b_a3b_udq4kxl_tp3 --source "$F" --header $H --cache $G/work/cache ${1:+--states "$1"}
A=$($P python3 -B tools/seal_samples.py | awk '{print $NF}'); [ ${#A} = 64 ]
sed -i "s/^SAMPLES_LOCK_SHA256 = .*/SAMPLES_LOCK_SHA256 = '$A'/" engine/weight_sim.py
rc=0; $P ./iron-rule sim --model qwen4_35b_a3b_udq4kxl > $G/work/sim_qwen4_35b_a3b_udq4kxl.json || rc=$?; echo "sim exit $rc"
