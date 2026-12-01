#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-305 MonoMoE -- weight-major persistent megakernel A/B (GPU job spec, not CPU evidence).
#
# What is proven on CPU (this repo, tests/test_moe_persistent_plan.cpp): the host plan (union schedule,
# work list, LDS/bytes accounting) and the reference executor, bit-exact against the token-major CPU path.
# This file is the rig half: the persistent kernel must beat the current megakernel on decode tok/s at
# equal parity. It is GATED: the kernel (C305-2..C305-4) and the engine switch + descriptor upload
# (C305-5) do not exist yet, so without VJ305_PERSISTENT=1 the script prints SKIP and claims no card.
#
# Pass criterion (both jobs, 1 card, temperature 0, tg128 = --n-predict 128):
#   * parity: parity.code_vs_tier1.match == total (129/129), 0 UE / 0 DE in the queue JSON line;
#   * job A (current megakernel, VEGAJET_MEGA=1) vs job B (VEGAJET_MOE_PERSISTENT=1, VEGAJET_MEGA=0):
#     throughput.raw_m1_tok_s(B) >= 1.04 * raw_m1_tok_s(A) and the Hybrid tg128 pair >= 1.10 * (C305-6
#     merge bar). A slower persistent path is a documented negative result, not a silent default flip.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${VEGAJET_BIN:-$REPO/build/gpu-gfx906/vegajet}
OUT=${VJ305_OUT:-$REPO/rig-results/vj305}
MODEL=${VEGAJET_MODEL_PATH:-}

if [[ ${VJ305_PERSISTENT:-0} != 1 ]]; then
    echo "SKIP VJ-305: persistent MonoMoE kernel + engine switch not implemented (C305-2..C305-5);" \
         "the host plan and reference executor are CPU-proven (tests/test_moe_persistent_plan.cpp)"
    exit 0
fi
[[ -x $BIN ]] || { echo "VJ-305: no vegajet binary at $BIN" >&2; exit 1; }
[[ -n $MODEL ]] || { echo "VJ-305: set VEGAJET_MODEL_PATH" >&2; exit 1; }
mkdir -p "$OUT"
cd "$REPO"

# Job A: the current megakernel path (VEGAJET_MEGA=1) is the baseline, not the default engine path.
# Pass: the run completes, parity 129/129, and the JSON is written.
tools/rig_queue.sh --cards 0 --timeout 3600 --label VJ-305-a-mega -- \
    env VEGAJET_MEGA=1 VEGAJET_MOE_PERSISTENT=0 "$BIN" bench "$MODEL" --tp 1 --n-predict 128 \
    --json-out "$OUT/vj305-a-mega.json" | tee "$OUT/vj305-a-mega.txt"
grep -q "129/129" "$OUT/vj305-a-mega.txt" || { echo "VJ-305: job A parity failed" >&2; exit 1; }

# Job B: the persistent weight-major path. Same build, same model, only the switch differs.
# Pass: parity 129/129 and throughput.raw_m1_tok_s >= 1.04x job A; the Hybrid pair carries the 1.10x bar.
tools/rig_queue.sh --cards 0 --timeout 3600 --label VJ-305-b-persistent -- \
    env VEGAJET_MOE_PERSISTENT=1 VEGAJET_MEGA=0 "$BIN" bench "$MODEL" --tp 1 --n-predict 128 \
    --json-out "$OUT/vj305-b-persistent.json" | tee "$OUT/vj305-b-persistent.txt"
grep -q "129/129" "$OUT/vj305-b-persistent.txt" || { echo "VJ-305: job B parity failed" >&2; exit 1; }

python3 - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
a = json.loads((out / "vj305-a-mega.json").read_text())
b = json.loads((out / "vj305-b-persistent.json").read_text())
ta = a["throughput"]["raw_m1_tok_s"]
tb = b["throughput"]["raw_m1_tok_s"]
assert tb >= 1.04 * ta, "persistent raw tg128 below 1.04x megakernel: %.1f vs %.1f" % (tb, ta)
for name, run in (("mega", a), ("persistent", b)):
    p = run["parity"]["code_vs_tier1"]
    assert p["match"] == p["total"], "%s parity %s/%s" % (name, p["match"], p["total"])
print("VJ-305 A/B: raw tg128 mega=%.1f persistent=%.1f (%.3fx), parity equal" % (ta, tb, tb / ta))
PY
