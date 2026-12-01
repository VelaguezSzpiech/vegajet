#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-303 SlimSpec draft head -- CPU proof on the node, gated Ornith A/B on one card.
#
# What is proven where:
#   * CPU (this repo): the head is an IR graph that reproduces the reference math, a hand-set copy weight set
#     accepts > 0 drafts through `sched::Drafter`, and the reply is identical with the drafter on and off
#     (tests/test_slim_head.cpp, tests/test_slim_drafter.cpp, tests/test_draft_schedule.cpp,
#     tests/test_acceptmoe_budget.cpp). No GPU, no trained head.
#   * Job A (cards 0): the same four CPU checks on the node, so a toolchain/libc difference cannot hide a drift.
#   * Job B (cards 1, gated): the Ornith A/B through the real binary. It is queued ONLY with
#     VJ303_HOOK=1, after (a) a trained head sidecar exists (VJ303_HEAD) and (b) the draft hook that hands the
#     last accepted hidden states to `draft::SlimDrafter` is applied in models/ornith/ornith_gpu.cpp (frozen
#     oracle). Until then this script prints a SKIP line and claims no card.
#
# Pass criterion:
#   A: all four ctest targets pass (the drafter line must print "tokens identical" for slim, slim_dspark and
#      slim_dloop, and accepted > 0).
#   B (Ornith, temperature 0, 129 tokens): `content` identical with `--spec off` and
#      `--spec slimspec --spec-slimspec $VJ303_HEAD` (greedy text equality == token equality), and
#      decode_tok_per_s(slimspec) >= 0.99 * decode_tok_per_s(off) on the prose prompt; attach the JSON pair to
#      the PR. This is the C303-6 gate; it does not flip the default (`--spec` stays off).
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${VEGAJET_BIN:-$REPO/build/gpu-gfx906/vegajet}
OUT=${VJ303_OUT:-$REPO/rig-results/vj303}
MODEL=${VEGAJET_MODEL_PATH:-}
HEAD=${VJ303_HEAD:-}
PORT=${VJ303_PORT:-8097}

mkdir -p "$OUT"
cd "$REPO"
[[ -x $BIN ]] || { echo "VJ-303: no vegajet binary at $BIN" >&2; exit 1; }

# ---- Job A: the four CPU checks on the node (no card) -----------------------------------------------------
tools/rig_queue.sh --cards 0 --label VJ-303-cpu -- bash -c '
set -euo pipefail
REPO=$1; OUT=$2
ctest --test-dir "$REPO/build-lane" -R "^(test_slim_head|test_slim_drafter|test_draft_schedule|test_acceptmoe_budget)$" \
      --output-on-failure | tee "$OUT/job-a.txt"
grep -q "\[PASS\] test_slim_drafter" "$OUT/job-a.txt"
grep -q "tokens identical" "$OUT/job-a.txt"
echo "VJ-303 cpu: head, policy, budget and lossless seam PASS"
' _ "$REPO" "$OUT" | tee "$OUT/job-a.log"
grep -q "VJ-303 cpu: head, policy, budget and lossless seam PASS" "$OUT/job-a.log" \
    || { echo "VJ-303: job A failed, see $OUT" >&2; exit 1; }

# ---- Job B: Ornith A/B on one card (gated on a trained head + the frozen-file draft hook) ------------------
if [[ ${VJ303_HOOK:-0} != 1 ]]; then
    echo "SKIP VJ-303-ornith: needs a trained head (VJ303_HEAD) and the hidden-state draft hook in" \
         "models/ornith/ornith_gpu.cpp (frozen oracle); the seam is CPU-proven, see tests/test_slim_drafter.cpp"
    exit 0
fi
[[ -n $MODEL ]] || { echo "VJ-303: set VEGAJET_MODEL_PATH for the Ornith A/B" >&2; exit 1; }
[[ -r $HEAD ]] || { echo "VJ-303: set VJ303_HEAD to a trained SlimSpec sidecar" >&2; exit 1; }
PROMPT='Write one paragraph of plain prose about a river; no lists.'

tools/rig_queue.sh --cards 1 --timeout 1800 --label VJ-303-ornith -- bash -c '
set -euo pipefail
BIN=$1; MODEL=$2; HEAD=$3; OUT=$4; PORT=$5; PROMPT=$6

run() {  # $1 = off|slimspec, $2 = port
  local extra=()
  if [[ $1 == slimspec ]]; then extra=(--spec slimspec --spec-slimspec "$HEAD"); else extra=(--spec off); fi
  "$BIN" serve "$MODEL" --tp 1 --slots 2 "${extra[@]}" --port "$2" >"$OUT/ornith-serve-$1.log" 2>&1 &
  local srv=$!
  for _ in $(seq 600); do curl -sf "http://127.0.0.1:$2/health" >/dev/null && break; sleep 1; done
  curl -sf -X POST "http://127.0.0.1:$2/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":129,\"temperature\":0}" \
    >"$OUT/ornith-$1.json" || { kill $srv; return 1; }
  curl -sf "http://127.0.0.1:$2/metrics" >"$OUT/metrics-$1.txt" || { kill $srv; return 1; }
  kill $srv 2>/dev/null || true
  wait $srv 2>/dev/null || true
}

run off "$PORT"
run slimspec "$((PORT + 1))"

python3 - "$OUT" <<PY
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
a = json.loads((d / "ornith-off.json").read_text())
b = json.loads((d / "ornith-slimspec.json").read_text())
ca, cb = a["choices"][0]["message"]["content"], b["choices"][0]["message"]["content"]
assert ca == cb, "129-token text differs with --spec slimspec (not lossless)"
ta, tb = a["timings"]["decode_tok_per_s"], b["timings"]["decode_tok_per_s"]
assert tb >= 0.99 * ta, "slimspec tok/s below 0.99x off: %.1f vs %.1f" % (tb, ta)
met = (d / "metrics-slimspec.txt").read_text()
def val(name):
    for line in met.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    raise SystemExit("missing metric " + name)
drafted, accepted = val("vegajet_spec_drafted_tokens_total"), val("vegajet_spec_accepted_tokens_total")
assert drafted > 0 and accepted > 0, "no drafts were accepted with the trained head"
print("VJ-303 ornith A/B: identical 129-token text; tok/s off=%.1f slimspec=%.1f; drafted=%d accepted=%d"
      % (ta, tb, drafted, accepted))
PY
' _ "$BIN" "$MODEL" "$HEAD" "$OUT" "$PORT" "$PROMPT" | tee "$OUT/job-b.txt"
grep -q "VJ-303 ornith A/B:" "$OUT/job-b.txt" || { echo "VJ-303: job B failed, see $OUT" >&2; exit 1; }
