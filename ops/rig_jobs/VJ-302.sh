#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-302 SuffixDecoding -- serving speculation A/B (host seam, CPU + Ornith).
#
# What is proven where:
#   * CPU (this repo, tests/test_spec_suffix_wire.cpp): the suffix adapter on `sched::Drafter` is lossless on a
#     deterministic target, accepts drafts on repetitive text, and the governor gates random text. No GPU.
#   * Rig job A (cards 0): the same A/B through the real `vegajet serve --mock --slots 2` binary on the node:
#     identical replies with `--spec off` and `--spec suffix`, and `GET /metrics` shows drafts/accepted > 0 for
#     a prompt that repeats the mock's canned reply (so the suffix tree has a real continuation to propose).
#   * Rig job B (cards 1, gated): the Ornith A/B. It is queued ONLY with VJ302_ORNITH_HOOK=1, after the
#     draft/verify hook lands in models/ornith/ornith_gpu.cpp (frozen oracle; see docs/plan/TECH_PHASE_C.md
#     §1.8). Until then this script prints a SKIP line and claims no card.
#
# Pass criterion:
#   A: both replies have identical `content` and `usage.completion_tokens`; suffix run reports
#      vegajet_spec_drafted_tokens_total > 0 and vegajet_spec_accepted_tokens_total > 0.
#   B (Ornith, temperature 0, 129 tokens): `content` strings identical with --spec off and suffix (greedy text
#      equality == token equality), and `timings.decode_tok_per_s(suffix) >= 0.99 * decode_tok_per_s(off)` on
#      the prose prompt; the JSON pair is attached to the PR. This is the C302-6 gate; it does not flip the
#      default (`--spec` stays off).
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${VEGAJET_BIN:-$REPO/build/gpu-gfx906/vegajet}
OUT=${VJ302_OUT:-$REPO/rig-results/vj302}
MODEL=${VEGAJET_MODEL_PATH:-}
PORT=${VJ302_PORT:-8095}

mkdir -p "$OUT"
cd "$REPO"
[[ -x $BIN ]] || { echo "VJ-302: no vegajet binary at $BIN" >&2; exit 1; }

# A prompt that repeats the mock engine's canned reply, so the suffix tree has a continuation to draft.
PROMPT='Hello from VegaJet mock engine on CPU. Hello from VegaJet mock engine on CPU.'

# ---- Job A: host seam on the node CPU (no card) ----------------------------------------------------------
tools/rig_queue.sh --cards 0 --label VJ-302-mock -- bash -c '
set -euo pipefail
BIN=$1; OUT=$2; PORT=$3; PROMPT=$4

python3 - "$PROMPT" "$OUT/req.json" <<PY
import json, sys
json.dump({"model": "m", "messages": [{"role": "user", "content": sys.argv[1]}],
           "max_tokens": 16, "temperature": 0}, open(sys.argv[2], "w"))
PY

run() {  # $1 mode, $2 port
  "$BIN" serve --mock --slots 2 --spec "$1" --port "$2" >"$OUT/serve-$1.log" 2>&1 &
  local srv=$!
  for _ in $(seq 100); do curl -sf "http://127.0.0.1:$2/health" >/dev/null && break; sleep 0.1; done
  curl -sf -X POST "http://127.0.0.1:$2/v1/chat/completions" -H "Content-Type: application/json" \
       --data-binary @"$OUT/req.json" >"$OUT/out-$1.json" || { kill $srv; return 1; }
  curl -sf "http://127.0.0.1:$2/metrics" >"$OUT/metrics-$1.txt" || { kill $srv; return 1; }
  kill $srv 2>/dev/null || true
  wait $srv 2>/dev/null || true
}

run off "$PORT"
run suffix "$((PORT + 1))"

python3 - "$OUT" <<PY
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
a = json.loads((d / "out-off.json").read_text())
b = json.loads((d / "out-suffix.json").read_text())
ca, cb = a["choices"][0]["message"]["content"], b["choices"][0]["message"]["content"]
assert ca == cb, "mock reply changed with --spec suffix"
assert a["usage"]["completion_tokens"] == b["usage"]["completion_tokens"], "token count changed"
met = (d / "metrics-suffix.txt").read_text()
def val(name):
    for line in met.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[1])
    raise SystemExit("missing metric " + name)
drafted = val("vegajet_spec_drafted_tokens_total")
accepted = val("vegajet_spec_accepted_tokens_total")
assert drafted > 0 and accepted > 0, "no drafts were accepted on a repetitive prompt"
print("VJ-302 mock parity: ok drafted=%d accepted=%d tokens=%d" % (drafted, accepted, a["usage"]["completion_tokens"]))
PY
' _ "$BIN" "$OUT" "$PORT" "$PROMPT" | tee "$OUT/job-a.txt"
grep -q "VJ-302 mock parity: ok" "$OUT/job-a.txt" || { echo "VJ-302: job A failed, see $OUT" >&2; exit 1; }

# ---- Job B: Ornith A/B on one card (gated on the frozen-file draft/verify hook) ---------------------------
if [[ ${VJ302_ORNITH_HOOK:-0} != 1 ]]; then
    echo "SKIP VJ-302-ornith: draft/verify hook not applied in models/ornith/ornith_gpu.cpp (frozen oracle);" \
         "host seam is CPU-proven, see tests/test_spec_suffix_wire.cpp"
    exit 0
fi
[[ -n $MODEL ]] || { echo "VJ-302: set VEGAJET_MODEL_PATH for the Ornith A/B" >&2; exit 1; }
PROMPT='Write one paragraph of plain prose about a river; no lists.'

tools/rig_queue.sh --cards 1 --timeout 1800 --label VJ-302-ornith -- bash -c '
set -euo pipefail
BIN=$1; MODEL=$2; OUT=$3; PORT=$4; PROMPT=$5

run() {  # $1 mode, $2 port
  "$BIN" serve "$MODEL" --tp 1 --slots 2 --spec "$1" --port "$2" >"$OUT/ornith-serve-$1.log" 2>&1 &
  local srv=$!
  for _ in $(seq 600); do curl -sf "http://127.0.0.1:$2/health" >/dev/null && break; sleep 1; done
  curl -sf -X POST "http://127.0.0.1:$2/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"max_tokens\":129,\"temperature\":0}" \
    >"$OUT/ornith-$1.json" || { kill $srv; return 1; }
  kill $srv 2>/dev/null || true
  wait $srv 2>/dev/null || true
}

run off "$PORT"
run suffix "$((PORT + 1))"

python3 - "$OUT" <<PY
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
a = json.loads((d / "ornith-off.json").read_text())
b = json.loads((d / "ornith-suffix.json").read_text())
ca, cb = a["choices"][0]["message"]["content"], b["choices"][0]["message"]["content"]
assert ca == cb, "129-token text differs with --spec suffix (not lossless)"
ta, tb = a["timings"]["decode_tok_per_s"], b["timings"]["decode_tok_per_s"]
assert tb >= 0.99 * ta, "suffix tok/s below 0.99x off: %.1f vs %.1f" % (tb, ta)
print("VJ-302 ornith A/B: identical 129-token text; tok/s off=%.1f suffix=%.1f" % (ta, tb))
PY
' _ "$BIN" "$MODEL" "$OUT" "$PORT" "$PROMPT" | tee "$OUT/job-b.txt"
grep -q "VJ-302 ornith A/B:" "$OUT/job-b.txt" || { echo "VJ-302: job B failed, see $OUT" >&2; exit 1; }
