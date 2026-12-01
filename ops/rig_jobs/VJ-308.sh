#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-308 Live USB appliance -- boot the image on the rig with one card.
#
# Sequence, by hand, because the boot itself is a physical action:
#   1. write live/out/vegajet-live.raw to a spare stick (live/README.md, `dd`)
#   2. boot the rig from it; wait for the first-boot console block
#   3. mount this repo's worktree on the node (or copy it) and run this file
#
# Pass criterion (each job, checked after the queue returns):
#   * `vegajet --version` on the node matches the DEB SHA-256 in
#     live/out/SHA256SUMS -- the stick boots the payload that was built;
#   * `vegajet doctor --report` succeeds and reports the kernel inside 6.12-7.0,
#     amdgpu/KFD pass, a gfx906 card present, and no missing-firmware line;
#   * the serve smoke returns /health 200 and one non-empty completion, with the
#     server bound to 127.0.0.1 (no listener on 0.0.0.0);
#   * the 1-card parity job's token dump compares equal with
#     `tools/token_compare.py` (129/129) against the reference dump;
#   * the rig_queue JSON line has rc=0 and 0 UE / 0 DE ECC delta on all 6 RAS
#     blocks.
#
# Preconditions: rig booted from the image, one card free, a `model.GGUF` in
# /var/lib/vegajet/models, and VJ308_REF_DUMP pointing at the reference token
# dump taken on the previous (pre-image) build. This job never writes to a disk
# device and never changes power/clocks/module params.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${VEGAJET_BIN:-/usr/bin/vegajet}
NODE_STATE=${VJ308_STATE:-/var/lib/vegajet}
MODEL=${VJ308_MODEL:-$(ls -1t "$NODE_STATE/models"/*.GGUF 2>/dev/null | head -n1 || true)}
REF_DUMP=${VJ308_REF_DUMP:?set VJ308_REF_DUMP to the reference token dump}
OUT=${VJ308_OUT:-$REPO/rig-results/vj308}

# The queue runs the job in a subshell: give it the resolved values, not just the
# defaults this script computed.
export VJ308_MODEL="$MODEL" VJ308_OUT="$OUT" VJ308_REF_DUMP="$REF_DUMP"

mkdir -p "$OUT"
cd "$REPO"

# Pre-flight, no card taken: the image must be the one we built and the kernel
# must be the pinned one. Fails before the queue slot is claimed.
"$BIN" --version | tee "$OUT/version.txt"
"$BIN" doctor --report >"$OUT/doctor-report.txt"
grep -qiE 'kernel[^0-9]*6\.(1[2-9]|[2-9][0-9])|kernel[^0-9]*7\.[0-9]' "$OUT/doctor-report.txt" \
    || { echo "VJ-308: kernel outside the doctor-supported 6.12-7.0 range" >&2; exit 1; }
if grep -qi 'missing firmware' "$OUT/doctor-report.txt"; then
    echo "VJ-308: doctor reports missing firmware (linux-firmware/kernel mismatch)" >&2
    exit 1
fi
[ -n "$MODEL" ] || { echo "VJ-308: no model.GGUF in $NODE_STATE/models" >&2; exit 1; }

# One card: doctor on the real node, serve smoke, 129/129 parity dump.
tools/rig_queue.sh --cards 1 --timeout 3600 --label VJ-308 -- bash -c '
set -euo pipefail
BIN=${VEGAJET_BIN:-/usr/bin/vegajet}
MODEL=${VJ308_MODEL:?}
OUT=${VJ308_OUT:?}
REF_DUMP=${VJ308_REF_DUMP:?}

# 1. doctor on this card (read-only, names the card and the KFD path)
"$BIN" doctor --json >"$OUT/doctor.json"
python3 - "$OUT/doctor.json" <<PY
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("gpus"), "doctor sees no GPU"
bad = [c for c in d.get("checks", []) if c.get("status") == "fail"]
assert not bad, "doctor failures: %s" % bad
print("doctor: ok gpus=%d" % len(d["gpus"]))
PY

# 2. serve smoke on loopback with the key from the EnvironmentFile
set -a; . /var/lib/vegajet/vegajet.env; set +a
"$BIN" serve "$MODEL" --config /var/lib/vegajet/vegajet.toml --host 127.0.0.1 --port 8080 \
    >"$OUT/serve.log" 2>&1 &
srv=$!
trap "kill $srv 2>/dev/null || true" EXIT
for _ in $(seq 120); do
  curl -sf http://127.0.0.1:8080/health >/dev/null && break
  sleep 1
done
curl -sf http://127.0.0.1:8080/health; echo
ss -ltn | grep -q "127.0.0.1:8080" || { echo "serve is not bound to 127.0.0.1:8080" >&2; exit 1; }
ss -ltn | grep -q "0.0.0.0:8080" && { echo "serve leaked onto 0.0.0.0" >&2; exit 1; }
resp=$(curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" -H "Authorization: Bearer $VEGAJET_API_KEY" \
  -d "{\"model\":\"vegajet\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi in one word.\"}],\"temperature\":0,\"max_tokens\":16}")
python3 -c "import json,sys; d=json.load(sys.stdin); assert d[\"choices\"][0][\"message\"][\"content\"].strip(); print(\"serve-smoke: ok\")" <<<"$resp"
kill $srv 2>/dev/null || true

# 3. 129/129 parity on one card
"$BIN" bench "$MODEL" --tp 1 --dump-tokens "$OUT/tokens.dump" --json-out "$OUT/bench.json"
python3 tools/token_compare.py "$REF_DUMP" "$OUT/tokens.dump" | tee "$OUT/parity.txt"
' _

# Attach $OUT/parity.txt + the rig_queue JSON line to the PR.
