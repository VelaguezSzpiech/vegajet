#!/usr/bin/env bash
# Ornith-1.5-122B IQ3_XXS-B on one MI50 via llama.cpp (xxdoman/llama-mi50-rocm7.2:v5, b11857).
# The baseline that already measured 17.59 t/s at --n-cpu-moe 22, plus the three levers that
# are still open on the SAME binary: MTP (--spec-type draft-mtp, never passed before), thread
# count (16 was SMT over-subscription on a 12-core 1920X), and --moe-cache-mib vs a static split.
#
#   scripts/ornith-arm-llama.sh <arm> <depth_tokens> [extra server args...]
#
# R1 = long prompt, R2 = same prefix + new question, R3 = one more turn; 256 greedy tokens each.
# Reads decode t/s from the response's timings (predicted_per_second) for R2 - the number that counts.
set -euo pipefail

ARM=${1:?usage: ornith-arm-llama.sh <arm> <depth_tokens> [extra args]}
DEPTH=${2:?depth in tokens}
shift 2
EXTRA=("$@")

IMG=${IMG:-xxdoman/llama-mi50-rocm7.2:v5}
ENTRY=${ENTRY:-/app/llama-server}
BIN_DIR=${BIN_DIR:-}
MOUNT_ARGS=()
[[ -n $BIN_DIR ]] && MOUNT_ARGS=(-v "$BIN_DIR":/bin-llama:ro)
SELF=${OMP_SESSION_ID:-1eed0d}
MODEL=$AI_MODELS/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf
HOST_MODEL=$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf
WORK=$HOME/local-ai/run/ornith-llama-$ARM-$DEPTH
NAME=ornith-llama-$ARM-$DEPTH
PORT=${PORT:-8102}
CAP_W=200
MIN_MEM_GIB=${MIN_MEM_GIB:-30}
OUT=$HOME/local-ai/results/ornith-llama-$ARM-$DEPTH.json
PROMPT_DIR=$HOME/local-ai/results/prompts

die() { echo "REFUSED: $*" >&2; exit 2; }

# DRY_RUN must print and leave BEFORE preflight, DPM or docker (audit B1). Without this branch the
# script started an engine during a "dry" test.
if [[ ${DRY_RUN:-0} == 1 ]]; then
  echo "[plan] arm=$ARM depth=$DEPTH image=$IMG entry=$ENTRY bin_dir=${BIN_DIR:-none}"
  echo "[plan] flags: --n-cpu-moe ${NCMOE:-22} -t ${T:-12} -ctk ${KVT:-q8_0} -c $(( DEPTH + 8192 )) ${EXTRA[*]:-}"
  echo "[plan] request: 3 turns, 1024 max tokens, temperature 0, stream=true (TTFT + decode split)"
  [ -e "$HOME/local-ai/run/NO-GPU-STOP" ] && echo "[plan] NOTE: stop file present, a real run would be refused"
  exit 0
fi

# user stop (2026-11-09): refuse everything except a dry run while the marker exists
[[ -e $HOME/local-ai/run/NO-GPU-STOP ]] && [[ ${DRY_RUN:-0} != 1 ]] && { echo "REFUSED: run/NO-GPU-STOP present (user stop)" >&2; exit 2; }

[[ -f $HOST_MODEL ]] || die "model shard 1 missing: $HOST_MODEL"
[[ -f $PROMPT_DIR/depth-$DEPTH.txt ]] || die "prompt missing: $PROMPT_DIR/depth-$DEPTH.txt"
systemctl is-active --quiet mi50-guard || die "mi50-guard is not active"
[[ -e $HOME/local-ai/run/TRIPPED ]] && die "run/TRIPPED exists"
hb=$HOME/local-ai/run/heartbeat
age=$(( $(date +%s) - $(stat -c %Y "$hb") )); (( age < 120 )) || die "heartbeat ${age}s old"
cap=$(cat /sys/class/drm/card0/device/hwmon/hwmon7/power1_cap); cap_w=$(( cap / 1000000 ))
(( cap_w <= CAP_W )) || die "power1_cap ${cap_w} W > ${CAP_W} W"
mem_avail_gib=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
(( mem_avail_gib >= MIN_MEM_GIB )) || die "MemAvailable ${mem_avail_gib} GiB < ${MIN_MEM_GIB}"
lease=$HOME/local-ai/run/gpu-lease
if [[ -f $lease ]]; then owner=$(head -1 "$lease" | tr -d '[:space:]')
  [[ $owner == "$SELF" || $owner == "$NAME" ]] || die "GPU lease held by $owner"; fi

echo "[arm] $NAME depth=$DEPTH mem=${mem_avail_gib}GiB cap=${cap_w}W guard=active"
rm -rf "$WORK"; mkdir -p "$WORK"

dpm_before=$(cat /sys/class/drm/card0/device/power_dpm_force_performance_level 2>/dev/null || echo auto)
cleanup() { set +e
  sudo -n docker rm -f "$NAME" >/dev/null 2>&1
  [[ -n ${TRACE_PID:-} ]] && kill "$TRACE_PID" 2>/dev/null
  echo "$dpm_before" | sudo -n tee /sys/class/drm/card0/device/power_dpm_force_performance_level >/dev/null 2>&1
  echo "[arm] stopped, DPM restored"; }
trap cleanup EXIT INT TERM
echo high | sudo -n tee /sys/class/drm/card0/device/power_dpm_force_performance_level >/dev/null

sudo -n docker run -d --name "$NAME" \
  --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 \
  --network host --user 1000:1000 --group-add 992 --group-add 44 \
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
  -v $MNT/d/LocalAI/models:/models:ro \
  "${MOUNT_ARGS[@]}" \
  --entrypoint "$ENTRY" "$IMG" \
  -m "$MODEL" -ngl 99 -c $(( DEPTH + 8192 )) -fa on -ub 2048 -b 4096 --jinja -np 1 \
  -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port "$PORT" "${EXTRA[@]}" >/dev/null

for i in $(seq 1 240); do
  s=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  if [[ $s == 200 ]] && curl -s "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then echo "[arm] engine up after ${i}s"; break; fi
  sleep 1
  (( i == 240 )) && { echo "[arm] no health in 240s:"; sudo -n docker logs "$NAME" 2>&1 | tail -20; exit 3; }
done

"$HOME/local-ai/scripts/clock_trace.sh" "$WORK/clocks.csv" & TRACE_PID=$!

call() {
  python3 - "$PORT" "$1" <<'PY'
import json, sys, urllib.request
port, content = sys.argv[1], sys.argv[2]
body = {"prompt": content, "n_predict": 256, "temperature": 0, "cache_prompt": True,
        "stop": ["</s>"]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=3600))
t = r.get("timings", {})
sys.stderr.write("TIMINGS " + json.dumps({k: t.get(k) for k in
    ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second", "draft_n", "draft_n_accepted")}) + "\n")
print(r.get("content", ""))
PY
}

depth_text=$(cat "$PROMPT_DIR/depth-$DEPTH.txt")
q2="Having read all of the above, state the single most important invariant it describes, then list three concrete tests that would falsify it. Be specific."
q3="Now implement the smallest correct version of the first test you proposed, as code, and state exactly what output proves it passes."

p1=$depth_text
p2=$(printf '%s\n\n%s' "$depth_text" "$q2")
p3=$(printf '%s\n\n%s\n\n%s' "$depth_text" "$q2" "$q3")
r1=$(call "$p1" 2> "$WORK/t1.txt"); r2=$(call "$p2" 2> "$WORK/t2.txt"); r3=$(call "$p3" 2> "$WORK/t3.txt")
printf '%s' "$r1" > "$WORK/R1.txt"; printf '%s' "$r2" > "$WORK/R2.txt"; printf '%s' "$r3" > "$WORK/R3.txt"
sudo -n docker logs "$NAME" > "$WORK/engine.log" 2>&1 || true

python3 - "$OUT" "$ARM" "$DEPTH" "$WORK" "$cap_w" "$mem_avail_gib" <<'PY'
import json, pathlib, statistics, sys
out, arm, depth, work, cap, mem = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
def timings(p):
    t = pathlib.Path(work, p).read_text()
    return json.loads(t.split("TIMINGS ", 1)[1].strip()) if "TIMINGS " in t else {}
clocks = []
cp = pathlib.Path(work, "clocks.csv")
if cp.exists():
    for r in cp.read_text().splitlines()[1:]:
        f = r.split(",")
        if len(f) == 6 and f[1]:
            try: clocks.append({"busy": int(f[1]), "sclk": int(f[2] or 0), "mclk": int(f[3] or 0),
                                "junction": int(f[4] or 0), "power": int(f[5] or 0)})
            except ValueError: pass
med = lambda k: statistics.median([c[k] for c in clocks]) if clocks else None
res = {"arm": arm, "engine": "llama.cpp b11857 (xxdoman/llama-mi50-rocm7.2:v5)", "depth": depth,
       "R2_decode_tps": (timings("t2.txt").get("predicted_per_second")),
       "R1": timings("t1.txt"), "R2": timings("t2.txt"), "R3": timings("t3.txt"),
       "power_cap_w": cap, "mem_available_gib": mem,
       "clocks": {"samples": len(clocks), "sclk_med_mhz": med("sclk"), "mclk_med_mhz": med("mclk"),
                  "busy_med_pct": med("busy"), "junction_max_c": max([c["junction"] for c in clocks], default=None),
                  "power_med_w": med("power")}}
pathlib.Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("arm", "depth", "R2_decode_tps")}, indent=1))
PY
echo "[arm] R2 text head:"; head -c 400 "$WORK/R2.txt"; echo
