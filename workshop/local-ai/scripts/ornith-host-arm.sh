#!/usr/bin/env bash
# Host-run harness for the Ornith llama.cpp arms: MI50 (ROCm0) + optionally RTX 3070 (Vulkan0)
# in one process. Keeps the shared preflights, DPM policy, R1/R2/R3 chat requests, clock trace,
# VRAM capture and JSON output. DRY_RUN=1 (default) prints the command and exits before any GPU/DPM touch.
# Usage: ornith-host-arm.sh <baseline|vulkan> <depth> [extra args...]
#   baseline: host b11857, -t 16 --n-cpu-moe 22, no -ot / no Vulkan
#   vulkan:   -dev ROCm0,Vulkan0 -ts 0.999,0.001 -ot 'blk\.[0-4]...=Vulkan0' BEFORE --n-cpu-moe 22
set -u
ARM=${1:?usage: ornith-host-arm.sh <baseline|vulkan> <depth> [extra]}
DEPTH=${2:?depth}
shift 2
EXTRA=("$@")

ROOT=$HOME/local-ai
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/mi50-sysfs.sh"
BIN=${BIN_DIR:-$HOME/src/llama-build/bin}
ROCM=${ROCM_LIB_DIR:-$HOME/rocm-7.2.1-v5/lib}
HOST_MODEL=$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf
PROMPT_FILE=${PROMPT_FILE:-$ROOT/results/prompts/depth-$DEPTH.txt}
TURNS_FILE=${TURNS_FILE:-$ROOT/results/prompts/turns.json}
GATE_REFS=${GATE_REFS:-0}
PORT=${PORT:-8102}
DRY_RUN=${DRY_RUN:-1}
DPM_POLICY=${DPM_POLICY:-auto}          # all arms share this; auto matches the measured 17.59 baseline
MIN_MEM_GIB=${MIN_MEM_GIB:-30}
NAME=ornith-host-$ARM-$DEPTH
WORK=$ROOT/run/$NAME
OUT=$ROOT/results/$NAME.json
LOG=$WORK/engine.log
mkdir -p "$WORK"

die() { echo "REFUSED: $*" >&2; exit 2; }
[[ -x $BIN/llama-server ]] || die "missing $BIN/llama-server"
[[ -f $HOST_MODEL ]] || die "model shard 1 missing"
[[ -f $PROMPT_FILE ]] || die "missing prompt $PROMPT_FILE"
systemctl is-active --quiet mi50-guard || die "mi50-guard not active"
[[ -e $ROOT/run/TRIPPED ]] && die "run/TRIPPED exists"
if [[ -e $ROOT/run/NO-GPU-STOP && $DRY_RUN != 1 ]]; then die "run/NO-GPU-STOP present; user stop in force"; fi
cap=$(cat "$MI50_CAP" 2>/dev/null || echo 0)
(( cap > 0 && cap <= 200000000 )) || die "power cap unreadable or > 200 W"
mem=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
(( mem >= MIN_MEM_GIB )) || die "MemAvailable ${mem} GiB < $MIN_MEM_GIB"
[[ $DPM_POLICY == auto || $DPM_POLICY == high ]] || die "DPM_POLICY must be auto or high"

COMMON=(-m "$HOST_MODEL" -ngl 99 -c $(( DEPTH + 8192 )) -fa on -ub 2048 -b 4096 --jinja -np 1 --reasoning off
        --host 127.0.0.1 --port "$PORT")
case "$ARM" in
  baseline|ref|mtp1|mtp2|t8|t10|t12|kvq8)
    ARGS=("${COMMON[@]}" -dev ROCm0 -ctk f16 -ctv f16 -t 16 --n-cpu-moe 22)
    case "$ARM" in
      mtp1) ARGS+=(--spec-type draft-mtp --spec-draft-n-max 1) ;;
      mtp2) ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2) ;;
      t8) ARGS+=(-t 8) ;; t10) ARGS+=(-t 10) ;; t12) ARGS+=(-t 12) ;;
      kvq8) ARGS+=(-ctk q8_0 -ctv q8_0) ;;
    esac
    ARGS+=("${EXTRA[@]}") ;;
  vulkan)   ARGS=("${COMMON[@]}" -dev ROCm0,Vulkan0 -ts 0.999,0.001
                  -ot 'blk\.[0-4]\.ffn_(gate|up|down)_exps\.weight=Vulkan0'
                  --n-cpu-moe 22 "${EXTRA[@]}") ;;
  *) die "unknown arm $ARM" ;;
esac
ENV=(LD_LIBRARY_PATH="$ROCM:$BIN" HSA_OVERRIDE_GFX_VERSION=9.0.6
     GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-0}")

if (( DRY_RUN )); then
  echo "DRY_RUN arm=$ARM depth=$DEPTH mem=${mem}GiB cap=$((cap/1000000))W dpm=$DPM_POLICY"
  echo "env: ${ENV[*]}"
  echo "argv: ${ARGS[*]}"
  echo "prompt: $PROMPT_FILE"
  exit 0
fi

export "${ENV[@]}"
dpm_before=$(cat "$MI50_DPM")
SRV_PID=
cleanup() { set +e
  [[ -n $SRV_PID ]] && kill "$SRV_PID" 2>/dev/null && wait "$SRV_PID" 2>/dev/null
  [[ -n ${TRACE_PID:-} ]] && kill "$TRACE_PID" 2>/dev/null
  if [[ $DPM_POLICY == high ]]; then echo "$dpm_before" | sudo -n tee "$MI50_DPM" >/dev/null 2>&1; fi
  echo "[host] stopped, DPM $(cat "$MI50_DPM")"; }
trap 'cleanup; exit 130' INT TERM
trap 'cleanup; exit 129' HUP
trap cleanup EXIT

if [[ $DPM_POLICY == high ]]; then echo high | sudo -n tee "$MI50_DPM" >/dev/null; fi
vram_before=$(cat "$MI50_VRAM_USED" 2>/dev/null || echo 0)
"$BIN/llama-server" "${ARGS[@]}" >"$LOG" 2>&1 & SRV_PID=$!
up=0
for i in $(seq 1 300); do
  if curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then up=$i; break; fi
  kill -0 "$SRV_PID" 2>/dev/null || { echo "[host] engine died"; tail -30 "$LOG"; exit 3; }
  sleep 1
done
(( up )) || { echo "[host] no health in 300 s"; tail -30 "$LOG"; exit 3; }
vram_after=$(cat "$MI50_VRAM_USED" 2>/dev/null || echo 0)
echo "[host] up after ${up}s pid=$SRV_PID vram=$((vram_after/1048576))MiB"
"$HERE/clock_trace.sh" "$WORK/clocks.csv" & TRACE_PID=$!
sleep 2
start=$(date +%s)

python3 - "$PORT" "$PROMPT_FILE" "$TURNS_FILE" "$OUT" "$ARM" "$DEPTH" "$DPM_POLICY" "$((vram_after/1048576))" "$WORK" "$GATE_REFS" <<'PY'
import json, sys, time, urllib.request, pathlib
port, pf, tf, out, arm = sys.argv[1:6]
depth, dpm = int(sys.argv[6]), sys.argv[7]
vram, work, gate_refs = int(sys.argv[8]), sys.argv[9], int(sys.argv[10])
prompt = open(pf).read()
turns = json.load(open(tf))
q2, q3 = turns["turns"][:2]
speed_max = int(__import__("os").environ.get("SPEED_MAX_TOKENS", "256"))
gate_max = int(turns.get("gate_max_tokens", 1024))
def call(msgs, tag, max_new=None, gate=False):
    body = {"messages": msgs, "max_tokens": max_new or speed_max, "temperature": 0, "top_k": 1, "seed": 42,
            "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=3600)); w = time.time()-t
    tm = r.get("timings", {})
    print(f"{tag} wall {w:.0f}s prompt_n {tm.get('prompt_n')} cache_n {tm.get('cache_n')} "
          f"prefill {tm.get('prompt_per_second'):.1f} t/s decode {tm.get('predicted_per_second'):.2f} t/s "
          f"predicted_n {tm.get('predicted_n')} completion {r['usage']['completion_tokens']} "
          f"drafts {tm.get('draft_n_accepted')}/{tm.get('draft_n')}")
    if gate:
        assert r["choices"][0]["finish_reason"] != "length", \
            f"truncated gate sample: finish_reason=length at max_tokens={max_new or speed_max}"
    return r
msgs1 = [{"role": "user", "content": prompt}]
r1 = call(msgs1, "R1")
msgs2 = msgs1 + [{"role": "assistant", "content": r1["choices"][0]["message"].get("content") or ""},
                 {"role": "user", "content": q2}]
r2 = call(msgs2, "R2")
msgs3 = msgs2 + [{"role": "assistant", "content": r2["choices"][0]["message"].get("content") or ""},
                 {"role": "user", "content": q3}]
r3 = call(msgs3, "R3")
for nm, r in (("R1", r1), ("R2", r2), ("R3", r3)):
    open(f"{work}/{nm}.txt", "w").write(r["choices"][0]["message"].get("content") or "")
finishes = []
if gate_refs:
    for i in range(1, 4):
        cp = pathlib.Path(pf).parent / f"correct-{i}.txt"
        txt = cp.read_text()
        r = call([{"role": "user", "content": txt}], f"c{i}", max_new=gate_max, gate=True)
        open(f"{work}/c{i}.txt", "w").write(r["choices"][0]["message"].get("content") or "")
        finishes.append({"name": f"c{i}", "finish": r["choices"][0]["finish_reason"]})
json.dump({"turns": finishes + [{"name": n, "finish": g["choices"][0]["finish_reason"]}
                                for n, g in (("R1", r1), ("R2", r2), ("R3", r3))]},
          open(f"{work}/turns.json", "w"), indent=1)
json.dump({"arm": arm, "depth": depth, "dpm": dpm, "prompt_file": pf,
           "vram_mib_after_load": vram, "R1": r1, "R2": r2, "R3": r3},
          open(out, "w"), indent=1)
print("json", out)
PY
rc=$?
kill "$TRACE_PID" 2>/dev/null
echo "[host] requests rc=$rc elapsed=$(( $(date +%s) - start ))s"
python3 "$HERE/clock_stats.py" "$WORK/clocks.csv"
exit "$rc"
