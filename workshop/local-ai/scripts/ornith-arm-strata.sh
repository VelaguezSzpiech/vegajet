#!/usr/bin/env bash
# ornith-arm-strata.sh — one measurement arm on the native q36 path (Strata 0.2.9 engine 0.1.55).
#
#   scripts/ornith-arm-strata.sh <arm> <depth_tokens> [extra engine args…]
#   STRATA_Q36_PACK=1 STRATA_Q36_PACK_FILE=/path/model.q36pack  # mmap pack independently of split
#   SPLIT=1 …        # split binary + the FULL split contract (pack, profile, RAM_GB, FRAC) — see below
#   SHIPPED=1 …      # the IMAGE's engine (negative control; expected: load refusal)
#   STRATA_SOURCE=/path/to/strata TOKENIZER_DIR=/path/to/export/tokenizer  # explicit Python wrapper
#   CONFIG_FILE=profile.json  # model_host, threads, max_context, mtp, expert_slots, image, engine_bin
#   CONFIG_ONLY=1 …   # write effective config only; pass it to bench_record --config
#   DRY_RUN=1 …      # print the plan and exit 0 — no DPM write, no docker, no state file
#   STRATA_Q36_MOE_OUT_4K=1  # opt-in existing 3072-wide fused output/quantization path
#   STRATA_Q36_GQA_ATTN=1    # opt-in grouped-KV attention candidate; device parity still required
#   STRATA_Q36_VERIFY=1      # existing decode checks: pass --no-graph; not a GQA parity oracle
#   STRATA_Q36_LOOKUP=1      # edit-style prompt lookup; can regress novel-code generation
# These are presence switches: unset disables; even "0" enables. Defaults stay unchanged.
#
# Timing: every turn is requested with stream=true so the trace separates **time to first token** from
# **decode**. Stream estimate `decode_tps` = (completion_tokens-1)/decode_s, with `effective_tps` =
# completion_tokens/wall kept alongside and labelled — the two answer different questions and the audit
# asked for both, not one relabelled.
#
# Split contract (audit MAJOR 3/4): STRATA_Q36_SPLIT=1 alone is a silent no-op because g_pinned is only
# filled on the from_pack + profile + RAM_GB path (q36_engine.cu:3669). A split run therefore REQUIRES
# STRATA_Q36_PACK=1, PACK_FILE on a writable volume mounted rw, STRATA_Q36_RAM_GB, a profile file, and a
# fixed STRATA_Q36_SPLIT_FRAC — and its acceptance test is the engine's own
# "split: N RAM-tier experts pinned" log line. Without that line the row is a base-engine row.
set -uo pipefail
ROOT=${ROOT:-$HOME/local-ai}
# shellcheck source=gpu-common.sh
source "$ROOT/scripts/gpu-common.sh"
MIN_MEM_GIB=${MIN_MEM_GIB:-44}

ARM=${1:?usage: ornith-arm-strata.sh <arm> <depth> [extra engine args]}
DEPTH=${2:?depth in tokens}
shift 2
EXTRA=("$@")
# CONFIG_FILE is an optional JSON launch profile (keys below). Environment values win.
if [[ -n ${CONFIG_FILE:-} ]]; then
  mapfile -t profile < <(python3 - "$CONFIG_FILE" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
for k in ("model_host", "threads", "max_context", "mtp", "expert_slots", "image", "engine_bin"):
    v = str(c.get(k, ""))
    if "\n" in v: raise ValueError("profile values must be single line")
    print(v)
PY
  )
  [[ ${#profile[@]} == 7 ]] || { echo "REFUSED: invalid CONFIG_FILE" >&2; exit 2; }
fi
DEFAULT_IMAGE=xxdoman/strata-mi50:latest
[[ -z ${STRATA_SOURCE:-} ]] || DEFAULT_IMAGE=xxdoman/llama-mi50-rocm7.2:v5
IMG=${STRATA_IMAGE:-${profile[5]:-$DEFAULT_IMAGE}}
MODEL_HOST=${MODEL_HOST:-${profile[0]:-$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf}}
MODEL=/selected-model/$(basename "$MODEL_HOST")
T=${T:-${profile[1]:-12}}
CTX=${CTX:-${profile[2]:-$(( DEPTH + 4096 ))}}
MTP=${MTP:-${profile[3]:-0}}
SLOTS=${SLOTS:-${profile[4]:-0}}
PORT=${PORT:-8101}
NAME=ornith-arm-strata-$ARM-$DEPTH
WORK=$ROOT/run/$NAME
OUT=$ROOT/results/ornith-strata-$ARM-$DEPTH.json
PROMPTS=${PROMPTS:-$ROOT/results/prompts}
MAXTOK=${MAXTOK:-1024}
BIN=${STRATA_ENGINE_BIN:-${profile[6]:-$HOME/src/strata-ornith-9986/build-gfx906/strata}}
[[ ${SPLIT:-0} == 1 ]] && BIN=${STRATA_ENGINE_BIN_SPLIT:-$HOME/src/strata-ornith-split-git/build-gfx906/strata}

# split contract inputs
PACK_FILE=${STRATA_Q36_PACK_FILE:-$HOME/LocalAI-models/ornith-q36pack/ornith-iq3xxs-b.q36pack}
PACK_DIR=$(dirname "$PACK_FILE")
RAM_GB=${STRATA_Q36_RAM_GB:-}
MEMORY_LIMIT=${MEMORY_LIMIT:-44g}
SPLIT_CACHE_MB=${SPLIT_CACHE_MB:-512}
PROFILE=${STRATA_Q36_PROFILE:-$HOME/LocalAI-models/ornith-q36pack/ornith-profile.bin}
SPLIT_FRAC=${STRATA_Q36_SPLIT_FRAC:-0.5}

die () { echo "REFUSED: $*" >&2; exit 2; }
[[ ! -v STRATA_Q36_PACK || $STRATA_Q36_PACK == 0 || $STRATA_Q36_PACK == 1 ]] || die "STRATA_Q36_PACK must be 0 or 1 (or unset for engine auto)"
[[ ${SPLIT:-0} != 1 || ${STRATA_Q36_PACK:-1} == 1 ]] || die "SPLIT=1 requires PACK=1"
[[ ${SPLIT:-0} != 1 || -n $RAM_GB ]] || die "split requires explicit STRATA_Q36_RAM_GB sized below MEMORY_LIMIT=$MEMORY_LIMIT with engine/host headroom"
[[ $MEMORY_LIMIT =~ ^[1-9][0-9]*[mgMG]$ ]] || die "MEMORY_LIMIT must be a positive integer with m/g suffix"
[[ $SPLIT_CACHE_MB =~ ^[1-9][0-9]*$ ]] || die "SPLIT_CACHE_MB must be a positive integer"
if [[ -n $RAM_GB ]]; then
  python3 - "$RAM_GB" "$MEMORY_LIMIT" <<'PY' || die "RAM tier must be positive and below the container memory limit; leave engine headroom"
import sys
r = float(sys.argv[1]); v = sys.argv[2].lower(); limit = int(v[:-1]) / (1024 if v[-1] == 'm' else 1)
assert 0 < r < limit
PY
fi
if [[ -n ${STRATA_SOURCE:-} ]]; then
  [[ -f $STRATA_SOURCE/serve/server.py ]] || die "STRATA_SOURCE must contain serve/server.py"
  [[ -n ${TOKENIZER_DIR:-} && -f $TOKENIZER_DIR/vocab.json && -f $TOKENIZER_DIR/tokenizer.json ]] || die "source wrapper mode requires exported TOKENIZER_DIR"
  [[ ${SHIPPED:-0} != 1 ]] || die "SHIPPED control requires the legacy image wrapper"
fi
[[ $ARM =~ ^[a-zA-Z0-9_-]+$ ]] || die "unsafe arm name"
for v in "$DEPTH" "$T" "$CTX" "$MTP" "$SLOTS" "$MAXTOK" "$PORT"; do
  [[ $v =~ ^[0-9]+$ ]] || die "depth, threads, context, MTP, slots, tokens and port must be integers"
done
(( T > 0 && CTX >= 256 && MTP <= 7 && MAXTOK > 0 && PORT > 0 && PORT < 65536 )) || die "invalid launch settings"
for v in "${EXTRA[@]}"; do
  case "$v" in --model|--model=*|--cpu-threads|--cpu-threads=*|--max-context|--max-context=*|--ctx|--ctx=*|--mtp|--mtp=*|--expert-slots|--expert-slots=*) die "set controlled option $v through profile/environment";; esac
done

slots_for () {
  python3 - "$1" "${SPLIT:-0}" <<'PY'
import sys
ctx, split = int(sys.argv[1]), sys.argv[2] == "1"
gb = 1 << 30
free = 32 - 6.4 - ctx*53248/1e9 - 1.1 - 0.6 - 0.3   # fp32 KV: 53 248 B/pos
print(0 if split else max(0, min(256, int(free*gb/(49*3612672)))))
PY
}

plan () {
  echo "[plan] arm=$ARM depth=$DEPTH engine=${SHIPPED:-0}:$BIN split=${SPLIT:-0}"
  echo "[plan] args: --model $MODEL --expert-slots ${SLOTS:-0} --cpu-threads ${T:-12} --mtp ${MTP} --max-context ${CTX} ${EXTRA[*]:-}"
  [[ ${SPLIT:-0} == 1 ]] && echo "[plan] split env: PACK=1 PACK_FILE=$PACK_FILE RAM_GB=$RAM_GB PROFILE=$PROFILE FRAC=$SPLIT_FRAC CACHE_MB=$SPLIT_CACHE_MB"
  echo "[plan] memory_limit=$MEMORY_LIMIT; instrumentation DTIME=${STRATA_Q36_DTIME-unset} PROFILE_OUT=${STRATA_Q36_PROFILE_OUT-unset} DECODE_ONLY=${STRATA_Q36_PROFILE_DECODE_ONLY-unset} PACK_STREAM=${STRATA_Q36_PACK_STREAM-unset} BORROW_STAGING=${STRATA_Q36_BORROW_STAGING-unset}"
  echo "[plan] optional kernels: GQA_ATTN=${STRATA_Q36_GQA_ATTN-unset} MOE_OUT_4K=${STRATA_Q36_MOE_OUT_4K-unset} LOOKUP=${STRATA_Q36_LOOKUP-unset} VERIFY=${STRATA_Q36_VERIFY-unset} (VERIFY requires --no-graph)"
  echo "[plan] request: turns.json q2/q3, max_tokens $MAXTOK, temperature 0, top_k 1, seed 42, stream=true (TTFT + decode split)"
  echo "[plan] acceptance for a split row: engine log line 'split: N RAM-tier experts pinned'"
}

if [[ ${DRY_RUN:-0} == 1 ]]; then plan; exit 0; fi

[[ -f $MODEL_HOST ]] || die "model missing: $MODEL_HOST"
# Verify every shard selected by the standard GGUF shard name.
MODEL_FILES=("$MODEL_HOST")
if [[ $MODEL_HOST =~ -[0-9]{5}-of-([0-9]{5})\.gguf$ ]]; then
  count=$((10#${BASH_REMATCH[1]})); prefix=${MODEL_HOST%-?????-of-?????.gguf}
  MODEL_FILES=()
  for (( j=1; j<=count; j++ )); do
    printf -v shard '%s-%05d-of-%05d.gguf' "$prefix" "$j" "$count"
    MODEL_FILES+=("$shard")
  done
fi
for shard in "${MODEL_FILES[@]}"; do [[ -f $shard && -f $shard.ok ]] || die "unverified model shard: $shard"; done
[[ -f $PROMPTS/depth-$DEPTH.txt ]] || die "prompt missing: $PROMPTS/depth-$DEPTH.txt"
[[ -f $PROMPTS/turns.json ]] || die "missing $PROMPTS/turns.json"
[[ ${SHIPPED:-0} == 1 || -x $BIN ]] || die "engine not built: $BIN"
if [[ ${SPLIT:-0} == 1 ]]; then
  [[ -f $PROFILE ]] || die "split needs a profile ($PROFILE); run a STRATA_Q36_PROFILE_OUT pass first"
fi
if [[ ${SPLIT:-0} == 1 || ${STRATA_Q36_PACK:-} == 1 ]]; then
  mkdir -p "$PACK_DIR" || die "cannot create $PACK_DIR"
  [[ -w $PACK_DIR ]] || die "pack directory is not writable: $PACK_DIR"
fi
if [[ ${CONFIG_ONLY:-0} != 1 ]]; then
  for artifact in strata.log engine.log container.log wrapper.log turns.json R1.txt clocks.csv gpu-metrics.jsonl gpu-metrics-error.log; do
    [[ ! -e $WORK/$artifact ]] || die "existing run artifact $WORK/$artifact; use a fresh arm name"
  done
  if [[ -f $WORK/wrapper.pid ]]; then
    read -r previous_pid < "$WORK/wrapper.pid"
    [[ ! $previous_pid =~ ^[0-9]+$ ]] || ! kill -0 "$previous_pid" 2>/dev/null || die "previous wrapper PID $previous_pid is still live"
  fi
  python3 - "$PORT" <<'PYPORT' || die "port $PORT already in use; refusing to contact another server"
import socket, sys
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", int(sys.argv[1])))
PYPORT
  gpu_preflight || exit 2
fi

mkdir -p "$WORK"
SLOTS=${SLOTS:-0}   # engine auto unless asked
python3 - "$WORK/strata-config.json" "$MODEL" "$PORT" "$DEPTH" "$SLOTS" "$MTP" "$T" "$CTX" "${EXTRA[@]:-}" <<'PY' || die "cannot write effective config"
import json, sys
out, model, port, depth, slots, mtp = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
threads, ctx = map(int, sys.argv[7:9])
extra = [a for a in sys.argv[9:] if a]
args = ["--model", model, "--expert-slots", str(slots), "--cpu-threads", str(threads),
        "--max-context", str(ctx), "--mtp", str(mtp)] + extra
json.dump({"exe": "/opt/strata/engine/strata", "args": args, "cwd": "/opt/strata",
           "host": "127.0.0.1", "port": port, "api_key": "0", "log": "/work/strata.log"},
          open(out, "w"), indent=1)
print("[plan] engine args:", " ".join(args))
PY

wrapper_args=(); wrapper_cmd=()
WRAPPER_PID=
TRACE=
METRICS=
mounts=(); engine_desc="shipped 0.1.55"
if [[ -n ${STRATA_SOURCE:-} ]]; then
  STRATA_PYTHON=${STRATA_PYTHON:-$HOME/src/strata-0.2.12/.venv/bin/python}
  [[ -x $STRATA_PYTHON ]] || die "host wrapper Python missing: $STRATA_PYTHON"
  python3 - "$WORK/strata-config.json" "$WORK/engine-launch.sh" "$TOKENIZER_DIR" "$STRATA_SOURCE" "$WORK/strata.log" <<'PYCONFIG' || die "cannot configure host wrapper"
import json, sys
p, launcher, tokenizer, source, log = sys.argv[1:]; c = json.load(open(p))
c.update(exe=launcher, tokenizer=tokenizer, cwd=source, log=log, arch="qwen35moe", model_name="ornith")
json.dump(c, open(p, "w"), indent=1)
PYCONFIG
fi
if [[ ${SHIPPED:-0} != 1 ]]; then mounts+=(-v "$BIN":/opt/strata/engine/strata:ro); engine_desc=$BIN; fi
envs=(-e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e ENGINE_PORT="$PORT")
if [[ ${SPLIT:-0} == 1 || ${STRATA_Q36_PACK:-} == 1 ]]; then
  mounts+=(-v "$PACK_DIR":/pack:rw)
  envs+=(-e STRATA_Q36_PACK=1 -e STRATA_Q36_PACK_FILE="/pack/$(basename "$PACK_FILE")")
elif [[ -v STRATA_Q36_PACK ]]; then
  envs+=(-e STRATA_Q36_PACK="$STRATA_Q36_PACK")
fi
if [[ ${SPLIT:-0} == 1 ]]; then
  mounts+=(-v "$(dirname "$PROFILE")":/split-profile:ro)
  envs+=(-e STRATA_Q36_SPLIT=1 -e STRATA_Q36_SPLIT_CACHE_MB="$SPLIT_CACHE_MB"
         -e STRATA_Q36_SPLIT_FRAC="$SPLIT_FRAC"
         -e STRATA_Q36_RAM_GB="$RAM_GB"
         -e STRATA_Q36_PROFILE="/split-profile/$(basename "$PROFILE")")
fi

# Presence enables these switches in this engine, even when the supplied string is "0".
for var in STRATA_Q36_DTIME STRATA_Q36_PROFILE_DECODE_ONLY STRATA_Q36_PACK_STREAM STRATA_Q36_BORROW_STAGING STRATA_Q36_NO_MTP_LOAD STRATA_Q36_EMBD_HOST STRATA_Q36_MOE_OUT_4K STRATA_Q36_GQA_ATTN STRATA_Q36_VERIFY STRATA_Q36_LOOKUP; do
  if [[ -v $var ]]; then envs+=(-e "$var=${!var}"); fi
done
# Numeric CPU controls are forwarded verbatim; unlike the switches above, their values matter.
for var in STRATA_Q36_DTIME_EVERY STRATA_Q36_GATHER_THREADS STRATA_CPU_IQ_ALL_EXACT1 STRATA_IQ_MT_MIN; do
  if [[ -v $var ]]; then envs+=(-e "$var=${!var}"); fi
done
if [[ -n ${STRATA_Q36_PROFILE_OUT:-} ]]; then
  [[ -d $(dirname "$STRATA_Q36_PROFILE_OUT") ]] || die "PROFILE_OUT parent directory must exist"
  mounts+=(-v "$(dirname "$STRATA_Q36_PROFILE_OUT")":/profile-out:rw)
  envs+=(-e "STRATA_Q36_PROFILE_OUT=/profile-out/$(basename "$STRATA_Q36_PROFILE_OUT")")
fi
python3 - "$WORK" "$MEMORY_LIMIT" "$IMG" "$BIN" "$MODEL_HOST" "${envs[@]}" -- "${mounts[@]}" <<'PY' || die "cannot record launch settings"
import json, pathlib, sys
work, memory, image, binary, model = sys.argv[1:6]
rest = sys.argv[6:]; sep = rest.index("--")
env_args, mounts = rest[:sep], rest[sep+1:]
env = dict(x.split("=", 1) for x in env_args[1::2])
settings = {"memory_limit": memory, "requested_image": image, "engine_bin": binary,
            "model_host": model, "dpm_policy": __import__("os").environ.get("DPM_POLICY", "auto"), "container_env": env, "extra_mounts": mounts,
            "instrumentation": any(k in env for k in ("STRATA_Q36_DTIME", "STRATA_Q36_PROFILE_OUT", "STRATA_Q36_VERIFY")),
            "request_template": {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}},
            "wrapper_mode": "host" if __import__("os").environ.get("STRATA_SOURCE") else "image",
            "wrapper_source": __import__("os").environ.get("STRATA_SOURCE"),
            "engine_config": json.loads((pathlib.Path(work) / "strata-config.json").read_text())}
(pathlib.Path(work) / "launch-settings.json").write_text(json.dumps(settings, indent=1))
PY
# Both config files are inputs for bench_record --config; preparation never runs kernels.
if [[ ${CONFIG_ONLY:-0} == 1 ]]; then exit 0; fi
[[ -z ${CONFIG_FILE:-} ]] || cp "$CONFIG_FILE" "$WORK/launch-profile.json"

# Resolve the local image to immutable content; never pull a mutable tag during a run.
IMAGE_ID=$(sudo -n docker image inspect --format '{{.Id}}' "$IMG") || die "image not present: $IMG"
[[ $IMAGE_ID == sha256:* ]] || die "cannot pin image identity"
sudo -n docker image inspect "$IMAGE_ID" > "$WORK/image-inspect.json" || die "image inspect failed"
sha256sum "${MODEL_FILES[@]}" > "$WORK/model-sha256.txt" || die "model hashing failed"
if [[ ${SHIPPED:-0} != 1 ]]; then sha256sum "$BIN" > "$WORK/engine-sha.txt" || die "binary hashing failed"; fi
if [[ -n ${STRATA_SOURCE:-} ]]; then
  python3 - "$WORK/engine-launch.sh" "$NAME" "$MEMORY_LIMIT" "$MODEL_HOST" "$WORK" "$IMAGE_ID" "${envs[@]}" -- "${mounts[@]}" <<'PYLAUNCH' || die "cannot write engine shim"
import pathlib, shlex, sys
out, name, memory, model, work, image = sys.argv[1:7]; rest = sys.argv[7:]; sep = rest.index("--")
cmd = ["sudo", "-n", "docker", "run", "-i", "--rm", "--name", name, "--memory", memory,
       "--device=/dev/kfd", "--device=/dev/dri", "--ipc=host", "--ulimit", "memlock=-1",
       "--user", "1000:1000", "--group-add", "992", "--group-add", "44"] + rest[:sep] + rest[sep+1:]
cmd += ["-v", str(pathlib.Path(model).parent) + ":/selected-model:ro", "-v", work + ":/work",
        "--entrypoint", "/opt/strata/engine/strata", image]
p = pathlib.Path(out); p.write_text("#!/usr/bin/env bash\nexec " + shlex.join(cmd) + ' "$@"\n'); p.chmod(0o755)
PYLAUNCH
fi
dpm_apply_policy || { dpm_restore; die "DPM policy application failed"; }
if [[ $DPM_POLICY != auto && $(gpu_dpm_get) != "$DPM_POLICY" ]]; then
  dpm_restore
  die "DPM $DPM_POLICY readback failed; previous DPM state restored"
fi
sudo -n docker rm -f "$NAME" >/dev/null 2>&1
if [[ -n ${STRATA_SOURCE:-} ]]; then
  setsid "$STRATA_PYTHON" "$STRATA_SOURCE/serve/server.py" --engine strata --config "$WORK/strata-config.json" \
    --host 127.0.0.1 --port "$PORT" > "$WORK/wrapper.log" 2>&1 &
  WRAPPER_PID=$!
  echo "$WRAPPER_PID" > "$WORK/wrapper.pid"
else
sudo -n docker run -d --name "$NAME" --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 \
  --memory "$MEMORY_LIMIT" --network host --user 1000:1000 --group-add 992 --group-add 44 "${envs[@]}" "${mounts[@]}" "${wrapper_args[@]}" \
  -v "$(dirname "$MODEL_HOST")":/selected-model:ro -v "$WORK":/work "$IMAGE_ID" "${wrapper_cmd[@]}" >/dev/null \
  || { dpm_restore; die "docker run failed"; }
fi

capture_logs () {
  sudo -n docker logs "$NAME" > "$WORK/container.log" 2>&1
  # serve.server opens config["log"] and redirects native stderr there (server.py:1046/1078).
  # docker logs contains wrapper stdout, so it cannot establish native context or split state.
  [[ ! -f $WORK/strata.log ]] || cp "$WORK/strata.log" "$WORK/engine.log"
}
cleanup () { set +e; if [[ -n $TRACE ]]; then kill "$TRACE" 2>/dev/null; TRACE=; fi; if [[ -n $METRICS ]]; then kill "$METRICS" 2>/dev/null; METRICS=; fi; [[ -z $WRAPPER_PID ]] || kill -- -"$WRAPPER_PID" 2>/dev/null; capture_logs; sudo -n docker rm -f "$NAME" >/dev/null 2>&1; dpm_restore; }
trap 'cleanup; exit 130' INT TERM HUP
# Preserve the versioned throttle/VRM payload, not just clock averages, across a guard kill.
python3 "$ROOT/scripts/ornith_clock_capture.py" --pci "$(basename "$MI50_PCI")" --samples 12000 --interval 2 > "$WORK/gpu-metrics.jsonl" 2> "$WORK/gpu-metrics-error.log" & METRICS=$!

for i in $(seq 1 300); do
  kill -0 "$METRICS" 2>/dev/null || { cleanup; die "clock metrics sampler exited; see $WORK/gpu-metrics-error.log"; }
  curl -sf -H "Authorization: Bearer 0" "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { echo "[up] after ${i}s"; break; }
  if [[ -n $WRAPPER_PID ]] && ! kill -0 "$WRAPPER_PID" 2>/dev/null; then
    echo "[fail] host wrapper exited; see $WORK/wrapper.log"; cleanup; exit 3
  fi
  sleep 1
  if (( i == 300 )); then echo "[fail] no answer in 300s:"; sudo -n docker logs "$NAME" 2>&1 | tail -25; cleanup; exit 3; fi
done
capture_logs
LOADED_CTX=$(sed -nE 's/.*strata-q36: context ([0-9]+) cells.*/\1/p' "$WORK/engine.log" | tail -1)
[[ $LOADED_CTX == "$CTX" ]] || { cleanup; die "loaded context ${LOADED_CTX:-unknown} differs from requested $CTX"; }

# split acceptance: the pinned-tier line must exist, or the row is not a split row
if [[ ${SPLIT:-0} == 1 ]]; then
  if grep -q 'RAM-tier experts pinned' "$WORK/engine.log"; then
    echo "[split] pinned-tier line present"
  else
    echo "[split] FAIL: no 'split: N RAM-tier experts pinned' line — the split did not engage"; cleanup; exit 4
  fi
fi

"$ROOT/scripts/clock_trace.sh" "$WORK/clocks.csv" & TRACE=$!

python3 - "$PORT" "$PROMPTS" "$DEPTH" "$WORK" "$MAXTOK" <<'PY'
import json, sys, time, urllib.request, pathlib
port, prompts, depth, work, maxtok = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3]), pathlib.Path(sys.argv[4]), int(sys.argv[5])
turns = json.loads((prompts / "turns.json").read_text())["turns"]
depth_text = (prompts / f"depth-{depth}.txt").read_text()
url = f"http://127.0.0.1:{port}/v1/chat/completions"

def call(messages):
    body = {"model": "ornith", "messages": messages, "max_tokens": maxtok, "temperature": 0,
            "top_k": 1, "seed": 42, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer 0"})
    t0 = time.perf_counter(); ttft = None; parts = []; finish = None; usage = {}; server_timings = {}; response_error = None
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"): continue
                data = line[5:].strip()
                if data == "[DONE]": break
                try: ev = json.loads(data)
                except Exception as exc:
                    response_error = {"type": type(exc).__name__, "message": str(exc)}
                    break
                if ev.get("error"):
                    response_error = ev["error"]
                    break
                if ev.get("usage"): usage = ev["usage"]
                if ev.get("timings"): server_timings = ev["timings"]
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {}).get("content") or ""
                    if d and ttft is None: ttft = time.perf_counter() - t0
                    if d: parts.append(d)
                    if ch.get("finish_reason"): finish = ch["finish_reason"]
    except Exception as exc:
        response_error = {"type": type(exc).__name__, "message": str(exc)}
    wall = time.perf_counter() - t0
    text = "".join(parts)
    n = usage.get("completion_tokens")
    if type(n) is not int or n < 0: n = None
    decode_s = (wall - ttft) if ttft is not None else None
    fatal_response = response_error is not None or finish not in ("stop", "length", "tool_calls") or not text.strip()
    return {"text": text, "finish": finish, "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": n, "wall_s": round(wall, 2),
            "ttft_s": round(ttft, 3) if ttft else None, "decode_s": round(decode_s, 2) if decode_s else None,
            "decode_tps": round((n - 1) / decode_s, 2) if decode_s and n and (n - 1) > 0 else None,
            "effective_tps": round(n / wall, 2) if wall and n is not None else None,
            "server_usage": usage, "server_timings": server_timings,
            "decode_timing_source": "stream_content_estimate",
            "token_count_source": "server_usage" if n is not None else None,
            "response_error": response_error, "fatal_response": fatal_response,
            "quality_note": "output limit reached; diagnostic continuation only" if finish == "length" else None,
            "measurement_status": "UNGATED" if fatal_response or finish == "length" or n is None or usage.get("prompt_tokens") is None else "COUNTS_PRESENT"}

msgs = [{"role": "user", "content": depth_text}]
out = []
for i, q in enumerate([None] + turns[:2]):
    if q is not None: msgs.append({"role": "user", "content": q})
    res = call(msgs)
    if i == 0 and res["prompt_tokens"] != depth:
        res["measurement_status"] = "UNGATED"
        res["depth_mismatch"] = {"expected": depth, "observed": res["prompt_tokens"]}
    msgs.append({"role": "assistant", "content": res["text"]})
    out.append(res)
    (work / f"R{i+1}.txt").write_text(res["text"])
    (work / "turns.json").write_text(json.dumps(out, indent=1))
    print(f"R{i+1}: prompt {res['prompt_tokens']} compl {res['completion_tokens']} finish {res['finish']} "
          f"ttft {res['ttft_s']}s decode {res['decode_tps']} t/s effective {res['effective_tps']} t/s "
          f"status={res['measurement_status']}", flush=True)
    if res["fatal_response"]:
        print("[fail] response failed, missing finish, or empty output; partial evidence saved; no further requests", flush=True)
        raise SystemExit(5)
(work / "turns.json").write_text(json.dumps(out, indent=1))
PY

client_status=$?
kill "$TRACE" 2>/dev/null; TRACE=
if ! kill -0 "$METRICS" 2>/dev/null; then cleanup; die "clock metrics sampler exited; see $WORK/gpu-metrics-error.log"; fi
capture_logs
if (( client_status != 0 )); then cleanup; exit "$client_status"; fi
ENGINE_SLOTS=$(awk '/hybrid experts:/{for(i=1;i<=NF;i++) if($i=="experts:") print $(i+1); exit}' "$WORK/engine.log")
PINNED=$(grep -oE 'RAM-tier experts pinned[^,]*' "$WORK/engine.log" | head -1)
python3 - "$OUT" "$ARM" "$DEPTH" "$WORK" "$ENGINE_SLOTS" "$engine_desc" "${SPLIT:-0}" "$PINNED" "$CTX" "$MTP" "$T" "$MODEL_HOST" "$IMAGE_ID" <<'PY'
import json, pathlib, statistics, sys
out, arm, depth, work, eslots, engine, split, pinned = sys.argv[1:9]
ctx, mtp, threads, model_host, image_id = sys.argv[9:14]
work = pathlib.Path(work)
clocks = []
cp = work / "clocks.csv"
if cp.exists():
    hdr = cp.read_text().splitlines()[0].split(",")
    for line in cp.read_text().splitlines()[1:]:
        v = dict(zip(hdr, line.split(",")))
        try: clocks.append({k: float(v[k]) for k in ("busy","sclk_mhz","mclk_mhz","edge_c","junction_c","mem_c","power_w") if v.get(k)})
        except Exception: pass
med = lambda k: statistics.median([c[k] for c in clocks if k in c]) if clocks else None
turns = json.load(open(work / "turns.json")) if (work / "turns.json").exists() else []
res = {"arm": arm, "engine": engine, "split": split == "1", "split_pinned_line": pinned or None,
       "model_host": model_host, "image_id": image_id,
       "requested_context": int(ctx), "loaded_context": int(ctx),
       "requested_mtp_drafts": int(mtp),
       "mtp_note": "--mtp 0 explicitly disables drafts; the q36 loader still allocates the model MTP block. Runtime acceptance is not inferred from this setting.",
       "cpu_threads": int(threads),
       "measurement_status": "UNGATED" if any(t.get("measurement_status") == "UNGATED" for t in turns) else "COUNTS_PRESENT",
       "engine_slots_per_layer": int(eslots) if eslots.isdigit() else None,
       "depth_nominal": depth, "depth_observed_prompt_tokens": turns[0].get("prompt_tokens") if turns else None,
       "turns": turns,
       "r2_decode_tps": turns[1].get("decode_tps") if len(turns) > 1 else None,
       "r2_effective_tps": turns[1].get("effective_tps") if len(turns) > 1 else None,
       "finish_reasons": [t.get("finish") for t in turns],
       "clocks": {"samples": len(clocks), "sclk_med_mhz": med("sclk_mhz"), "mclk_med_mhz": med("mclk_mhz"),
                  "busy_med_pct": med("busy"), "edge_max_c": max([c.get("edge_c",0) for c in clocks], default=None),
                  "junction_max_c": max([c.get("junction_c",0) for c in clocks], default=None),
                  "mem_max_c": max([c.get("mem_c",0) for c in clocks], default=None),
                  "power_med_w": med("power_w")},
       "timing_note": "decode_tps is a stream-content estimate: first visible content chunk may follow hidden/control tokens and SSE buffering. server_timings preserves native engine accounting; effective_tps includes request wall time."}
pathlib.Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("arm","split","engine_slots_per_layer","depth_observed_prompt_tokens","r2_decode_tps","finish_reasons")}, indent=1))
PY
result_status=$?
if (( result_status != 0 )); then cleanup; exit "$result_status"; fi
echo "[done] $OUT"; head -c 300 "$WORK/R2.txt" 2>/dev/null; echo
cleanup; trap - INT TERM HUP
