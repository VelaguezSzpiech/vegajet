#!/usr/bin/env bash
# dsv41_run.sh (session 80346f) - launcher for strata-dsv41 (gfx906 build) on the 2x MI50, plus the llama.cpp reference.
#
#   scripts/dsv41_run.sh <mode> [extra engine args...]
#
# Modes (GPU = takes run/gpu.lock, refuses on run/TRIPPED / run/NO-GPU-STOP, needs the STATUS.md MI50 row):
#   pack        CPU only. tools/dsv41/pack_gguf.py over the 5 Coder shards + Engram + DSpark drafter -> $PACK,
#               then copies data/dsv41/profile-coder.bin as expert-profile.bin and runs `--pack-info` (no device).
#               Refuses until every file has its .ok marker.
#   unit-tests  GPU. ds4_gguf_test, ds4_iq_test, ds4_route_guard_test (+ ds4_dq_test if built), each its own record.
#   smoke       GPU. c1 prompt, greedy, $N tokens (default 128), --dspark none; stdout ids -> decoded text.
#   logits      GPU. Needs REF=<llama.cpp reference json> (dsv41_compare.py llama-fetch). Runs
#               (1) teacher forced: --ids @<prompt + ref tokens> --dump-logits, (2) free greedy --n <len(ref)>,
#               then dsv41_compare.py strata-dump + gate. PROMPT=c1 (default) or c4k (2 GB of logits); never c64k.
#   serve       GPU. The engine's stdin protocol (--serve), interactive (docker -i). Not wrapped in bench_record.
#   bench       GPU. PROMPT=c64k (default) populated prompt, greedy N=256 decode, DS4_TOKLOG=1, wrapped in
#               scripts/bench_record.py run --kind benchmark (BASELINE=<run id> required unless UNGATED=1);
#               REPEATS (default 3) separate cold processes, each its own run id (-r1, -r2, ...).
#   ref         llama.cpp reference server (llama-server, prompt cache off) on 127.0.0.1:$REF_PORT.
#               REF_BACKEND=cpu (default; host build-cpu, no GPU, no lock) or hip (GPU: container, lock).
#               Then: scripts/dsv41_compare.py llama-fetch --url http://127.0.0.1:$REF_PORT --prompt ... --out REF.json
#
# Env: DRY_RUN=1 print the commands only (no lock, no checks that block) | GPUS=0,1 (ROCm indices inside the
#   container; the 3070 is invisible to ROCm) | IMAGE (runtime image with gfx906 rocBLAS assets) | PACK | N | PROMPT |
#   MAXCTX | DSPARK (none|on|off|auto; default none for correctness, bench default none) | OUT (run dir) |
#   VRAM_WAIT (s, default 600) | LOCK_WAIT (s, default 0) | SESSION (default 80346f) | RUN_TAG (slug suffix).
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SESSION=${SESSION:-80346f}
MODE=${1:-}; shift || true
DRY_RUN=${DRY_RUN:-0}
SRC=${SRC:-$HOME/src/strata-dsv41-gfx906}
BIN_DIR=${BIN_DIR:-$SRC/build-dsv41}
MODEL_DIR=${MODEL_DIR:-$MNT/coding/models/dsv41-flash-1017-coder}
SHARD_DIR=$MODEL_DIR/IQ2_XXS
SHARD1=$SHARD_DIR/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf
ENGRAM=$MODEL_DIR/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf
DSPARK_GGUF=${DSPARK_GGUF:-$MODEL_DIR/dspark/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf}
PACK=${PACK:-$SHARD_DIR/maya-ds4}
PROMPTS=${PROMPTS:-$ROOT/run/dsv41-prompts-80346f}
# xxdoman/llama-mi50-rocm7.2:v5 carries 156 gfx906 rocBLAS files (ROCm 7.2.0); the binary was built in
# strata-gfx906-builder (7.2.1, NO gfx906 rocBLAS files). ldd resolves in both (checked 2026-11-12, no GPU).
IMAGE=${IMAGE:-xxdoman/llama-mi50-rocm7.2:v5}
GPUS=${GPUS:-0,1}
DSPARK=${DSPARK:-none}
VRAM_WAIT=${VRAM_WAIT:-600}
LOCK_WAIT=${LOCK_WAIT:-0}
LLAMA_SRC=${LLAMA_SRC:-$HOME/src/llama.cpp-ds41}
REF_PORT=${REF_PORT:-8190}
REF_BACKEND=${REF_BACKEND:-cpu}
STAMP=$(date -u +%Y%m%dT%H%MZ)
OUT=${OUT:-$ROOT/run/dsv41-$MODE-$SESSION-$STAMP}
TAG=${RUN_TAG:+-$RUN_TAG}

die() { echo "REFUSED: $*" >&2; exit 2; }
say() { echo "[dsv41_run] $*" >&2; }
q() { printf '%q ' "$@"; }
run() {  # run or print a command (array)
  if [[ $DRY_RUN == 1 ]]; then echo "DRY_RUN: $(q "$@")"; else "$@"; fi
}

[[ -n $MODE ]] || { sed -n 2,30p "$0"; exit 2; }
case $MODE in pack|unit-tests|smoke|logits|serve|bench|ref) ;; *) die "unknown mode $MODE";; esac

needs_gpu() {
  case $MODE in unit-tests|smoke|logits|serve|bench) return 0;; ref) [[ $REF_BACKEND == hip ]];; *) return 1;; esac
}

mi50_dirs() {  # PCI dirs of every MI50 (1002:66a1)
  local d
  for d in /sys/bus/pci/devices/*; do
    [[ -r $d/vendor && $(cat "$d/vendor") == 0x1002 && $(cat "$d/device") == 0x66a1 ]] && echo "$d"
  done
}

preflight_gpu() {
  [[ -e $ROOT/run/NO-GPU-STOP ]] && die "run/NO-GPU-STOP present (user stop; only the user lifts it)"
  [[ -e $ROOT/run/TRIPPED ]] && die "run/TRIPPED present (find the cause first, AGENTS.md B7)"
  # W3: the STATUS.md MI50 row must name this session (FORCE_OWNER_OK=1 only on the user's word)
  local row
  row=$(grep -m1 '^| MI50' "$ROOT/STATUS.md" || true)
  if [[ $row != *"$SESSION"* && ${FORCE_OWNER_OK:-0} != 1 ]]; then
    die "STATUS.md MI50 row does not name session $SESSION: ${row:0:160}"
  fi
  systemctl is-active --quiet mi50-guard || die "mi50-guard.service not active (sudo systemctl restart mi50-guard)"
  local hb age
  hb=$ROOT/run/heartbeat
  [[ -e $hb ]] || die "guard heartbeat $hb missing"
  age=$(( $(date +%s) - $(stat -c %Y "$hb") ))
  (( age < 120 )) || die "guard heartbeat ${age}s old (>= 120 s)"
  local d n=0 cap
  for d in $(mi50_dirs); do
    n=$((n + 1))
    cap=$(( $(cat "$d"/hwmon/hwmon*/power1_cap) / 1000000 ))
    POLICY_W=$(. /etc/workstation/gpu-power.conf 2>/dev/null; echo "${MI50_POWER_CAP_W:-200}")   # owner cap (200 W since 2026-12-05)
    (( cap <= POLICY_W )) || die "$(basename "$d") cap ${cap} W > ${POLICY_W} W: above the owner power policy (/etc/workstation/gpu-power.conf, GOLDEN G-SF-07)"   # 80346f: was a stale 100 W-era warning
  done
  (( n == 2 )) || die "expected 2 MI50, found $n"
}

take_lock() {
  mkdir -p "$ROOT/run"
  exec 9>>"$ROOT/run/gpu.lock"
  flock -w "$LOCK_WAIT" 9 || die "run/gpu.lock held by another process (LOCK_WAIT=$LOCK_WAIT s)"
  say "holding run/gpu.lock (fd 9) pid $$"
}

wait_vram_free() {  # both cards < 1 GiB used
  local t0 d used busy
  t0=$(date +%s)
  while :; do
    busy=0
    for d in $(mi50_dirs); do
      used=$(cat "$d/mem_info_vram_used")
      (( used < 1073741824 )) || { busy=1; say "$(basename "$d") VRAM used $((used >> 20)) MiB"; }
    done
    (( busy == 0 )) && return 0
    (( $(date +%s) - t0 < VRAM_WAIT )) || die "VRAM not free after ${VRAM_WAIT}s"
    sleep 15
  done
}

check_model() {
  local f
  for f in "$SHARD_DIR"/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-0000{1,2,3,4,5}-of-00006.gguf "$ENGRAM"; do
    [[ -e $f.ok ]] || { [[ $DRY_RUN == 1 ]] && say "DRY_RUN note: $f has no .ok yet" || die "$f has no .ok marker"; }
  done
}

docker_base() {  # array DOCKER: GPU passthrough, binary + model read-only, OUT/prompts writable
  local name=dsv41-$SESSION-$MODE
  DOCKER=(sudo -n docker run --rm --init --name "$name" --network host
    --user "$(id -u):$(id -g)" --group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)"
    --device=/dev/kfd --device=/dev/dri --ipc=host --ulimit memlock=-1 --security-opt seccomp=unconfined
    -e HOME=/tmp -e DS4_COPY_PIN=0 -e DS4_STORE_ZC=0 -e STRATA_ARENA_PIN_GIB=none -e HIP_VISIBLE_DEVICES="$GPUS" -e ROCR_VISIBLE_DEVICES="$GPUS"
    -v "$BIN_DIR":/opt/dsv41/bin:ro -v "$MODEL_DIR":"$MODEL_DIR":ro -v "$PROMPTS":"$PROMPTS":ro
    -v "$OUT":"$OUT" -w "$OUT")
  [[ $PACK == "$MODEL_DIR"/* ]] || DOCKER+=(-v "$PACK":"$PACK":ro)
  local kv
  while IFS= read -r kv; do case $kv in DS4_*|STRATA_*) DOCKER+=(-e "$kv");; esac; done < <(env)
  DOCKER+=(--entrypoint "")
}

engine_args() {  # common strata-dsv41 args; profile read-only so the ro model dir is never written
  local prof=$PACK/expert-profile.bin
  ENG=(/opt/dsv41/bin/strata-dsv41 --pack "$PACK" --gpus "$(seq -s, 0 $(( $(tr -cd , <<<"$GPUS" | wc -c) )))"
       --dspark "$DSPARK" --max-context "${MAXCTX:-$1}")
  if [[ -e $prof ]]; then ENG+=(--expert-profile "$prof" --profile-readonly); else ENG+=(--expert-profile none); fi
}

record() {  # record <slug> <kind> <context> -- cmd...   (bench_record.py run; output.log in results/runs/<id>/)
  local slug=$1 kind=$2 ctx=$3; shift 4
  local id=$STAMP-$SESSION-dsv41-$slug$TAG
  local extra=()
  [[ -n ${BASELINE:-} ]] && extra+=(--baseline "$BASELINE")
  [[ -n ${PROMPT_JSON:-} ]] && extra+=(--config "$PROMPT_JSON")
  RUN_ID=$id
  run python3 "$ROOT/scripts/bench_record.py" run --id "$id" --session "$SESSION" --kind "$kind" \
    --purpose "strata-dsv41 gfx906 $MODE ($slug) on 2x MI50, DeepSeek-V4.1-Flash-1017 ISTA Coder IQ2_XXS" \
    --model "$SHARD1" --engine "${REC_ENGINE:-$BIN_DIR/strata-dsv41}" --image "$IMAGE" --context "$ctx" \
    --flags "GPUS=$GPUS DSPARK=$DSPARK MAXCTX=${MAXCTX:-} PACK=$PACK" "${extra[@]}" -- "$@"
}

prompt_ids() { PROMPT_JSON=$PROMPTS/$1.json; [[ -e $PROMPT_JSON ]] || die "$PROMPT_JSON missing (run scripts/dsv41_prompts.py)"; }
prompt_len() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['n_tokens'])" "$PROMPTS/$1.json"; }

# ------------------------------------------------------------------ preflight
if needs_gpu; then
  if [[ $DRY_RUN == 1 ]]; then
    say "DRY_RUN: would check NO-GPU-STOP/TRIPPED, STATUS.md owner, guard, caps; take run/gpu.lock; wait for VRAM < 1 GiB on both cards"
    [[ -e $ROOT/run/NO-GPU-STOP ]] && say "DRY_RUN note: run/NO-GPU-STOP present - a real run would be refused"
    [[ -e $ROOT/run/TRIPPED ]] && say "DRY_RUN note: run/TRIPPED present - a real run would be refused"
  else
    preflight_gpu
    take_lock
    preflight_gpu   # 80346f: re-check after a possibly long lock wait (stale state)
    wait_vram_free
    # 80346f: host RAM headroom (the engine keeps overflow experts in RAM; RAM pressure on registered host memory froze
    # peer GPUs earlier). Wait up to VRAM_WAIT s for MemAvailable >= RAM_MIN_GIB (default 24), else refuse.
    for _i in $(seq 1 $(( ${VRAM_WAIT:-600} / 5 ))); do
      _av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); (( _av >= ${RAM_MIN_GIB:-24} )) && break; sleep 5; done
    (( _av >= ${RAM_MIN_GIB:-24} )) || die "MemAvailable ${_av} GiB < ${RAM_MIN_GIB:-24} GiB after waiting"
    say "MemAvailable ${_av} GiB"
  fi
fi
[[ $DRY_RUN == 1 ]] || mkdir -p "$OUT"
say "mode $MODE, out $OUT"

case $MODE in
pack)
  check_model
  shards=()
  for i in 1 2 3 4 5; do shards+=("DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-0000$i-of-00006.gguf"); done
  [[ -e $DSPARK_GGUF.ok || $DRY_RUN == 1 ]] || die "$DSPARK_GGUF has no .ok"
  # docs/DEEPSEEK41.md:73-75 recipe; the six-shard set carries deepseek41.engram.* incl. token_map, so no --engram-meta
  run python3 "$SRC/tools/dsv41/pack_gguf.py" --model "$SHARD_DIR" --shards "${shards[@]}" --engram "$ENGRAM" \
      --dspark-gguf "$DSPARK_GGUF" --dspark-noise-token 128799 --out "$PACK"   # 80346f: ISTA GGUFs omit it (pack tool help); 0 breaks DSpark
  run cp "$SRC/data/dsv41/profile-coder.bin" "$PACK/expert-profile.bin"
  run "$BIN_DIR/strata-dsv41" --pack "$PACK" --pack-info   # host run is fine: --pack-info opens no device
  ;;
unit-tests)
  docker_base
  ran=0; failed=0   # 80346f: exit nonzero on any failure or when nothing ran; judge by the run manifest's exit code
  for t in ds4_gguf_test ds4_iq_test ds4_route_guard_test ds4_dq_test; do
    [[ -x $BIN_DIR/$t ]] || { say "skip $t (not built)"; continue; }
    [[ $DRY_RUN == 1 ]] || preflight_gpu
    REC_ENGINE=$BIN_DIR/$t record "unit-$t" correctness 0 -- "${DOCKER[@]}" "$IMAGE" /opt/dsv41/bin/$t || say "FAIL $t (wrapper exit $?)"
    ran=$((ran+1))
    if [[ $DRY_RUN != 1 ]]; then
      rc=$(python3 -c "import json,sys;m=json.load(open(sys.argv[1]));print(m.get('exit_code',1))" "$ROOT/results/runs/$RUN_ID/manifest.json" 2>/dev/null || echo 1)
      [[ $rc == 0 ]] || { say "FAIL $t (test exit $rc, see results/runs/$RUN_ID/output.log)"; failed=$((failed+1)); }
    fi
  done
  [[ $ran -gt 0 ]] || { say "FAIL: no unit test ran"; exit 1; }
  [[ $failed == 0 ]] || { say "unit-tests: $failed of $ran failed"; exit 1; }
  ;;
smoke)
  check_model
  P=${PROMPT:-c1}; prompt_ids "$P"; N=${N:-128}
  docker_base; engine_args 4096
  record "smoke-$P" correctness "$(prompt_len "$P")" -- "${DOCKER[@]}" "$IMAGE" "${ENG[@]}" --ids "@$PROMPTS/$P.ids" --n "$N" "$@"
  if [[ $DRY_RUN != 1 ]]; then
    log=$ROOT/results/runs/$RUN_ID/output.log
    python3 "$ROOT/scripts/dsv41_compare.py" strata-greedy --stdout "$log" --prompt "$PROMPT_JSON" --out "$OUT/smoke-$P.json"
    python3 "$ROOT/scripts/dsv41_prompts.py" --decode "$OUT/smoke-$P.json" | tee "$OUT/smoke-$P.txt" || true
  fi
  ;;
logits)
  check_model
  P=${PROMPT:-c1}; [[ $P != c64k ]] || die "logits on c64k would dump ~33 GB; use c1 or c4k"
  prompt_ids "$P"
  [[ -n ${REF:-} ]] || die "REF=<llama.cpp reference json> required (dsv41_compare.py llama-fetch)"
  [[ -e $REF || $DRY_RUN == 1 ]] || die "$REF missing"
  docker_base; engine_args 8192
  run python3 "$ROOT/scripts/dsv41_compare.py" strata-ids --prompt "$PROMPT_JSON" --ref "$REF" --out "$OUT/tf.ids"
  record "logits-tf-$P" correctness "$(prompt_len "$P")" -- "${DOCKER[@]}" "$IMAGE" "${ENG[@]}" --ids "@$OUT/tf.ids" --dump-logits "$OUT/tf.f32" "$@"
  NREF=$( [[ -e ${REF} ]] && python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['tokens']))" "$REF" || echo 128)
  record "logits-greedy-$P" correctness "$(prompt_len "$P")" -- "${DOCKER[@]}" "$IMAGE" "${ENG[@]}" --ids "@$PROMPTS/$P.ids" --n "$NREF" "$@"
  GREEDY_LOG=$ROOT/results/runs/${RUN_ID}/output.log
  run python3 "$ROOT/scripts/dsv41_compare.py" strata-dump --dump "$OUT/tf.f32" --prompt "$PROMPT_JSON" --ref "$REF" \
      --greedy-stdout "$GREEDY_LOG" --out "$OUT/cand.json"
  set +e
  run python3 "$ROOT/scripts/dsv41_compare.py" gate "$REF" "$OUT/cand.json" --json "$OUT/gate.json"
  rc=$?
  set -e
  say "gate exit $rc (0 pass, 1 fail, 2 unusable); record it: bench_record.py result --id <run> --correctness ..."
  exit $rc
  ;;
serve)
  check_model
  docker_base; engine_args 65536
  DOCKER=("${DOCKER[@]:0:5}" -i "${DOCKER[@]:5}")
  say "stdin protocol; Ctrl-D or QUIT ends it. Not recorded by bench_record (wrap your client's run instead)."
  run "${DOCKER[@]}" "$IMAGE" "${ENG[@]}" --serve "$@"
  ;;
bench)
  check_model
  P=${PROMPT:-c64k}; prompt_ids "$P"; N=${N:-256}
  [[ -n ${BASELINE:-} || ${UNGATED:-0} == 1 ]] || die "BASELINE=<run id> required (B3), or UNGATED=1 for a labelled first run"
  docker_base; engine_args 65536
  DOCKER+=(-e DS4_TOKLOG=1 -e DS4_FEEDLOG=1)
  ids=()
  for r in $(seq 1 "${REPEATS:-3}"); do   # each repeat is a fresh process = a cold turn (no follow-up turn in CLI mode)
    TAG=${RUN_TAG:+-$RUN_TAG}-r$r
    if [[ $DRY_RUN != 1 ]]; then
      # 80346f 2026-11-13: per-repeat lock (peer agreement with desktop-fd): hold run/gpu.lock for one repeat only,
      # release it between repeats so peer waiters get a turn (holds <= ~10 min).
      if (( r > 1 )); then
        flock -u 9; exec 9>&-; say "released run/gpu.lock between repeats"; sleep "${LOCK_GAP:-20}"
        LOCK_WAIT=${LOCK_WAIT_REPEAT:-5400} take_lock; wait_vram_free   # peers slot in during the gap: wait, never die
      fi
      preflight_gpu   # re-check before every repeat (guard may have tripped)
    fi
    record "bench-$P-n$N" benchmark "$(prompt_len "$P")" -- "${DOCKER[@]}" "$IMAGE" "${ENG[@]}" --ids "@$PROMPTS/$P.ids" --n "$N" "$@" \
      || say "repeat $r exit $? - check results/runs/$RUN_ID/output.log and journalctl -u mi50-guard before going on"
    ids+=("$RUN_ID")
  done
  say "close the loop for ${ids[*]}: bench_record.py result --id <id> decode_tps=... prefill_tps=... --verdict ... (B5)"
  ;;
ref)
  P=${PROMPT:-c1}
  CTX=${MAXCTX:-8192}
  # prompt cache reuse off: llama.cpp #30944 (deepseek41 single-token corruption on cached-prefix reuse);
  # the client also sends cache_prompt=false. -np 1: one slot, no batching across requests.
  SARGS=(-m "$SHARD1" --host 127.0.0.1 --port "$REF_PORT" -c "$CTX" -np 1 --cache-reuse 0 --no-cache-prompt --cache-ram 0 --no-warmup)
  if [[ $REF_BACKEND == cpu ]]; then
    check_model
    # 80346f: the CPU reference streams ~72 GB of weights through the page cache on a 62 GiB box shared with peer
    # engines; RAM pressure caused multi-second GPU freezes for peers (desktop-fd finding). Refuse unless the caller
    # confirms the peers were told and no peer engine holds large host memory.
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    say "MemAvailable ${avail} GiB"
    [[ ${REF_RAM_OK:-0} == 1 || $DRY_RUN == 1 ]] || die "CPU reference needs REF_RAM_OK=1 (tell peers first; MemAvailable ${avail} GiB vs ~72 GB model)"
    run env OMP_NUM_THREADS="${REF_THREADS:-8}" "$LLAMA_SRC/build-cpu/bin/llama-server" "${SARGS[@]}" -t "${REF_THREADS:-8}" "$@"
  else
    check_model
    docker_base
    DOCKER+=(-v "$LLAMA_SRC/build-hip":/opt/llama:ro -e LD_LIBRARY_PATH=/opt/llama/bin:/opt/rocm/lib)
    # 72 GB of weights > 64 GB VRAM: experts of the first NCPU_MOE layers stay in host RAM (UNVERIFIED sizing)
    run "${DOCKER[@]}" "$IMAGE" /opt/llama/bin/llama-server "${SARGS[@]}" -ngl 999 --n-cpu-moe "${NCPU_MOE:-12}" \
        --split-mode layer --tensor-split 1,1 "$@"
  fi
  ;;
esac
