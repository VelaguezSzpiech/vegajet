#!/usr/bin/env bash
# Run ONE group of ops/rig_jobs/MANUAL_RUN.sh steps inside a gpuq window (session hermes-vj-1201, 2026-12-01).
# Why: gpuq caps a window at 1800 s / 4 model loads, so MANUAL_RUN (hours, ~15 loads) cannot run whole.
# Each group copies MANUAL_RUN's commands verbatim, writes to the same /data/vegajet/rig-results/<day>/ layout,
# and appends PASS/FAIL lines to its SUMMARY.txt. vj_ras_watch.py supervises the group (stop on UE/DE/fault).
#   gpuq run --session hermes-vj-1201 --purpose "VJ W1 J1" --max-sec 1800 --loads 3 -- \
#       bash ~/local-ai/scripts/vj_rig_step.sh W1
set -uo pipefail
GROUP=${1:?usage: vj_rig_step.sh W1|W2|W3|"MR:<ID> [<ID>...]"   (IDs = MANUAL_RUN block headers, e.g. "MR:J3 J4 J5 J5a")}
export VEGAJET_MODEL_PATH=$MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf
export VEGAJET_ROCM_PATH=$MNT/coding/opt/therock-7.12
# Campaigns run from a PINNED rig checkout (git worktree at one commit, own build/gpu-gfx906), never from the dev
# tree: on 2026-12-01 MANUAL_RUN.sh was rewritten in the dev tree mid-campaign and the later blocks failed to parse.
REPO=${VJ_RIG_TREE:-$HOME/src/vegajet-rig}
[[ -d $REPO/.git || -f $REPO/.git ]] || { echo "no rig checkout at $REPO (git worktree add $REPO <commit>)"; exit 2; }
export VJ_TP3_HW_PROFILE=${VJ_TP3_HW_PROFILE:-/data/vegajet/hw_profile-tp3-dec010.json}
export VJ_BASELINE_DIR=${VJ_BASELINE_DIR:-/data/vegajet/rig-results/baseline}
export VJ_PACK_HW_PROFILE=${VJ_PACK_HW_PROFILE:-/data/vegajet/hw_profile-pinned-1201.json}
export VJ205_DENSE_MODEL=${VJ205_DENSE_MODEL:-/data/vegajet/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q8_0.gguf}
export VJ205_MOE_MODEL=${VJ205_MOE_MODEL:-/data/vegajet/models/qwen3-30b-a3b/qwen3-30b-a3b-1L.gguf}
export VEGAJET_MICRO_MODEL_PATH=${VEGAJET_MICRO_MODEL_PATH:-/data/vegajet/ornith-2L-micro.gguf}
ROOT=/data/vegajet
DAY=$(date +%F)
RUN=$ROOT/rig-results/$DAY
G=$RUN/golden
B=build/gpu-gfx906
SUMMARY=$RUN/SUMMARY.txt
export RIG_RESULTS=$RUN/queue
mkdir -p "$G/layers"
[[ -s $VEGAJET_MODEL_PATH ]] || { echo "model missing: sudo mount -o ro $MNT/ai-active"; exit 2; }
[[ -e $HOME/local-ai/run/TRIPPED ]] && { echo "guard latch run/TRIPPED present"; exit 2; }
systemctl is-active --quiet mi50-guard || { echo "mi50-guard not active"; exit 2; }
cd "$REPO"
[[ -s $SUMMARY ]] || { echo "VegaJet manual rig run $DAY (split into gpuq windows by hermes-vj-1201)"; \
                       echo "git $(git describe --always --dirty --abbrev=12) ($(git rev-parse --abbrev-ref HEAD))"; } > "$SUMMARY"

body() {   # the step group, verbatim from MANUAL_RUN.sh; runs in its own process group
    set -euo pipefail
    CUR=$GROUP
    die()  { echo "STOP: $*" >&2; echo "FAIL  $CUR: $*" >> "$SUMMARY"; exit 1; }
    step() { CUR=$1; shift; echo; echo "=== $CUR: $* ($(date +%T))"; }
    ok()   { echo "PASS  $CUR" >> "$SUMMARY"; }
    q()    { tools/rig_queue.sh "$@" || die "job failed (rc=$?)"; }
    skip() { echo "SKIP  $1: $2" >> "$SUMMARY"; echo "--- SKIP $1: $2"; }
    warn() { echo "WARN  $1: $2" >> "$SUMMARY"; echo "--- WARN $1: $2"; }
    tier_includes() { return 0; }   # MR blocks are chosen by ID; MANUAL_RUN's tier gating does not apply
    FAST_MODEL=${VEGAJET_MICRO_MODEL_PATH:-$VEGAJET_MODEL_PATH}
    kfd_free() {
        local h; h=$(fuser /dev/kfd 2>/dev/null | tr -s ' ' || true)
        [[ -z ${h// /} ]] || { ps -o pid,user,etime,cmd -p "$(echo $h | tr ' ' ',')" >&2 || true; die "/dev/kfd in use by PID(s):$h"; }
    }
    step() { CUR=$1; shift; echo; echo "=== $CUR: $* ($(date +%T))"; kfd_free; }
    L=$G/layers
    case $GROUP in
    MR:*)
        # Run named MANUAL_RUN.sh blocks verbatim: each block runs from its "# ---- <ID>:" header to the next one.
        for id in ${GROUP#MR:}; do
            block=$(awk -v id="$id" 'index($0, "# ---- " id ":") == 1 {p = 1; next} /^# ---- / {p = 0} p' \
                ops/rig_jobs/MANUAL_RUN.sh)
            [[ -n $block ]] || die "no MANUAL_RUN block '# ---- $id:'"
            # Blocks are cut at "# ---- <ID>:" headers, but MANUAL_RUN wraps runs of blocks in
            # `if tier_includes ...; then` ... `fi` that cross those headers. Drop the wrapper lines (column-0
            # `if tier_includes` and the column-0 `fi` that closes it, or a stray `fi` closing a wrapper opened
            # in an earlier block) and keep every other if/fi.
            block=$(printf '%s\n' "$block" | awk '
                /^if tier_includes / { st[++n] = "T"; next }
                /^if / { st[++n] = "N"; print; next }
                /^fi[[:space:]]*$/ { if (n == 0) next; t = st[n--]; if (t == "T") next; print; next }
                { print }')
            bash -n <(printf '%s\n' "$block") || die "block $id does not parse after extraction"
            eval "$block"
        done ;;
    W1)
        step VJ-403-devices "standalone C consumer enumerates exactly one selected card"
        q --cards 0 --label VJ-403-devices -- env VJ_GPU_DEVICES=0 "$B/vj_kfd_devices" --expect 1
        ok
        step J1 "golden references: doctor, hw_profile, perf, parity tokens, logits, manifest"
        python3 tools/golden_capture.py --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" --tp 2 --cards 0,1 --priority 0 \
            --out "$G" > "$RUN/J1.log" 2>&1 || die "golden capture, see $RUN/J1.log"
        [[ -s $G/manifest.json ]] || die "no $G/manifest.json"
        grep -q INCOMPLETE "$RUN/J1.log" && die "golden set INCOMPLETE, see $RUN/J1.log"
        ok ;;
    W2|W3)
        sizes=$([[ $GROUP == W2 ]] && echo 1,2 || echo 3)
        step "J2-tp$sizes" "baseline gate TP $sizes (32/32 + 129/129 parity, 0 B spill, 0 UE/DE)"
        # DEC-010: TP=3 pinned where the frozen runner reads it (private HOME profile + VEGAJET_TRUST_HW_PROFILE=1).
        pin=()
        if [[ $sizes == 3 && -n ${VJ_TP3_HW_PROFILE:-} ]]; then
            mkdir -p "$RUN/tp3-pinned-home/.config/vegajet" && cp "$VJ_TP3_HW_PROFILE" "$RUN/tp3-pinned-home/.config/vegajet/hw_profile.json"
            pin=(env "HOME=$RUN/tp3-pinned-home" VEGAJET_TRUST_HW_PROFILE=1)
        fi
        q --rig --priority 0 --label "J2-baseline-tp$sizes" -- "${pin[@]}" \
            python3 tools/ci_regression.py --gpu-matrix "$sizes" --model "$VEGAJET_MODEL_PATH" --vegajet "$B/vegajet" \
            --out-dir "$G/gpu-matrix-tp${sizes//,/}"
        ok ;;
    SELFTEST)
        # Reproduces the 2026-12-01 escape: a child in its own session that ignores SIGINT (no GPU use).
        setsid bash -c 'trap "" INT; sleep 300' &
        trap "" INT; sleep 300 ;;
    *) echo "unknown group $GROUP" >&2; exit 2 ;;
    esac
}
export -f body; export GROUP SUMMARY RUN G B VEGAJET_MODEL_PATH RIG_RESULTS VJ_TP3_HW_PROFILE VJ_BASELINE_DIR
TAG=$(echo "$GROUP" | tr ' :' '_-')
LOG=$RUN/$TAG-$(date +%H%M%S).log
RAS=$RUN/$TAG-ras.log
setsid bash -c body > "$LOG" 2>&1 &
P=$!
# Stop the WHOLE tree of the step on INT/TERM (gpuq cap-kill or RAS stop, Ctrl-C): the step runs in its own process
# group (setsid) and some children (timeout, golden_capture.py) start further groups or ignore SIGINT, so signalling
# one group is not enough (2026-12-01: golden_capture swallowed SIGINT and its next bench ran outside the window).
# J1's `doctor --bench` rewrites the GLOBAL ~/.config/vegajet/hw_profile.json that other VegaJet builds read:
# keep this run's copy as an artifact, then restore the pre-session file (also on a signal stop).
restore_profile() {
    if ! cmp -s ~/.config/vegajet/hw_profile.json ~/local-ai/backups/hw_profile.pre-hermes-vj-1201.json; then
        cp ~/.config/vegajet/hw_profile.json "$RUN/$TAG-hw_profile.written.json"
        cp -a ~/local-ai/backups/hw_profile.pre-hermes-vj-1201.json ~/.config/vegajet/hw_profile.json
        echo "hw_profile.json restored (run copy: $RUN/$TAG-hw_profile.written.json)"
    fi
}
descendants() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done; }
stop_tree() { local s=$1 p; for p in $P $(descendants "$P"); do kill -"$s" "$p" 2>/dev/null; done; }
on_stop() {
    echo "vj_rig_step: stop requested, draining $GROUP (INT, TERM after 30 s, KILL after 40 s)"
    stop_tree INT
    for _ in $(seq 30); do
        sleep 1
        if [[ -z $(descendants "$P") ]] && ! kill -0 "$P" 2>/dev/null; then break; fi
    done
    stop_tree TERM; sleep 10; stop_tree KILL
    restore_profile
    echo "STOP  $GROUP: stopped by signal" >> "$SUMMARY"
    exit 130
}
trap on_stop INT TERM
sleep 1
python3 "$HOME/local-ai/scripts/vj_ras_watch.py" --pgid "$P" --log "$RAS" &
W=$!
wait "$P"; RC=$?
wait "$W"; WRC=$?
restore_profile
echo "$GROUP rc=$RC ras_watch rc=$WRC log=$LOG"
tail -n 40 "$LOG"; echo "--- ras"; cat "$RAS"; echo "--- summary"; cat "$SUMMARY"
exit "$RC"
