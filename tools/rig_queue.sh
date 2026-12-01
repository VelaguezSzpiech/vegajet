#!/usr/bin/env bash
# rig_queue.sh — serialize /dev/kfd jobs so many AI agents can share one GPU rig.
#
#   tools/rig_queue.sh --cards 0 -- ./build/vegajet bench --mask 0
#   tools/rig_queue.sh --cards 1,2 --timeout 3600 -- ctest -L gpu
#   tools/rig_queue.sh --rig --priority 1 -- ./scripts/qualify.sh
#
# Per-card locks let three 1-card jobs run side by side; --rig takes every card.
# Lower --priority numbers are served first by agents that respect the waiting list
# (advisory). Results are appended as JSON lines to $RIG_RESULTS/<date>.jsonl.
set -euo pipefail

LOCK_DIR=${RIG_LOCK_DIR:-/var/lock/vegajet}
RESULTS=${RIG_RESULTS:-$HOME/rig-results}
N_CARDS=${RIG_N_CARDS:-3}
cards="" ; whole=0 ; prio=3 ; timeout_s=1800 ; label=""
caller_vj_gpu_devices=${VJ_GPU_DEVICES:-}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cards) cards="$2"; shift 2;;
    --rig) whole=1; shift;;
    --priority) prio="$2"; shift 2;;
    --timeout) timeout_s="$2"; shift 2;;
    --label) label="$2"; shift 2;;
    --) shift; break;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done
[[ $# -gt 0 ]] || { echo "usage: $0 (--cards 0[,1] | --rig) [--priority 0-4] [--timeout s] [--label x] -- cmd..." >&2; exit 2; }
[[ "$prio" =~ ^[0-4]$ ]] || { echo "priority must be 0-4" >&2; exit 2; }

mkdir -p "$LOCK_DIR" "$RESULTS"
if [[ $whole -eq 1 ]]; then cards=$(seq -s, 0 $((N_CARDS-1))); fi
[[ -n "$cards" ]] || { echo "need --cards or --rig" >&2; exit 2; }
IFS=',' read -ra list <<< "$cards"
for c in "${list[@]}"; do [[ "$c" =~ ^[0-9]+$ && "$c" -lt "$N_CARDS" ]] || { echo "bad card: $c" >&2; exit 2; }; done

# Advisory waiting list so higher-priority jobs can be seen by schedulers/agents.
ticket="$LOCK_DIR/waiting.$prio.$$"
echo "$(date -Is) prio=$prio cards=$cards label=${label:-} cmd=$*" > "$ticket"
trap 'rm -f "$ticket"' EXIT

# Acquire card locks in ascending order (prevents deadlock between multi-card jobs).
# Conductor can pause the whole rig (GPU wedge, maintenance): touch $LOCK_DIR/PAUSED
while [[ -e "$LOCK_DIR/PAUSED" ]]; do sleep 15; done
# Yield to strictly higher-priority waiters BEFORE taking any lock (no hold-and-wait).
while ls "$LOCK_DIR"/waiting.* 2>/dev/null | awk -F. -v p="$prio" '{ if ($(NF-1) < p) f=1 } END { exit !f }'; do sleep 5; done
fds=()
for c in $(printf '%s\n' "${list[@]}" | sort -n); do
  exec {fd}>"$LOCK_DIR/card$c.lock"
  flock "$fd"
  fds+=("$fd")
done
rm -f "$ticket"

start=$(date +%s)
export VEGAJET_CARD_MASK="$cards"
# The engine's selector is VJ_GPU_DEVICES; VEGAJET_CARD_MASK is kept for tools that read the lock list
# (tools/rig_run.py, tests/xgmi_links.cpp). Export the locked cards as the default selection for a card
# SUBSET only, and never over a caller's explicit value: a whole-rig (--rig) window exports nothing so
# `vegajet bench --tp N` still pins itself to the first N cards.
if [[ $whole -eq 0 && -z "$caller_vj_gpu_devices" ]]; then
  export VJ_GPU_DEVICES="$cards"
fi
set +e
timeout --signal=INT --kill-after=60 "$timeout_s" "$@"
rc=$?
set -e
end=$(date +%s)

printf '{"ts":"%s","label":"%s","cards":"%s","priority":%s,"rc":%s,"seconds":%s,"cmd":"%s","git":"%s"}\n' \
  "$(date -Is)" "${label}" "$cards" "$prio" "$rc" "$((end-start))" \
  "$(printf '%s ' "$@" | sed 's/"/\\"/g')" "$(git rev-parse --short HEAD 2>/dev/null || echo none)" \
  >> "$RESULTS/$(date +%F).jsonl"
exit $rc
