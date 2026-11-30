#!/usr/bin/env bash
# worker_loop.sh — keep a headless worker session pulling tasks from the board.
# Usage (from the worker's worktree, env AGENT_ID/AGENT_VENDOR/AGENT_CAPS/VJ_BOARD_DIR set):
#   tools/worker_loop.sh claude -p        |  tools/worker_loop.sh codex exec
#   tools/worker_loop.sh gemini -p        |  tools/worker_loop.sh opencode run
# Check your CLI version's --help for the exact non-interactive flag and auto-approve setting.
set -uo pipefail
: "${AGENT_ID:?set AGENT_ID}" "${VJ_BOARD_DIR:?set VJ_BOARD_DIR}"
PROMPT_FILE=${PROMPT_FILE:-docs/WORKER_PROMPT.md}
IDLE_SLEEP=${IDLE_SLEEP:-300}
mkdir -p .worker-logs
while true; do
  if [[ -e /var/lock/vegajet/STOP_FLEET ]]; then echo "STOP_FLEET present, exiting"; exit 0; fi
  # Skip the (costly) model call when the board has nothing for us.
  if python3 tools/board.py next 2>/dev/null | grep -q '"idle": true' && \
     ! gh pr list --state open --label "review:${AGENT_VENDOR:-none}" --json number -q '.[0].number' 2>/dev/null | grep -q .; then
    sleep "$IDLE_SLEEP"; continue
  fi
  log=".worker-logs/$(date +%F_%H%M%S).log"
  prompt="$(envsubst < "$PROMPT_FILE")"
  "$@" "$prompt" 2>&1 | tee "$log"
  sleep 20
done
