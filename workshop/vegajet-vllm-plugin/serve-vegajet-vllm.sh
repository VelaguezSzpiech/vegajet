#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# One-command launcher for Qwen4-35B-A3B GGUF TP=2 on pinned gfx906-vllm + vegajet-vllm-plugin.
# Enforces GPU clearance, ROCm 10.2 ABI, safety guards, dynamic topology, and supervised lease.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
VENV_DIR="${VEGAJET_VENV_DIR:-/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/venv}"
MODEL_DIR="${VEGAJET_MODEL_DIR:-${AI_MODELS:-/srv/ai/models}/qwen/qwen4-35b-a3b/unsloth/UD-Q4_K_XL}"
MODEL_FILE="$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
CHECKPOINT="${VEGAJET_CHECKPOINT:-/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/checkpoint.json}"
RIG_QUEUE="${VEGAJET_RIG_QUEUE:-/srv/dev-bulk/builds/vj-r2-1212-161834/resume/src/tools/rig_queue.sh}"
HOST="${VEGAJET_HOST:-127.0.0.1}"
PORT="${VEGAJET_PORT:-8000}"
MODEL_ALIAS="qwen4-35b"
PID_FILE="${VEGAJET_PID_FILE:-/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/logs/server.pid}"
LOG_FILE="${VEGAJET_LOG_FILE:-/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/logs/server.log}"
MAX_MODEL_LEN="${VEGAJET_MAX_MODEL_LEN:-8192}"
MAX_BATCHED_TOKENS="${VEGAJET_MAX_BATCHED_TOKENS:-2048}"
MAX_NUM_SEQS="${VEGAJET_MAX_NUM_SEQS:-4}"
GPU_MEM_UTIL="${VEGAJET_GPU_MEM_UTIL:-0.85}"

usage() {
    cat <<EOF
Usage: $0 <command> [options]
Commands:
  --check      Offline preflight check (zero device access)
  start        Start supervised TP=2 server (VEGAJET_OP=0 stock | VEGAJET_OP=1 enabled)
  rollback     One-command rollback to pristine stock mode (VEGAJET_OP=0)
  health       Check loopback /health and /v1/models
  smoke        Run real chat completion smoke test against http://$HOST:$PORT
  stop         Cooperatively stop and drain running server
EOF
}

resolve_tp2_pair() {
    # Dynamically resolve x16-x16 TP=2 pair from /run/mi50/topology.env (no hardcoded PCI BDFs)
    if [[ -r /run/mi50/topology.env ]]; then
        # shellcheck source=/dev/null
        source /run/mi50/topology.env
        IFS=',' read -ra widths <<< "${MI50_LINK_WIDTHS:-x16,x8,x16}"
        local pair=()
        for i in "${!widths[@]}"; do
            if [[ "${widths[$i]}" == "x16" ]]; then
                pair+=("$i")
            fi
        done
        if [[ "${#pair[@]}" -ge 2 ]]; then
            echo "${pair[0]},${pair[1]}"
            return 0
        fi
    fi
    echo "0,2"
}

cmd="${1:-start}"
shift || true

case "$cmd" in
    -h|--help)
        usage
        exit 0
        ;;
    --check)
        [[ -x "$VENV_DIR/bin/python" ]] || { echo "HOLD: private venv missing at $VENV_DIR (run ./install.sh)" >&2; exit 1; }
        exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/scripts/preflight.py" \
            --model-dir "$MODEL_DIR" \
            --checkpoint "$CHECKPOINT" \
            --host "$HOST" \
            --port "$PORT" \
            "$@"
        ;;
    health)
        curl -fsS --connect-timeout 3 --max-time 10 "http://$HOST:$PORT/health"
        echo ""
        curl -fsS --connect-timeout 3 --max-time 10 "http://$HOST:$PORT/v1/models"
        echo ""
        ;;
    smoke)
        exec "$VENV_DIR/bin/python" "$SCRIPT_DIR/scripts/chat_client.py" \
            --base-url "http://$HOST:$PORT/v1" \
            --model "$MODEL_ALIAS" \
            --smoke \
            "$@"
        ;;
    stop)
        if [[ -f "$PID_FILE" ]]; then
            pid="$(cat "$PID_FILE")"
            if [[ ! "$pid" =~ ^[1-9][0-9]*$ ]]; then
                echo "ERROR: Invalid PID in $PID_FILE: '$pid'" >&2
                exit 1
            fi
            if kill -0 "$pid" 2>/dev/null; then
                echo "Sending cooperative SIGINT to server supervisor PID $pid..."
                kill -INT "$pid" 2>/dev/null || true
                for _ in $(seq 1 30); do
                    kill -0 "$pid" 2>/dev/null || break
                    sleep 1
                done
                if kill -0 "$pid" 2>/dev/null; then
                    echo "Sending SIGTERM to PID $pid..."
                    kill -TERM "$pid" 2>/dev/null || true
                    for _ in $(seq 1 15); do
                        kill -0 "$pid" 2>/dev/null || break
                        sleep 1
                    done
                fi
                if kill -0 "$pid" 2>/dev/null; then
                    echo "ERROR: Server PID $pid did not terminate; keeping $PID_FILE" >&2
                    exit 1
                fi
            fi
            # Wait for port drain before removing PID file
            for _ in $(seq 1 20); do
                if ! curl -fsS --connect-timeout 1 --max-time 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
                    break
                fi
                sleep 1
            done
            if curl -fsS --connect-timeout 1 --max-time 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
                echo "ERROR: Endpoint http://$HOST:$PORT/health still responding; keeping $PID_FILE" >&2
                exit 1
            fi
            rm -f "$PID_FILE"
            echo "Server stopped."
        else
            echo "No PID file at $PID_FILE (server not running)."
        fi
        exit 0
        ;;
    rollback)
        "$0" stop
        VEGAJET_OP=0 exec "$0" start "$@"
        ;;
    start)
        [[ -x "$VENV_DIR/bin/vllm-gfx906" ]] || { echo "HOLD: not installed at $VENV_DIR. Run ./install.sh first." >&2; exit 1; }
        [[ "$HOST" == "127.0.0.1" || "$HOST" == "localhost" ]] || { echo "HOLD: refusing non-loopback bind $HOST" >&2; exit 1; }
        # Hard safety & clearance gate before any GPU-opening action
        "$VENV_DIR/bin/python" "$SCRIPT_DIR/scripts/preflight.py" \
            --model-dir "$MODEL_DIR" \
            --checkpoint "$CHECKPOINT" \
            --host "$HOST" \
            --port "$PORT" \
            --require-gpu-ready

        TP2_CARDS="${VEGAJET_TP2_CARDS:-$(resolve_tp2_pair)}"
        MODE="stock (VEGAJET_OP=0)"
        [[ "${VEGAJET_OP:-0}" == "1" ]] && MODE="vegajet-enabled (VEGAJET_OP=1)"
        EXPIRY="$("$VENV_DIR/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("gpu_clearance",{}).get("expiry_utc","unknown"))' "$CHECKPOINT")"

        echo "=== VegaJet vLLM Product Server ==="
        echo "  Endpoint : http://$HOST:$PORT/v1 (loopback only)"
        echo "  Model    : $MODEL_ALIAS ($MODEL_FILE)"
        echo "  Mode     : $MODE"
        echo "  TP=2 Pair: cards $TP2_CARDS"
        echo "  Expiry   : $EXPIRY"
        echo "  Stop cmd : $0 stop"

        mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")"
        export VEGAJET_OP="${VEGAJET_OP:-0}"
        # Preflight snapshot via GPUQ 2026.12.13.2
        /usr/local/bin/gpuq explain --cards "$TP2_CARDS" >/dev/null

        # Launch under canonical /usr/local/bin/gpuq (max-sec<=1800 for non-campaign) + rig_queue.sh
        WINDOW_SEC="${VEGAJET_WINDOW_SEC:-1800}"
        INNER_SEC="${VEGAJET_INNER_SEC:-1740}"
        WAIT_SEC="${VEGAJET_WAIT_SEC:-60}"
        echo "$$" > "$PID_FILE"
        trap 'rm -f "$PID_FILE"' EXIT
        /usr/local/bin/gpuq run --cards "$TP2_CARDS" --wait "$WAIT_SEC" --max-sec "$WINDOW_SEC" \
            --stop-on-disconnect --purpose "vegajet-vllm-plugin $MODE" -- \
            bash "$RIG_QUEUE" --cards "$TP2_CARDS" --timeout "$INNER_SEC" --label "vegajet-vllm" -- \
            bash -c '/usr/local/bin/gpuq verify >/dev/null && exec "$@"' -- \
            "$VENV_DIR/bin/vllm-gfx906" serve "$MODEL_FILE" \
            --host "$HOST" \
            --port "$PORT" \
            --served-model-name "$MODEL_ALIAS" \
            --tensor-parallel-size 2 \
            --max-model-len "$MAX_MODEL_LEN" \
            --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
            --max-num-seqs "$MAX_NUM_SEQS" \
            --gpu-memory-utilization "$GPU_MEM_UTIL" \
            --limit-mm-per-prompt '{"image": 0, "video": 0}' \
            "$@" 2>&1 | tee -a "$LOG_FILE"
        ;;
    *)
        echo "Unknown command: $cmd" >&2
        usage
        exit 2
        ;;
esac
