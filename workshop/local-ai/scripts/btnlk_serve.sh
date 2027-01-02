#!/usr/bin/env bash
# Bottleneck-table (d476e7) Strata serve control for configs that scripts/strata-model.sh
# does not know: start|stop|status <config.json>.
# Same launch path as scripts/strata-model.sh (serve.server --engine strata), separate pidfile.
set -u
ROOT=$HOME/local-ai
VENV=$HOME/src/strata-0.2.12/.venv/bin/python
REPO=$HOME/src/strata-0.2.12
PIDFILE=/tmp/btnlk-serve.pid
PORT=8080

stop_server() {
  if [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE")
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$pid" 2>/dev/null
    rm -f "$PIDFILE"
  fi
  sudo -n docker rm -f strata-serve >/dev/null 2>&1 || true
}

case "${1:-}" in
  start)
    cfg=$(readlink -f "${2:?config json}")
    [ -f "$cfg" ] || { echo "missing config $cfg"; exit 1; }
    stop_server
    cd "$REPO"
    nohup "$VENV" -m serve.server --engine strata --config "$cfg" --port "$PORT" \
      > "${cfg%.json}.serve.out" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 300); do
      curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { echo "started $cfg pid=$(cat "$PIDFILE")"; exit 0; }
      kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
      sleep 1
    done
    echo "FAILED to start $cfg"; tail -25 "${cfg%.json}.serve.out"; exit 1
    ;;
  stop) stop_server; echo stopped ;;
  status) curl -sf "http://127.0.0.1:$PORT/v1/models" | head -c 300; echo ;;
  *) echo "usage: $0 start|stop|status <config.json>"; exit 2 ;;
esac
