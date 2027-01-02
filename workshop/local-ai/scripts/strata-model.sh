#!/usr/bin/env bash
# One-command switch for the two Strata models on the MI50.
# Usage: strata-model.sh coder|ud-iq2xs|stop|status
set -u
ROOT=$HOME/local-ai
VENV=$HOME/src/strata-0.2.12/.venv/bin/python
PIDFILE=/tmp/strata-model.pid
LOGDIR=$ROOT/results
declare -A CFG=(
  [coder]=$ROOT/strata-coder.json
  [coder-262k]=$ROOT/strata-coder-262k.json
  [coder-kv32k]=$ROOT/strata-coder-kv32k.json
  [ud-iq2xs]=$ROOT/strata-ud-iq2xs.json
)
PORT=8080

stop_model() {
  if [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE")
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$pid" 2>/dev/null
    rm -f "$PIDFILE"
  fi
  sudo -n docker rm -f strata-serve >/dev/null 2>&1 || true
}

status_model() {
  if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "running pid=$(cat "$PIDFILE")"
    curl -sf "http://127.0.0.1:$PORT/v1/models" | head -c 400; echo
  else
    echo "stopped"
  fi
}

case "${1:-}" in
  coder|coder-262k|coder-kv32k|ud-iq2xs)
    model=$1
    cfg=${CFG[$model]}
    [ -f "$cfg" ] || { echo "missing config $cfg"; exit 1; }
    stop_model
    mkdir -p "$LOGDIR"
    cd $HOME/src/strata-0.2.12
    nohup "$VENV" -m serve.server --engine strata --config "$cfg" --port "$PORT" \
      > "$LOGDIR/strata-$model-serve.out" 2>&1 &
    echo $! > "$PIDFILE"
    for _ in $(seq 1 240); do
      curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { echo "started $model pid=$(cat "$PIDFILE")"; exit 0; }
      kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
      sleep 1
    done
    echo "FAILED to start $model"; tail -20 "$LOGDIR/strata-$model-serve.out"; exit 1
    ;;
  stop) stop_model; echo stopped ;;
  status) status_model ;;
  *) echo "usage: $0 coder|ud-iq2xs|stop|status"; exit 2 ;;
esac
