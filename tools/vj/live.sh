#!/bin/bash
# live.sh ENGINE [WAIT]: starts the installed server of ENGINE (qwen4 or hy41) through the queue, runs its own live test, stops it again. Changes nothing in the installed files.
set -u; k=${1:-}; W=${2:-3600}; H=$(dirname "$(readlink -f "$0")"); mkdir -p $H/runs/live; L=$H/runs/live/$k-$(date +%m%d-%H%M%S)
case $k in
  qwen4) port=8090; S=(vegajet-qwen4 --hours 1 --wait $W); T=(python3 -B /srv/dev/opt/vegajet-qwen4/current/live_test.py $port);;
  hy41)  port=8100; S=(vegajet-hy41 --hours 1 --wait $W); T=(python3 -B /srv/dev/opt/vegajet-hy41/current/cert.py $port chat);;
  *) sed -n 2p "$0"; exit 2;;
esac
curl -s -m 3 http://127.0.0.1:$port/v1/models >/dev/null && { echo "NOT NOW: a server already answers on port $port"; exit 75; }
setsid "${S[@]}" > $L.server.log 2>&1 < /dev/null & p=$!
stop() { kill -INT -- -$p 2>/dev/null; for i in $(seq 60); do kill -0 $p 2>/dev/null || return; sleep 1; done; echo "server did not stop within 60 s, asked again with TERM"; kill -TERM -- -$p; }
trap stop EXIT; trap 'exit 130' INT TERM
until grep -aq '^READY after\|READY ' $L.server.log; do kill -0 $p 2>/dev/null || { echo "FAIL: server ended before it was ready"; tail -8 $L.server.log; exit 1; }; sleep 2; done
timeout 900 "${T[@]}" 2>&1 | tee $L.test.log; rc=${PIPESTATUS[0]}; echo "test rc=$rc, logs $L.*"; exit $rc
