#!/bin/bash
# cool.sh COMMAND...   starts COMMAND only when every card memory is below 50 C; gives up after 40 s
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
for i in $(seq 20); do m=$(hot); [ -n "$m" ] && [ "$m" -lt 50 ] && { echo "start: hottest memory $m C"; exec "$@"; }; sleep 2; done
echo "not started: hottest memory ${m:-unknown} C after 40 s"; exit 6
