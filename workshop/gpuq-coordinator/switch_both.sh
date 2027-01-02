#!/bin/bash
# Root. Hold new runs on the client side, wait until the queue is empty, install broker.py, restart,
# check guards and one small job, then let runs in again. Any failure after the switch restores the old
# version. A closed gate or a guard that is down ends the pause without a switch. No second attempt.
set -u; D=/usr/local/libexec/gpuq; P=/etc/gpuq-intake-pause; new=$D/next/broker.py; bak=$D/broker.py.bak-$(date +%Y%m%d-%H%M%S)
trap 'rm -f $P; echo "$(date +%T) pause ended"' EXIT
trap 'exit 4' INT TERM HUP
jobs(){ /usr/local/bin/gpuq status 2>/dev/null | /usr/bin/python3 -I -c 'import json,sys;print(len(json.load(sys.stdin)["jobs"]))' 2>/dev/null || echo unknown; }
managed(){ /usr/local/bin/gpuq status 2>/dev/null | grep -q '"mode": "managed"'; }
healthy(){ managed && systemctl is-active -q gpuq gpuq-safety vifted; }
restart_both(){ systemctl stop gpuq && systemctl restart gpuq-safety && systemctl start gpuq; }
settle(){ for i in $(seq 15); do healthy && sleep 3 && healthy && return 0; sleep 1; done; return 1; }
small(){ timeout 90 runuser -u user -- /usr/local/bin/gpuq run --cards any --wait 0 --max-sec 30 --purpose gpuq-switch-check --desc "Checks the queue after its update" -- /usr/local/bin/gpuq verify; }
/usr/bin/python3 -I -c "import ast;ast.parse(open('$new').read())" || exit 1
healthy || { echo "not healthy before the start: nothing changed"; exit 1; }
touch $P; echo "$(date +%T) pause started, $(jobs) jobs left"; end=$((SECONDS+5400))
until [ "$(jobs)" = 0 ] && sleep 3 && [ "$(jobs)" = 0 ]; do
  healthy || { sleep 3; healthy || { echo "gate closed or a guard is down: nothing changed"; exit 2; }; }
  [ $SECONDS -lt $end ] || { echo "not empty after 90 min: nothing changed"; exit 2; }; sleep 2; done
healthy || { echo "not healthy when empty: nothing changed"; exit 2; }
cp -p $D/broker.py $bak || exit 1
install -m 644 $new $D/broker.py && restart_both
if settle && small && healthy; then echo "$(date +%T) switched and checked, backup $bak"; exit 0; fi
echo "check failed: back to $bak"; install -m 644 $bak $D/broker.py; restart_both
settle && echo "old version is back" || echo "STILL NOT HEALTHY"; exit 3
