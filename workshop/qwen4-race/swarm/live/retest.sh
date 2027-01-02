#!/bin/bash
# retest.sh: live server speeds over HTTP on a staging port (one gpuq job).
D=$(dirname "$(readlink -f "$0")"); R=/srv/dev/opt/vegajet-qwen4/current; L=$D/log/retest; mkdir -p $L; gpuq verify >/dev/null || exit 9
temps() { while :; do echo "$(cut -d" " -f1 $HOME/local-ai/run/vrmem1) $(cat /sys/bus/pci/drivers/amdgpu/0000:*/hwmon/*/temp2_input | sort -n | tail -1)"; sleep 1; done; }
$R/serve.sh 8190 30 122880 high > $L/server.log 2>&1 & SP=$!
for i in $(seq 600); do curl -sf -m 2 http://127.0.0.1:8190/health >/dev/null && break; kill -0 $SP || { tail -5 $L/server.log; exit 1; }; sleep 0.5; done
temps > $L/temps & TP=$!; sleep 0
timeout 1200 python3 $D/check.py 8190 exact 16,30
kill $TP; kill -INT $SP; wait $SP
