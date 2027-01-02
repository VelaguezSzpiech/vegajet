#!/bin/bash
# w.sh   ends dflow.sh (old pieces) once its 128-row run is through; the 64-row run is f64.sh
cd /srv/dev/projects/hy41-flash/split/work/prefill128
until grep -q "== real tool 64" dflow.log; do sleep 3; pgrep -f ./dflow.sh >/dev/null || exit; done
kill $(pgrep -f "bash ./dflow.sh"); for p in $(pgrep -f "dense/flow 42 64 1 0 42"); do kill $p; done; echo stopped >> dflow.log
