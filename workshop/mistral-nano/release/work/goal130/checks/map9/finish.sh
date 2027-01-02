#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
grep -q -E '^cards released .*0 errors$' ../../map9.log
sha256sum ../../map9.log ../../map9.jsonl >logs.sha256
python3 -IB wave.py >wave.log
python3 -IB path.py map9 >path.log
python3 -IB economics.py >economics.log
python3 -IB recall.py >recall.log
python3 -IB tail.py >tail.log
rg '^rounds|^[0-9]+ 28|^replays \((143479|8183)|^PASS|^roster switches' wave.log
cat recall.log
tail -1 path.log
sha256sum -c logs.sha256
