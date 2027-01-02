#!/bin/bash
# all.sh   everything in one simulation slot, shortest answers first
cd "$(dirname "$0")"; for k in 6 24 12 2; do timeout 300 python3 -B iso.py kv_a $k; timeout 300 python3 -B iso.py router $k; done > iso.log 2>&1
timeout 1200 python3 -B run.py router+rd+sh_gu > joined.log 2>&1; timeout 900 python3 -B run.py k_b > kb.log 2>&1; timeout 900 python3 -B heads.py > heads.log 2>&1; echo ALL-DONE
