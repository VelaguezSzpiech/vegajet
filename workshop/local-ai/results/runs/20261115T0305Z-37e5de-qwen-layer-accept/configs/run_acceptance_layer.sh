#!/usr/bin/env bash
# Acceptance rerun on the layer-split+MTP profile (fastest measured).
# omp_real_native.py calls start-native.sh; export the profile knobs here.
set -euo pipefail
export QWEN_SPLIT=layer QWEN_DEVICES=0,1 QWEN_MTP=1
exec python3 $HOME/code/castagna-qwen27b/omp_real_native.py "$1"
