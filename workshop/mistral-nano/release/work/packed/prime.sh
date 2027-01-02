#!/bin/bash
set -euo pipefail
gpuq verify
export M5N_PRIVATE=$PWD M5N_PRIME_UNTIL=$(($(date +%s)+267))
exec python3 -IB sample.py "$1" 1
