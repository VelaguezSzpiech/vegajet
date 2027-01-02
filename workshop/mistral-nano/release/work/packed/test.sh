#!/bin/bash
set -euo pipefail
gpuq verify
export M5N_PRIVATE=$PWD/one M5N_MEASURE=${2:?}
exec python3 -IB measure.py "$1" "${3:-1}"
