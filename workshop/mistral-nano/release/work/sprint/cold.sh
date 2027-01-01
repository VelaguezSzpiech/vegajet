#!/bin/bash
set -euo pipefail
gpuq verify
export M5N_PRIVATE=$PWD/../packed/one M5N_MEASURE=cold COLD_START=$2
exec python3 -IB sample.py "$1" 1
