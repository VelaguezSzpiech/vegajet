#!/bin/bash
set -euo pipefail
gpuq verify
export NANO_SELECT=$PWD/choices M5N_PRIVATE=$PWD/../packed/one M5N_MEASURE=shapes
exec python3 -IB monitorbank.py "$1" 1
