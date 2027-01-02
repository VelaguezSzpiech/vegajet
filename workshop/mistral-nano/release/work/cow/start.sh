#!/bin/bash
set -euo pipefail
gpuq verify
exec python3 -IB ../cow/sample.py "$1" "$2"
