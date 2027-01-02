#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
gpuq verify
python3 -IB bothwatch.py
