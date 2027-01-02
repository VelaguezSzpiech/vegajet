#!/bin/bash
# Staging wrapper: run the CPU parity test against the live repo's original kernels (read-only).
set -euo pipefail
cd "$(dirname "$0")"
VJ_REPO=../repo OUT=$PWD/tmp/w76 exec tests/test_w76_prefill_turbo_cpu.sh
