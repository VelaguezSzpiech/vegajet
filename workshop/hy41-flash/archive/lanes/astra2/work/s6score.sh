#!/bin/bash
set -eu
v=$1; shift
B=/srv/dev-bulk/builds/hy41/astra2; D=$B/../draft2; root=$B/d6476e8ccf61
exec python3 -B ../src/tools/hy41_sparse_shift.py --model /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001*.gguf --sim /srv/dev/projects/irongate/sim --modules "$D/eng24/mod" --dump "$D/trips/dump.txt" --candidate "$B/s6/$v/in16.hsaco" --live "$root/live.json" --output "$root/s6/$v" "$@"
