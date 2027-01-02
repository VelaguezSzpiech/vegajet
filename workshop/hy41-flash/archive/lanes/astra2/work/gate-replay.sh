#!/bin/bash
set -eu
cd "$(dirname "$0")"
d=/srv/dev-bulk/builds/hy41/draft2; b=${ROOT:-/srv/dev-bulk/builds/hy41/astra2/d6476e8ccf61}
exec python3 -B ../src/tools/hy41_gate_score.py --sim /srv/dev/projects/irongate/sim --dump "$d/trips/dump.txt" --modules "$d/eng24/mod" --reference "$b/base/results.json" --model /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001*.gguf "$@"
