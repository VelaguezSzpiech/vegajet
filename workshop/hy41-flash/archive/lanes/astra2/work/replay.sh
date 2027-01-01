#!/bin/bash
set -eu
cd "$(dirname "$0")"
b=/srv/dev-bulk/builds/hy41/astra2
d=$b/../draft2
exec python3 -B ../src/tools/hy41_chain_score.py --sim /srv/dev/projects/irongate/sim --root "${ROOT:-$b/d6476e8ccf61}" --dump "$d/trips/dump.txt" --modules "$d/eng18/mod" --model /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001*.gguf "$@"
