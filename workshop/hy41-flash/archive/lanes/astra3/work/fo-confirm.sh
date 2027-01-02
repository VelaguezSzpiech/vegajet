#!/bin/bash
set -eu
export HY_BUILDS=/srv/dev-bulk/builds/hy41 HY_GGUF_DIR=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs OPENBLAS_NUM_THREADS=1
for FO_LAYER in 17 36; do
 export FO_LAYER
 for arm in fbase "$@"; do echo "$arm layer $FO_LAYER"; python3 -B ../src/tools/hy41_climb_fo.py "$arm"; done
done
