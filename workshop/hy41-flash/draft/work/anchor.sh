#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft
../../light.sh g++ -O2 -std=c++20 -DHY41_EMU -I. tests/test_hy41_draft_anchor.cpp -o $b/anchor
../../light.sh bash -o pipefail -c 'OPENBLAS_NUM_THREADS=1 nice -n19 ionice -c3 python3 -B tools/hy41_draft_anchor.py /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001-of*.gguf /srv/dev-bulk/builds/hy41/ref/golden/exact/{en,de,code}.hyg | /srv/dev-bulk/builds/hy41/draft/anchor'
