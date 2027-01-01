#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/draft/src
b=/srv/dev-bulk/builds/hy41/draft
/srv/ai/toolchains/therock-7.12/lib/llvm/bin/clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$b/$1.hsaco --output=$b/$1.elf
python3 -B tools/vj_strict_gate.py --skip-manifest --gate-bin-dir /srv/dev-bulk/builds/vj-native15-cont-1212/parent/build-gpu --max-vgpr 64 --src ops/kernels/vj_hy41_draft_$1.hip $b/$1.elf
