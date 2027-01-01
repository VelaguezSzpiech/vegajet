#!/bin/bash
# build.sh NAME   attend/NAME.hip -> split9/at/NAME.hsaco with the engine's recipe (modcheck.py FAST), registers and gates
set -euo pipefail; R=/srv/dev/projects/hy41-flash; W=/srv/dev-bulk/builds/hy41/split9; O=$W/at; N=$O/$1; T=/opt/rocm-6.4.1; S=$W/pw; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1
$R/light.sh timeout 170 $T/bin/hipcc --genco --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=fast -Wno-pass-failed -I$S -I$S/ops/kernels -mllvm -disable-machine-licm -o $N.bundle $R/split/work/latents/$1.hip
$T/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$N.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$N.hsaco; rm $N.bundle; sha256sum $N.hsaco
python3 $S/tools/vj_strict_gate.py --max-vgpr 84 $N.hsaco | cut -c1-120 | tail -8
