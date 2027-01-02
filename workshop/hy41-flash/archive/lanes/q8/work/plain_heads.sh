#!/bin/bash
# Build just the two plain reference kernels. The full step module contains unrelated peer-access inline asm.
set -eu
D=/srv/dev-bulk/builds/hy41/q8/hs/plain_heads; mkdir -p "$D"
cd /srv/dev/projects/hy41-flash/q8/src
export TMPDIR=$D ROCM_PATH=/srv/dev/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
python3 -I - "$D/ref.hip" <<'PY'
import sys,pathlib
s=pathlib.Path('ops/kernels/vj_hy41_step.hip').read_text()
p=s[:s.index('// ------------------------------------------------------------------ dense products')]
for signature in ('KERNEL(1024) vj_hy41_absorb(', 'KERNEL(256) vj_hy41_values('):
    start=s.index(signature);p+=s[start:s.index('\n}',start)+3]
pathlib.Path(sys.argv[1]).write_text(p)
PY
hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off "$D/ref.hip" -o "$D/ref.bundle"
/opt/rocm-6.4.1/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/ref.bundle --output=$D/ref.hsaco
(cd $D; echo "$(sha256sum ref.hsaco|cut -d' ' -f1) $(stat -c%s ref.hsaco) ref.hsaco" > SHA256SUMS)
python3 -I tools/vj_strict_gate.py --max-vgpr 48 --src $D/ref.hip $D/ref.hsaco
