#!/bin/bash
# Build prefill_2500_turbo.patch against the live repo WITHOUT touching it: pristine copies of the touched files
# go into a scratch git repo, the W76 versions are overlaid, and git diff emits the patch.
set -euo pipefail
cd "$(dirname "$0")"
R=$(cd ../repo && pwd)
MOD="core/ds41_prefill_trunk.hpp core/vm_engine.cpp core/kfd_runtime.cpp cmake/hsaco_manifest.cmake"
NEW="ops/kernels/vj_prefill_turbo.hip tests/test_w76_prefill_turbo_cpu.cpp tests/test_w76_prefill_turbo_cpu.sh
     tests/vjt_emu.hpp tests/w76_orig_kernels.cpp"
X=tmp/patchgen
rm -rf $X && mkdir -p $X
for f in $MOD; do
  mkdir -p $X/$(dirname $f); cp $R/$f $X/$f
  # the staged work/ copy must have been made from exactly this repo file
  cmp -s base/$f $R/$f || { echo "BASE DRIFT: $f changed in the repo since work/ was forked"; exit 3; }
done
for f in $NEW; do test ! -e $R/$f || { echo "EXISTS in repo: $f"; exit 3; }; done
git -C $X init -q && git -C $X add -A && git -C $X -c user.name=w76 -c user.email=w76@localhost commit -qm base
for f in $MOD; do cp work/$f $X/$f; done
for f in $NEW; do mkdir -p $X/$(dirname $f); cp -p $f $X/$f; done
git -C $X add -A
git -C $X diff --cached --stat
git -C $X diff --cached --no-color > prefill_2500_turbo.patch
git -C $R apply --check -v "$PWD/prefill_2500_turbo.patch" 2>&1 | tail -12
echo "APPLY-CHECK rc=${PIPESTATUS[0]}"
