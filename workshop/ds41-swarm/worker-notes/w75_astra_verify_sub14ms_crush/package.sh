#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
root=$PWD
files=(CMakeLists.txt cmake/hsaco_manifest.cmake core/{vm_engine.cpp,ds41_dispatch_hot.cpp,ds41_dispatch_hot.hpp} ops/kernels/{vj_ds41_verify_ar_post_v5.hip,vj_ds41_verify_ar_post_v5.hpp,hsaco_gates.txt})
new=(core/ds41_verify_compact.hpp ops/kernels/vj_ds41_verify_compact.{hip,hpp,kernargs} tests/test_ds41_verify_compact_cpu.cpp)
mkdir -p tmp/delta tmp/check
for f in "${files[@]}"; do
 mkdir -p tmp/delta/$(dirname "$f") tmp/check/$(dirname "$f")
 cp "orig/$f" "tmp/delta/$f"
 cp "../repo/$f" "tmp/check/$f"
done
cd tmp/delta
git init -q
git add "${files[@]}"
for f in "${files[@]}" "${new[@]}";do mkdir -p "$(dirname "$f")"; cp "$root/snapshot/$f" "$f";done
git add -N "${new[@]}"
git diff --check
git diff --stat
git diff >"$root/verify_sub14ms.patch"
cd ../check
git apply --check "$root/verify_sub14ms.patch"
patch -p1 --dry-run <"$root/verify_sub14ms.patch"
cd "$root"
sha256sum verify_sub14ms.patch
