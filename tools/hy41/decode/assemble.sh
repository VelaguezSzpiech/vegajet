#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Produce independent and combined trial hosts. No commands opening KFD here.
set -euo pipefail
out=$1
arm=$2
case "$arm" in D01|D02|D01_D02) ;; *) echo "unknown HY arm"; exit 2;; esac
[[ "$out" == /srv/dev-bulk/builds/hy41/* && ! -e "$out" ]] || exit 3
here=$(cd "$(dirname "$0")" && pwd)
pin=$(realpath "$VEGAJET_HY41_PIN")
mkdir -m 700 "$out"
cd "$out"
export TMPDIR=$PWD
mkdir src
cat > inputs.sha256 <<EOF
024cdd7cf494505e3a3a7621719b065ce05e6ec3f9580b65ba73ac5cae6e546d  $pin/source.tgz
01bc0a7c938f5a677cfc9c3013a2a1c91c2006a81c2d404e0aea3984e339e6b7  $here/../determinism/raw.patch
f437936f458a85d2a969d48c30702f71fad25cae5cba9bee21190707dc79c6e5  $here/D01-copy-index.patch
fa99f65f45c01f41229f38a694c2c47ad62eafe6dcd2c06319007d7d96d87f2c  $here/D02-deep-screen.patch
3a161753b82822401dc64d218bb7a3f5688ab06eafef6dee78f28cf71f53807e  $here/module/opt-in.patch
af252c76b456d1fb698de8b345866356ee57b13632375996a8894f9e2e53ab0e  $here/../heat_frame.hpp
36cccc3c9fc3ce2d78881dcb9db0d3a80a8ca8112fc9a0b532b72323a2ef6253  $here/../guarded.py
e78e57ddf55a938f92252a29a3c81f0ada6861b11846db258bbca87cbf796b75  $here/../thermal/pulse.py
03c7471f6d2758e73cb257be17f36d8674487b710ec8900729598ec62887ba84  $here/../thermal/dispatch.hpp
EOF
sha256sum "$here"/../{compile_host.sh,patch_heat.py} "$here/assemble.sh" >>inputs.sha256
if [[ $arm == *D02* ]]; then
    echo "e2d41201f29f20fb53fb5cb765c428e232e6bcd47442523e3977e2f81cb49778  $HY41_D02_MODULE" >>inputs.sha256
fi
sha256sum -c --quiet inputs.sha256
tar xzf "$pin/source.tgz" -C src
cd src
apply_exact() { patch --batch --forward --fuzz=0 -p1 < "$1"; }
apply_exact "$here/../determinism/raw.patch"
python3 -B "$here/../patch_heat.py"
python3 -B "$here/../thermal/pulse.py" "$PWD" ../guarded.py
cat > ../thermal.sha256 <<'EOF'
5bac775d4ea0e0e1d6b50076aac35edcf42a9a7a2f3298f698ea427cbfeb5062  core/heat_frame.hpp
cd433de4debedffadca5293673b1b2bc9bb0a147b315c630d56378ad7a223798  ../guarded.py
EOF
sha256sum core/hy41_serve.hpp tools/hy41_prompt.cpp >> ../thermal.sha256
sha256sum tools/{hy41_engine.cpp,hy41_engine_rows.inc} core/{hy41_copy_draft,hy41_rows_step,hy41_rows_patch,hy41_far_step,hy41_attn_layout}.hpp ops/kernels/hsaco_gates.txt > ../restore.sha256
if [[ $arm == *D01* ]]; then apply_exact "$here/D01-copy-index.patch"; fi
if [[ $arm == *D02* ]]; then
    apply_exact "$here/D02-deep-screen.patch"
    apply_exact "$here/module/opt-in.patch"
    cp "$HY41_D02_MODULE" ../vj_hy41_d02.hsaco
fi
sha256sum -c --quiet ../thermal.sha256
# Verify exact rollback in a separate tree before any link step.
mkdir ../undo
cp -r core ops tests tools ../undo/
(
 cd ../undo
 reverse_exact() { patch -R --batch --fuzz=0 -p1 < "$1"; }
 if [[ $arm == *D02* ]]; then
    reverse_exact "$here/module/opt-in.patch"
    reverse_exact "$here/D02-deep-screen.patch"
 fi
 if [[ $arm == *D01* ]]; then reverse_exact "$here/D01-copy-index.patch"; fi
 sha256sum -c --quiet ../restore.sha256
 sha256sum -c --quiet ../thermal.sha256
)
bash "$here/../compile_host.sh" "$out/build"
cd "$out"
printf '%s\n' "$arm" > candidate
sha256sum -c --quiet inputs.sha256
sha256sum build/hy41_flash candidate inputs.sha256 guarded.py thermal.sha256 > output.sha256
if [[ $arm == *D02* ]]; then sha256sum vj_hy41_d02.hsaco >> output.sha256; fi
echo "PASS $arm host with exact inverse patch. No hardware evidence."
