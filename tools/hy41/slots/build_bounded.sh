#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Produce a private CPU build only. No deployment, launchers or job submission.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
host="$here/.."
pack=$(realpath "${VEGAJET_HY41_PIN:?select the installed pinned pack}")
heavy=${HY41_PROJECT:-${DEV_PROJECTS:?}/hy41-flash}/heavy.sh
test -x "$heavy"
out=$(realpath -m "${1:?supply a fresh output directory}")
mkdir -- "$out"
cd "$out"
export TMPDIR="$out"
sha256sum "$here"/{native-batch.patch,raw-bounded.patch,bounded.hpp,native_batch.hpp,native_state.hpp,native_run.inc,pages.hpp,packed_rows.hpp,capacity.hpp,build_bounded.sh} \
    "$host"/{patch_heat.py,heat_frame.hpp,compile_host.sh,determinism/raw.patch,determinism/pinned.sha256} > inputs.sha256
(
    cd "$pack"
    printf '%s  %s\n' f8b3fe9d2d4009708160c2f68f821644d76fe0bbe7ed38d3d3e0838234c1a5d4 live.sha256 \
        024cdd7cf494505e3a3a7621719b065ce05e6ec3f9580b65ba73ac5cae6e546d source.tgz | sha256sum -c -
    sha256sum --quiet -c live.sha256
)
mkdir source
cd source
tar -xzf "$pack/source.tgz"
sha256sum --quiet -c "$host/determinism/pinned.sha256"
patch --batch --forward --fuzz=0 -p1 < "$host/determinism/raw.patch"
python3 -B "$host/patch_heat.py"
cmp core/heat_frame.hpp "$host/heat_frame.hpp"
sha256sum core/{heat_frame,hy41_serve}.hpp tools/{hy41_determinism.hpp,hy41_prompt.cpp,hy41_prompt.hpp} > ../guard.sha256
for f in tools/hy41_engine.cpp tools/hy41_engine_rows.inc core/hy41_rows_step.hpp; do
    mkdir -p "../before/$(dirname "$f")"
    cp "$f" "../before/$f"
done
patch --batch --forward --fuzz=0 -p1 < "$here/native-batch.patch"
patch --batch --forward --fuzz=0 -p1 < "$here/raw-bounded.patch"
# Reverse the optional patch in an isolated mirror to verify the complete
# pre-existing heat and raw diagnostic instrumentation is still represented.
mkdir -p ../reverse/{tools,core}
cp tools/{hy41_engine.cpp,hy41_engine_rows.inc} ../reverse/tools/
cp core/hy41_rows_step.hpp ../reverse/core/
patch -d ../reverse --batch --reverse --fuzz=0 -p1 < "$here/raw-bounded.patch"
patch -d ../reverse --batch --reverse --fuzz=0 -p1 < "$here/native-batch.patch"
diff -r ../before ../reverse
sha256sum -c ../guard.sha256
mkdir -p tools/hy41/slots
cp "$here"/{bounded.hpp,native_batch.hpp,native_state.hpp,native_run.inc,pages.hpp,packed_rows.hpp,capacity.hpp} tools/hy41/slots/
sha256sum tools/{hy41_engine.cpp,hy41_engine_rows.inc} core/hy41_rows_step.hpp tools/hy41/slots/* > ../candidate.sha256
"$heavy" bash "$host/compile_host.sh" "$out/build"
sha256sum -c ../guard.sha256
sha256sum -c ../candidate.sha256
cd "$out"
sha256sum -c inputs.sha256
sha256sum build/hy41_flash "$pack"/{live.sha256,source.tgz,arm.txt,k-*.txt,one-base.txt,models.size,mod/*.hsaco,pmod/*.hsaco} > runtime.sha256
sha256sum --quiet -c runtime.sha256
head -1 runtime.sha256
sha256sum runtime.sha256
echo 'CPU build only. The experimental host has no launcher or deployment approval.'
