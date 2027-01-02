#!/usr/bin/env bash
# Offline reproduction of every claim in REPORT.md (CPU + compilers only; never touches /dev/kfd or the repo).
#   1. regenerate verify_trunk_crush.patch from tmp/pt (private git scratch tree of repo working files)
#   2. git apply --check against the live repo (read-only)
#   3. apply to a fresh overlay copy, build + run the CPU parity tests from it (C++17, as CMake does)
#   4. -fsyntax-only the touched host translation units with the build-gpu flags
#   5. compile the drop-in hsacos from the overlay with the manifest flags, strict gate, compare with hsaco/
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
R=/srv/dev-bulk/vj-ds41-swarm/repo
O=$S/tmp/overlay
cd "$S"

for f in ops/kernels/vj_ds41_verify_dense_v6.hpp ops/kernels/vj_ds41_verify_dense_v6.hip \
         ops/kernels/vj_ds41_verify_macro_chain6.hpp ops/kernels/vj_ds41_verify_macro_chain.hip \
         ops/kernels/vj_ds41_verify_woa_v4.hpp ops/kernels/vj_ds41_verify_woa_v4.hip ops/kernels/vj_ds41_verify_woa_v4.kernargs \
         tests/test_ds41_verify_dense_v6_cpu.cpp tests/test_ds41_verify_macro_chain6_cpu.cpp \
         tests/test_ds41_verify_woa_v4_cpu.cpp; do
    cp "src/$f" "tmp/pt/$f"
done
(cd tmp/pt && git add -A && git diff --cached --binary) > verify_trunk_crush.patch
echo "== git apply --check (repo)"; git -C "$R" apply --check "$S/verify_trunk_crush.patch"; echo OK

rm -rf "$O"; mkdir -p "$O"
rsync -a --exclude='/build*' --exclude=/.git "$R/" "$O/"
git -C "$O" apply "$S/verify_trunk_crush.patch" 2>/dev/null || (cd "$O" && patch -p1 -s < "$S/verify_trunk_crush.patch")

mkdir -p tmp/ob
for t in dense_v6 macro_chain6 woa_v4; do
    echo "== CPU test $t"
    g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -ffp-contract=off -I "$O" \
        "$O/tests/test_ds41_verify_${t}_cpu.cpp" -o "tmp/ob/t_$t" 2> "tmp/ob/w_$t.txt"
    if grep -E "warning|error" "tmp/ob/w_$t.txt" | grep -vE "vj_ds41_trunk_gemv_b.hip|vj_ds41_verify_dense_v5.hip|vj_ds41_verify_dense_v3.hip"; then
        echo "new warnings in staged files"; exit 1
    fi
    "tmp/ob/t_$t" | tee "logs/cpu_${t}_overlay.log" | tail -2
done

echo "== host syntax (build-gpu flags, C++17)"
for f in core/ds41_dispatch_hot.cpp core/vm_engine.cpp core/vm_ds41_dispatch.cpp; do
    c++ -DVEGAJET_BUILD_ROCM_PATH=\"/srv/dev/opt/therock-7.12\" -DVEGAJET_DEFAULT_HSACO_DIR=\"/x\" -DVEGAJET_VULKAN=0 \
        -DVJ_OFFLOAD_PTX=\"/x\" -I "$R/build-gpu/generated" -I "$O" -I "$O/include" -O0 -std=c++17 \
        -Wall -Wextra -Wpedantic -fopenmp -fsyntax-only "$O/$f" 2> "tmp/ob/syn_$(basename $f).txt" || { cat "tmp/ob/syn_$(basename $f).txt"; exit 1; }
    echo "OK $f ($(grep -c warning "tmp/ob/syn_$(basename $f).txt" || true) pre-existing warnings)"
done

echo "== hsaco from overlay (manifest flags) + strict gate"
mkdir -p tmp/ovh
"$S/../fast_lab/compile_hsaco.sh" "$O/ops/kernels/vj_ds41_verify_dense_v6.hip" tmp/ovh/vj_ds41_verify_dense_v6.hsaco \
    --max-vgpr 64 -- -mllvm -disable-machine-licm > logs/gate_overlay_dense_v6.log 2>&1
"$S/../fast_lab/compile_hsaco.sh" "$O/ops/kernels/vj_ds41_verify_macro_chain.hip" tmp/ovh/vj_ds41_verify_macro_chain.hsaco \
    --max-vgpr 48 > logs/gate_overlay_macro_chain.log 2>&1
"$S/../fast_lab/compile_hsaco.sh" "$O/ops/kernels/vj_ds41_verify_woa_v4.hip" tmp/ovh/vj_ds41_verify_woa_v4.hsaco \
    --max-vgpr 64 --kernarg-map "$O/ops/kernels/vj_ds41_verify_woa_v4.kernargs" > logs/gate_overlay_woa_v4.log 2>&1
grep -hE "^vj_.*(PASS|FAIL)" logs/gate_overlay_*.log
for h in vj_ds41_verify_dense_v6 vj_ds41_verify_macro_chain vj_ds41_verify_woa_v4; do
    cmp "tmp/ovh/$h.hsaco" "hsaco/$h.hsaco"; echo "identical $h.hsaco"
done
echo "== hsaco_gates.txt class limits (stream <= 48, tiled <= 64)"
python3 - "$O/ops/kernels/hsaco_gates.txt" logs/gate_overlay_*.log <<'PY'
import re, sys
cls = {}
for line in open(sys.argv[1]):
    f = line.split()
    if f and not f[0].startswith('#'): cls[f[0]] = (f[1], int(f[2]) if len(f) > 2 else None)
lim = {'stream': 48, 'tiled': 64}
bad = 0
for log in sys.argv[2:]:
    for line in open(log):
        m = re.match(r'^(vj_\w+)\s+(\d+)\s+\d+\s+\d+\s+\d+\s+\d+.*PASS', line)
        if not m or re.search(r"\d\.\d", line): continue  # skip the audit table (x4/wait column)
        k, v = m.group(1), int(m.group(2))
        c = cls.get(k)
        ok = c is not None and v <= (c[1] or lim[c[0]])
        bad += not ok
        print(f"{k:34s} vgpr={v:3d} class={c[0] if c else 'UNLISTED'} {'OK' if ok else 'FAIL'}")
sys.exit(1 if bad else 0)
PY
echo "== ALL CHECKS PASSED"
