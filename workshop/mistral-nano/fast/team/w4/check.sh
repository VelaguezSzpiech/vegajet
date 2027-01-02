#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/m5n-fast
B=/srv/dev-bulk/builds/m5n/fast
capture=/srv/dev-bulk/builds/m5n/release/work/diag/real10.bin
export TMPDIR="$PWD/tmp" VJ_ALLOW_GPU=0 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
export HOME="$TMPDIR" XDG_CACHE_HOME="$TMPDIR" HIP_PLATFORM=amd PYTHONDONTWRITEBYTECODE=1
export PATH="$VEGAJET_ROCM_PATH/bin:$VEGAJET_ROCM_PATH/lib/llvm/bin:/opt/rocm/llvm/bin:$PATH"
mkdir -p tmp obj/gate
build() {
    local rc=0
    "$@" || rc=$?
    sha256sum --quiet -c "$B/PROTECTED.sha256" || exit 1
    echo "PROTECTED PASS after $1 (build rc=$rc)"
    return "$rc"
}
flags=(-I. -I"$P" -I"$P/ops/kernels/m5n" -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -std=c++17 -O3)
hip=(hipcc --offload-arch=gfx906 -fuse-cuid=none "${flags[@]}")
src=ops/kernels/m5n/vj_m5n_draft_w4.hip
out=obj/long20_draft_w4
case ${1:-all} in
kernel|all)
    build "${hip[@]}" --genco -x hip "$src" -o "$out.hsaco"
    build clang-offload-bundler --type=o --unbundle --input="$out.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out.co"
    llvm-objdump -d --mcpu=gfx906 "$out.co" > "$out.isa"
    llvm-readelf --notes "$out.co" > "$out.notes"
    { echo 'cmake_minimum_required(VERSION 3.20)'; awk -v p="$P" '/^set\(VJ_GATE_MANIFEST/{on=1; sub(/\$\{CMAKE_CURRENT_SOURCE_DIR\}/,p)} on{print} /^file\(CONFIGURE OUTPUT .*hsaco_gates.inc/{exit}' "$P/CMakeLists.txt"; } > tmp/gates.cmake
    cmake -P tmp/gates.cmake
    build g++ -std=c++20 -O2 -I"$P" -I"$P/include" -Igenerated "$P/tools/hsaco_gate_main.cpp" "$P/core/hsaco_gate.cpp" "$P/core/grid_planner.cpp" -o obj/gate/vj_hsaco_gate
    cp "$B/gates/bin/vj_isa_scan" obj/gate/
    printf 'vj_m5n_draft_w4_m%d=40\n' 1 2 3 4 > obj/abi.txt
    python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 --no-atomics --src "$src" --kernarg-map obj/abi.txt --require-abi-set --gate-bin-dir obj/gate "$out.co"
    awk '/<vj_m5n_draft_w4_m[1-4]>:/{m++; next} /v_dot8_i32_i4/{count[m]++} END{if(m!=4)exit 1; for(i=1;i<=4;i++){print "M"i,"signed dot8:",count[i]; if(count[i]!=4+8*i)exit 1}}' "$out.isa"
    ;;
cpu|probe) ;;
*) exit 2 ;;
esac
if [[ ${1:-all} == cpu || ${1:-all} == all ]]; then
    build g++ -O2 -std=c++20 -I. -I"$P" -DCHECK_DRAFT_PLANES -Wall -Wextra -Wno-unknown-pragmas -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie tests/test_m5n_draft_w4.cpp -o obj/cpu
    obj/cpu "$capture"
fi
if [[ ${1:-all} == probe || ${1:-all} == all ]]; then
    build "${hip[@]}" tools/m5n/draft_w4_probe.hip -o obj/probe
    if [[ ${1:-all} == all ]]; then
        python3 -B - "$out.co" obj/probe <<'PY'
import sys
from pathlib import Path
co, probe = (Path(s).read_bytes() for s in sys.argv[1:])
if not co or probe.count(co) != 1:
    raise SystemExit('probe does not embed exactly one copy of strict-gated code object')
print('PASS strict-gated .co byte-identical inside probe')
PY
    fi
fi
