#!/bin/bash
# ../../light.sh bash wf.sh [kernel|emu|host|all]
# Builds Wait-Free Multi-Role kernels in a SEPARATE dir /srv/dev-bulk/builds/hy41/flow/wf
# (leaves /srv/dev-bulk/builds/hy41/flow/roles 100% untouched for roles3!).
set -euo pipefail
cd /srv/dev/projects/hy41-flash/flow/src
B=/srv/dev-bulk/builds/hy41/flow
O=$B/wf
RO=$B/roles
R=/srv/dev/opt/therock-7.12
GGUF=(/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001-of-00002.gguf)
mkdir -p $O/{mod,obj}
export OUT=$O TMPDIR=$O VEGAJET_ROCM_PATH=$R

compile_hsaco() {
    local out_name=$1 src=$2; shift 2
    $R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. "$@" -x hip "$src" -o "$O/$out_name.bundle"
    $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input="$O/$out_name.bundle" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$O/mod/$out_name.hsaco"
    rm -f "$O/$out_name.bundle"
}

if [[ ${1:-all} == kernel || ${1:-all} == all ]]; then
    # Copy frozen gated baseline + roles modules into $O/mod (read-only from $RO/mod)
    cp $RO/mod/*.hsaco $O/mod/
    compile_hsaco vj_hy41_wf ops/kernels/vj_hy41_wf.hip -mllvm -disable-machine-licm
    python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/vj_hy41_wf.hip $O/mod/vj_hy41_wf.hsaco
    python3 -B tests/check_hy41_roles_isa.py $O/mod/vj_hy41_wf.hsaco
    (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
    (cd $O/mod; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
fi

F=(-std=c++20 -ffp-contract=off -O2 -I. -Iinclude -I/usr/include/libdrm -I$RO/cmake/generated)
if [[ ${1:-all} == emu || ${1:-all} == all ]]; then
    g++ "${F[@]}" -DHY41_EMU -w -fsanitize=bounds -fno-sanitize-recover=all tests/test_hy41_wf.cpp $B/obj/gguf_reader.o -o $O/wf_emu
    nice -n19 ionice -c3 stdbuf -oL $O/wf_emu "${GGUF[0]}"
fi

if [[ ${1:-all} == host || ${1:-all} == all ]]; then
    for f in core/kfd_runtime core/hsaco_gate tools/hy41_wf_probe; do
        g++ "${F[@]}" -c $f.cpp -o $O/obj/${f##*/}.o
    done
    g++ -o $O/probe $O/obj/{hy41_wf_probe,hsaco_gate,kfd_runtime}.o $B/obj/{gguf_reader,hsaco_bundle,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
    $O/probe $O/mod $RO/layer30_real.bin --dry
    echo WF-HOST-PASS
fi
