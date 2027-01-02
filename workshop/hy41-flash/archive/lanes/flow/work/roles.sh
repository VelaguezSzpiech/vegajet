#!/bin/bash
# ../../light.sh bash roles.sh [kernel|emu|extract|host|all]
set -euo pipefail
cd /srv/dev/projects/hy41-flash/flow/src
B=/srv/dev-bulk/builds/hy41/flow
O=$B/roles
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
    cp $B/mod/vj_kfd_base.hsaco $O/mod/
    compile_hsaco vj_hy41_roles ops/kernels/vj_hy41_roles.hip -mllvm -disable-machine-licm
    python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/vj_hy41_roles.hip $O/mod/vj_hy41_roles.hsaco
    python3 -B tests/check_hy41_roles_isa.py $O/mod/vj_hy41_roles.hsaco
    # Fast 13-launch baseline modules for alternating comparison in the same load
    compile_hsaco vj_hy41_step ops/kernels/vj_hy41_step.hip
    compile_hsaco vj_hy41_q8_row1_nb8 ops/kernels/vj_hy41_q8_row1.hip -DVJ_HY_NB=8 -DVJ_HY_NAME=vj_hy41_q8_row1_nb8
    compile_hsaco vj_hy41_q8_row1_nb12 ops/kernels/vj_hy41_q8_row1.hip -DVJ_HY_NB=12 -DVJ_HY_NAME=vj_hy41_q8_row1_nb12
    compile_hsaco vj_hy41_q8_row1_nb24 ops/kernels/vj_hy41_q8_row1.hip -DVJ_HY_NB=24 -DVJ_HY_NAME=vj_hy41_q8_row1_nb24
    compile_hsaco vj_hy41_site ops/kernels/vj_hy41_site.hip
    compile_hsaco vj_hy41_ffn_in ops/kernels/vj_hy41_ffn_in.hip -DVJ_HY_VGPR=48
    compile_hsaco vj_hy41_ffn_out ops/kernels/vj_hy41_ffn_out.hip
    compile_hsaco vj_hy41_gu_row1_iq4xs ops/kernels/vj_hy41_exp_row1.hip -DVJ_HY_FMT=23 -DVJ_HY_DOWN=0 -DVJ_HY_AHEAD=1 -DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_gu_row1_iq4xs
    compile_hsaco vj_hy41_down_row1_iq4xs ops/kernels/vj_hy41_exp_row1.hip -DVJ_HY_FMT=23 -DVJ_HY_DOWN=1 -DVJ_HY_AHEAD=1 -DVJ_HY_VGPR=48 -DVJ_HY_NAME=vj_hy41_down_row1_iq4xs
    for k in vj_hy41_q8_row1_nb8 vj_hy41_q8_row1_nb12 vj_hy41_q8_row1_nb24 vj_hy41_site vj_hy41_ffn_in vj_hy41_ffn_out vj_hy41_gu_row1_iq4xs vj_hy41_down_row1_iq4xs; do
        python3 -B tools/vj_strict_gate.py --max-vgpr 64 $O/mod/$k.hsaco
    done
    (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
    (cd $O/mod; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
    cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
fi

F=(-std=c++20 -ffp-contract=off -O2 -I. -Iinclude -I/usr/include/libdrm -I$O/cmake/generated)
if [[ ${1:-all} == emu || ${1:-all} == all ]]; then
    g++ "${F[@]}" -DHY41_EMU -w -fsanitize=bounds -fno-sanitize-recover=all tools/hy41_roles.cpp $B/obj/gguf_reader.o -o $O/emu
    stdbuf -oL $O/emu
    nice -n19 ionice -c3 stdbuf -oL $O/emu "${GGUF[0]}"
fi

if [[ ${1:-all} == extract || ${1:-all} == all ]]; then
    if [[ ! -s $O/layer30_real.bin ]]; then
        [[ -x $O/emu ]] || g++ "${F[@]}" -DHY41_EMU -w tools/hy41_roles.cpp $B/obj/gguf_reader.o -o $O/emu
        nice -n19 ionice -c3 stdbuf -oL $O/emu --extract "${GGUF[0]}" $O/layer30_real.bin
    fi
fi

if [[ ${1:-all} == host || ${1:-all} == all ]]; then
    for f in core/kfd_runtime core/hsaco_gate tools/hy41_roles; do
        g++ "${F[@]}" -c $f.cpp -o $O/obj/${f##*/}.o
    done
    g++ -o $O/probe $O/obj/{hy41_roles,hsaco_gate,kfd_runtime}.o $B/obj/{gguf_reader,hsaco_bundle,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
    $O/probe $O/mod $O/layer30_real.bin --dry
    g++ "${F[@]}" tests/test_hy41_roles_sched.cpp -lpthread -o $O/sched
    read -r VA SA LA VB SB LB < <(python3 -c '
import subprocess, re
txt = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readelf", "--notes", "'"$O/mod/vj_hy41_roles.hsaco"'"], text=True)
info = {}
cur = {}
for l in txt.splitlines():
    if ".group_segment_fixed_size:" in l: cur["lds"] = int(l.split(":")[1])
    elif ".sgpr_count:" in l: cur["sgpr"] = int(l.split(":")[1])
    elif ".vgpr_count:" in l: cur["vgpr"] = int(l.split(":")[1])
    elif ".name:" in l: cur["name"] = l.split(":")[1].strip()
    if {"name","vgpr","sgpr","lds"} <= cur.keys():
        info[cur["name"]] = (cur["vgpr"], cur["sgpr"], cur["lds"])
        cur = {}
a, b = info["vj_hy41_roles_a"], info["vj_hy41_roles_b"]
print(a[0], a[1], a[2], b[0], b[1], b[2])
')
    $O/sched "$VA" "$SA" "$LA" "$VB" "$SB" "$LB"
    echo HOST-PASS
fi
