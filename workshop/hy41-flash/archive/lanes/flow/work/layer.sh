#!/bin/bash
# ../../light.sh bash layer.sh [kernel|emu|host|all]
set -euo pipefail
cd /srv/dev/projects/hy41-flash/flow/src
B=/srv/dev-bulk/builds/hy41/flow; export OUT=$B/layer TMPDIR=$B/layer
O=$OUT
mkdir -p $O/{mod,obj}
if [[ ${1:-all} == kernel || ${1:-all} == all ]]; then
 cp $B/mod/vj_kfd_base.hsaco $O/mod/
 HIPCC_COMPILE_FLAGS_APPEND='-mllvm -disable-machine-licm' KERNELS=vj_hy41_layer tools/hy41_build.sh gates kernels
 python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_layer.hip $O/mod/vj_hy41_layer.hsaco
 (cd $O/mod; awk '{print $1"  "$3}' SHA256SUMS|sha256sum -c -)
fi
F=(-std=c++20 -ffp-contract=off -O2 -I. -Iinclude -I/usr/include/libdrm -I$O/cmake/generated)
if [[ ${1:-all} == emu || ${1:-all} == all ]]; then
 g++ "${F[@]}" -DHY41_EMU -w -fsanitize=bounds -fno-sanitize-recover=all tools/hy41_layer.cpp $B/obj/gguf_reader.o -o $O/emu
 python3 -B tests/test_hy41_layer_bounds.py
 stdbuf -oL $O/emu
 nice -n19 ionice -c3 stdbuf -oL $O/emu /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001-of-00002.gguf
fi
if [[ ${1:-all} == host || ${1:-all} == all ]]; then
 for f in core/kfd_runtime core/hsaco_gate tools/hy41_layer; do g++ "${F[@]}" -DVJ_HY41_CODE_TEST -c $f.cpp -o $O/obj/${f##*/}.o; done
 g++ -o $O/probe $O/obj/{hy41_layer,hsaco_gate,kfd_runtime}.o $B/obj/{gguf_reader,hsaco_bundle,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
 $O/probe $O/mod --dry
 echo HOST-PASS
fi
