#!/bin/bash
set -eu
export TMPDIR="$PWD/build"
base="$PWD/../../../cert-1229-1229/slots/serve/tag-host-a1/build"
mkdir -p build/generated
manifest=source/ops/kernels/hsaco_gates.txt
awk '1; $1=="vj_hy41_far_gather" {print "vj_hy41_far_pack_indep stream\nvj_hy41_far_gather_indep stream\nvj_hy41_far_store_indep stream\nvj_hy41_stripe_scan_indep stream\nvj_hy41_far_merge_indep stream"}' "$manifest" > build/hsaco_gates.txt
diff -u --label a/ops/kernels/hsaco_gates.txt --label b/ops/kernels/hsaco_gates.txt "$manifest" build/hsaco_gates.txt > build/manifest.patch || test $? = 1
awk '/^[a-zA-Z0-9_]+[ \t]+(stream|tiled)/ {printf "    {\"%s\", KernelClass::%s, %uu},\n", $1, $2=="stream"?"Stream":"Tiled",$3}' build/hsaco_gates.txt >build/generated/hsaco_gates.inc
cd source
flags=(-std=c++20 -I. -I../build/generated -I"$base/cmake/generated" -Iinclude -I/usr/include/libdrm -O1 -DHY41_WITH_PROMPT)
g++ "${flags[@]}" -c tools/hy41_engine.cpp -o ../build/engine.o
g++ "${flags[@]}" -c core/hsaco_gate.cpp -o ../build/hsaco_gate.o
g++ "${flags[@]}" -c tools/hy41_prompt.cpp -o ../build/prompt.o
g++ -o ../build/hy41_flash ../build/{engine,hsaco_gate,prompt}.o "$base"/obj/{grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
chmod 0400 ../build/hy41_flash
sha256sum ../build/hy41_flash
