#!/bin/bash
# build.sh NAME [MODDIR]  build engine tool iq_prefill_decode from onelayer/src into onelayer/work/b/NAME (-j2, nice 19)
set -e
P=/srv/dev/projects/ds41-iq1m
W=$P/onelayer/work
S=$P/onelayer/src
D=$W/b/$1
O=$W/obj
GB=$W/gbuild
mkdir -p "$D" "$O" "$W/tmp"
export TMPDIR="$W/tmp"
table="$GB/generated/hsaco_gates.inc"
if [[ ! -s "$table" || "$S/ops/kernels/hsaco_gates.txt" -nt "$table" || ! -x "$GB/vj_hsaco_gate" ]]; then
    nice -n19 cmake -S "$S" -B "$GB" -DVEGAJET_CPU_ONLY=ON >"$W/gate.log" 2>&1
    nice -n19 cmake --build "$GB" -j2 --target vj_hsaco_gate >>"$W/gate.log" 2>&1
    test -s "$table"
fi
I="-I $GB/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
{ for f in $F; do echo "$S/core/$f.cpp"; done; echo "$S/tools/iq_prefill_decode.cpp"; } | xargs -P 2 -I{} sh -c '
  n=$(basename {} .cpp); o="'"$O"'/$n.o"
  if [ -f "$o" ] && [ -f "'"$O"'/$n.d" ] && ! sed "s/^[^:]*://;s/\\\\$//" "'"$O"'/$n.d" | tr " " "\n" | grep . | while read x; do [ "$x" -nt "$o" ] && echo n; done | grep -q n; then exit 0; fi
  nice -n19 g++ -std=c++17 -O3 -DNDEBUG -fopenmp -MMD -MF "'"$O"'/$n.d" '"$I"' -c {} -o "$o.t" 2>"'"$O"'/$n.err" && mv "$o.t" "$o" || { echo "FAIL {}"; grep -m8 error "'"$O"'/$n.err"; exit 255; }'
mkdir -p "$D/obj"
cp -p "$O/hsaco_gate.o" "$D/obj/hsaco_gate.o"
nice -n19 g++ -o "$D/iq" "$O"/*.o -fopenmp -lpthread -ldl
[ -n "$2" ] && ln -sfn "$2" "$D/mod"
git -C "$S" rev-parse HEAD > "$D/commit"
git -C "$S" diff > "$D/diff"
echo "built $1 -> $D/iq"
