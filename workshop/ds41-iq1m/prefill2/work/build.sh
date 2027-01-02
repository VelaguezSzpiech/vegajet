#!/bin/bash
set -e
N=${1:?name}
R=/srv/dev/projects/ds41-iq1m/prefill2
S=$R/src
W=$R/work
D=$W/b/$N
GB=$W/gbuild
O=$W/obj
mkdir -p "$D/obj" "$O" "$W/bin" "$W/tmp"
export TMPDIR=$W/tmp

# Always regenerate hsaco_gates.inc when hsaco_gates.txt is newer (UPDATE 95)
table=$GB/generated/hsaco_gates.inc
if [[ ! -s $table || $S/ops/kernels/hsaco_gates.txt -nt $table || ! -x $W/bin/vj_hsaco_gate ]]; then
    nice -n19 cmake -S "$S" -B "$GB" -DVEGAJET_CPU_ONLY=ON >"$W/gate.log" 2>&1
    nice -n19 cmake --build "$GB" -j2 --target vj_hsaco_gate vj_isa_scan >>"$W/gate.log" 2>&1
    cp -p "$GB/vj_hsaco_gate" "$W/bin/vj_hsaco_gate"
    cp -p "$GB/vj_isa_scan" "$W/bin/vj_isa_scan"
    test -s "$table"
fi

if [[ "${SKIP_MODS:-0}" != "1" ]]; then
    python3 -I "$W/buildmod.py" "$D/mod" "$W/bin/vj_hsaco_gate"
elif [[ -n "${USE_MODS:-}" ]]; then
    ln -sfn "$USE_MODS" "$D/mod"
fi

I="-I $GB/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner"
{ for f in $F; do echo "$S/core/$f.cpp"; done; echo "$S/tools/iq_tile_prefill.cpp"; } | xargs -P 2 -I{} sh -c '
n=$(basename {} .cpp); o="'$O'"/$n.o
if [ -f "$o" ] && [ -f "'$O'"/$n.d ] && ! sed "s/^[^:]*://;s/\\\\$//" "'$O'"/$n.d | tr " " "\n" | grep . | while read x; do [ "$x" -nt "$o" ] && echo n; done | grep -q n; then exit 0; fi
nice -n19 g++ -std=c++17 -O3 -DNDEBUG -fopenmp -MMD -MF "'$O'"/$n.d '"$I"' -c {} -o "$o.t" 2>"'$O'"/$n.err && mv "$o.t" "$o" || { echo FAIL {}; grep -m5 error "'$O'"/$n.err; exit 255; }'

cp -p "$O/hsaco_gate.o" "$D/obj/hsaco_gate.o"
nice -n19 g++ -o "$D/iq_tile_prefill" "$O"/*.o -fopenmp -lpthread -ldl
git -C "$S" rev-parse HEAD > "$D/commit"
echo "built $D/iq_tile_prefill $D/mod"
