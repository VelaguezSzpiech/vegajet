#!/bin/bash
# build.sh NAME [MODDIR]  engine tool from clctx/src into clctx/work/b/NAME (-j2, objects cached); MODDIR = kernel folder to use, default: build it
set -e; P=/srv/dev/projects/ds41-iq1m; W=$P/astra3/work; S=${S:-$P/astra3/src}; D=$W/b/$1; O=${O:-$W/obj}; mkdir -p $D $O; export TMPDIR=$W/tmp
GB=$W/grows
table=$GB/generated/hsaco_gates.inc
if [[ ! -s $table || $S/ops/kernels/hsaco_gates.txt -nt $table ]]; then
    nice cmake -S "$S" -B "$GB" -DVEGAJET_CPU_ONLY=ON >"$W/gate.log" 2>&1
    nice cmake --build "$GB" -j2 --target vj_hsaco_gate >>"$W/gate.log" 2>&1
    test -s "$table"
fi
I="-I $GB/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
{ for f in $F; do echo $S/core/$f.cpp; done; echo $S/tools/iq_prefill_decode.cpp; } | xargs -P 2 -I{} sh -c 'n=$(basename {} .cpp); o='$O'/$n.o
 if [ -f $o ] && [ -f '$O'/$n.d ] && ! sed "s/^[^:]*://;s/\\\\$//" '$O'/$n.d | tr " " "\n" | grep . | while read x; do [ "$x" -nt $o ] && echo n; done | grep -q n; then exit 0; fi
 nice g++ -std=c++17 -O3 -DNDEBUG -fopenmp -MMD -MF '$O'/$n.d '"$I"' -c {} -o $o.t 2>'$O'/$n.err && mv $o.t $o || { echo FAIL {}; grep -m5 error '$O'/$n.err; exit 255; }'
# Store the exact gate object alongside each immutable build, before linking.
mkdir -p "$D/obj"
cp -p "$O/hsaco_gate.o" "$D/obj/hsaco_gate.o"
nice -n19 g++ -o $D/iq $O/*.o -fopenmp -lpthread -ldl
# The loader's module gate with the table of this very build, for the dry run.
nice g++ -std=c++17 -O2 $I -o $D/gate $S/tools/hsaco_gate_main.cpp $O/hsaco_gate.o $O/grid_planner.o
[ -n "$2" ] && ln -sfn $2 $D/mod
git -C $S rev-parse HEAD > $D/commit; git -C $S diff > $D/diff; echo built $1
