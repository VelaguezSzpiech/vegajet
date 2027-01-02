#!/bin/bash
# build_tile.sh NAME [test]: tools of work/tile into b/NAME (objects cached in objt, modules mod/t1); test: only the CPU bounds test
set -e; W=/srv/dev/projects/ds41-iq1m/clctx/work; S=${S:-$W/tile}; O=${O:-$W/objt}; D=$W/b/$1; mkdir -p $O $D; export TMPDIR=$W/tmp
python3 -I $W/gates_inc.py $S/ops/kernels/hsaco_gates.txt > $W/gtile/new.inc; cmp -s $W/gtile/new.inc $W/gtile/generated/hsaco_gates.inc || cp $W/gtile/new.inc $W/gtile/generated/hsaco_gates.inc
I="-I $W/gtile/generated -I $S -I $S/include -I $S/tools -I/usr/include/libdrm"
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest"
L="$(for f in $F; do echo $S/core/$f.cpp; done; [ "$2" = test ] && { echo $S/tests/test_iq_tile_bounds.cpp; ls $S/tests/test_iq_lower_only.cpp $S/tests/test_iq_tile_state_cmp.cpp 2>/dev/null; true; } || { echo $S/tools/iq_tile_long.cpp; echo $S/tools/iq_tile_prefill.cpp; echo $S/tools/iq_prefill_decode.cpp; })"
echo "$L" | xargs -P 2 -I{} sh -c 'n=$(basename {} .cpp); o='$O'/$n.o; d='$O'/$n.d
 if [ -f $o ] && [ -f $d ] && ! sed "s/^[^:]*://;s/\\\\$//" $d | tr " " "\n" | grep . | while read x; do [ "$x" -nt $o ] && echo n; done | grep -q n; then exit 0; fi
 taskset -c 0-8,12-20 nice -n19 g++ -std=c++17 -O${OPT:-3} -DNDEBUG -fopenmp -MMD -MF $d '"$I"' -c {} -o $o.t 2>'$O'/$n.err && mv $o.t $o || { echo FAIL {}; grep -m6 error '$O'/$n.err; exit 255; }'
C=$(for f in $F; do echo $O/$f.o; done); ln=; for t in $(echo "$L" | grep -E "/tools/|/tests/"); do n=$(basename $t .cpp); nice -n19 g++ -o $D/$n $O/$n.o $C -fopenmp -lpthread -ldl; done
[ -f $D/iq_prefill_decode ] && mv $D/iq_prefill_decode $D/iq; ln -sfn ../../mod/t1 $D/mod
git -C $S rev-parse HEAD > $D/commit; git -C $S diff > $D/diff; echo built $1
