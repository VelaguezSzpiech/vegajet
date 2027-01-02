#!/bin/bash
P=/srv/dev/projects/ds41-iq1m; W=$P/clmega/work; S=$P/clmega/src; O=$W/obj; D=$W/b/r39; cd $W; export TMPDIR=$W/tmp
./build.sh r39 $W/mod/m17 || exit 1
G=/srv/dev/projects/strata-ref/engine/third_party/strata-ggml/ggml; OB=$(ls $O/*.o | grep -v iq_prefill_decode); cd $S
for f in vj_start_test ds41_iq1m_card_verify iq_attn_m6_probe ram_dfly_block_probe ram_dfly_probe vj400_upload_bench vj_cwsr_probe; do
  X=; [ $f = vj_start_test ] || X=-fsyntax-only
  g++ -std=c++17 -O2 -Wall -fopenmp -I$W/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm $X tools/$f.cpp $([ -n "$X" ] || echo "$OB -o $D/$f -lpthread -ldl") > $W/t/$f.err 2>&1; echo "$f rc=$?"; done
