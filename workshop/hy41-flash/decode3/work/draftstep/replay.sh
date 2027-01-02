#!/bin/bash
# replay.sh NAME ARMS   engine of dmri/ on the CPU (flow, launches, addresses; no kernel is computed). Log replay-NAME.log. Modules: eng27 plus dsite.
R=/srv/dev/projects/hy41-flash; D=$R/decode3/work/draftstep; B=/srv/dev-bulk/builds/hy41/decode3; O=$B/dmri; E=/srv/dev-bulk/builds/hy41/draft2/eng27; L=$D/replay-$1.log; cd $B/w-early; date > $L; export TMPDIR=$O
[ $O/replay_kfd.o -nt tests/hy41_replay_kfd.cpp ] || $R/heavy.sh timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o >> $L 2>&1 || { tail -5 $L; exit 1; }
g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay || exit 1
mkdir -p $O/mod; ln -sf $E/mod/*.hsaco $O/mod/; cp -fL $B/dsite/mod/vj_hy41_draft_{site,duo,skip}.hsaco $O/mod/; (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -Lc %s $f) $f"; done > SHA256SUMS)
G=$R/ref/work/golden; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; sha256sum $O/obj/hy41_engine.o >> $L
VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 SLIDE_K=127 CWSR=20930560 VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/heavy.sh timeout 1500 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $E/one-base.txt,$B/en3k/pack-krow-en3.txt --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 \
  --arm "$2" --case code:$G/code.i32:${STEPS:-44}: >> $L 2>&1; echo "rc=$?" >> $L
grep -aE "MEASURED SPEC entry|MRI DRAFT entry|ROWS entry|EXACT|address check|FAULT|FATAL|^rc|rror" $L | cut -c1-300 | tail -30; tail -3 $L | cut -c1-300
