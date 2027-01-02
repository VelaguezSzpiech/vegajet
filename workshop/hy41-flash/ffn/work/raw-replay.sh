#!/bin/bash
# raw-replay.sh K   base, @mix and @next on the CPU with the engine object of the card program, slide K. Log raw-replay-K.log
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/ffn/raw/run; L=$R/ffn/work/raw-replay-$1.log; cd $R/ffn/raw; date > $L; git log --oneline -1 >> $L
export TMPDIR=/srv/dev-bulk/builds/hy41/ffn/raw
$R/heavy.sh timeout 500 g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o >> $L 2>&1 || { tail -5 $L; exit 1; }
g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay || exit 1
sha256sum $O/obj/hy41_engine.o $O/replay $O/mod/site_in4.hsaco $O/mod/site4_send64_mix.hsaco >> $L
G=$R/ref/work/golden; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; cd $R/ffn/work
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines; T=@ahead@two@ram
A=$C@site$T,$C@site2$T@mix,$C@site3$T@next,$C@site$T
VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 SLIDE_K=$1 CWSR=20930560 MODINDEX=$PWD/raw-index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/heavy.sh timeout 1500 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-gu64.txt,$O/pack-mix.txt,$O/pack-next.txt --profile --profile-case code --arm $A --case en:$G/en.i32:192: --case code:$G/code.i32:192: >> $L 2>&1; echo "rc=$?" >> $L
