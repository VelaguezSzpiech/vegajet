#!/bin/bash
set -euo pipefail
R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41; O=$B/draft2/eng26; export TMPDIR=$B/astra3
cd "$R/astra3/src"
g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tools/hy41_engine.cpp -o "$TMPDIR/gate.o"
g++ "$TMPDIR/gate.o" $O/obj/gguf_reader.o $O/replay_kfd.o -lpthread -ldl -o "$TMPDIR/gate-replay"
G=$R/ref/work/golden; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
source "$R/draft2/work/check/armsclimb3.sh"
base=$H+engram3@card@lines@site$KO@trips2@soon$E
VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 SLIDE_K=127 CWSR=20930560 MODINDEX=$R/draft2/work/check/index26.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 "$TMPDIR/gate-replay" --model "$W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf" --table "$W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf" --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod "$O/mod" --context 2048 --router-bf16 --code-list "$O/k-en3.txt" "${D[@]}" --arm "$base,$base@kgate" "${cs[@]}"
