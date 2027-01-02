#!/bin/bash
# CPU replay of load 1 of run_accuracy.sh with the fake runtime: replay.sh ENGINE_OBJECT LOG
set -u; O=/srv/dev-bulk/builds/hy41/core; S=/srv/dev/projects/hy41-flash/core; X=$O/acc1-evidence; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-0000
cd $S/src
g++ -std=c++20 ${SAN:-} -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm $S/work/acc1/fake_kfd.cpp $1 $O/obj/gguf_reader.o -o $X/replay-${2:-a} -lpthread -ldl || exit 9
nm -C $X/replay-${2:-a} | grep -c "Device::prepare_aql_queue" | sed 's/^/real runtime functions linked: /'
D=$O/dump-replay-${2:-a}; rm -rf $D; mkdir -p $D
export VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1    # the program contains no card runtime at all
if [ "${3:-1}" = 2 ]; then
F=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+stripecore
timeout 900 $X/replay-${2:-a} --model ${M}1-of-00002.gguf --table ${M}2-of-00002.gguf --mod $O/mod --context 1048576 --router-bf16 --seed-cache $O/seed-long1200.bin --check-bounds --seed-refill v200 --arm "$F,$F+beside@next@send@card" --out $D \
 --case-start 200000 --case o200:zeros=1:5:200000 --case-start 1000000 --case o1m:zeros=1:5:1000000 --case-start 200000 --case v200:zeros=1:5:200000 --case-start 1000000 --case v1m:zeros=1:5:1000000
echo "rc=$?"; exit; fi
timeout 900 $X/replay-${2:-a} --model ${M}1-of-00002.gguf --table ${M}2-of-00002.gguf --mod $O/mod --context 1048576 --router-bf16 --seed-cache $O/seed-long1200.bin --check-bounds --seed-refill v200 --arm q8s+stripecore --out $D \
 --case-start 200000 --case o200:zeros=1:5:200000 --case-start 200000 --case o200n:zeros=1:5:200000:nudge --case-start 1000000 --case o1m:zeros=1:5:1000000 --case-start 1000000 --case o1mn:zeros=1:5:1000000:nudge \
 --case-start 200000 --case v200:zeros=1:5:200000 --case-start 200000 --case v200n:zeros=1:5:200000:nudge --case-start 1000000 --case v1m:zeros=1:5:1000000 --case-start 1000000 --case v1mn:zeros=1:5:1000000:nudge
echo "rc=$?"
