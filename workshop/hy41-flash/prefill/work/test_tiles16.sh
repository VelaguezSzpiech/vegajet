#!/bin/bash
# test_tiles16.sh   tiles of 16: kernels, real weights bit by bit, whole FFN list on and off. CPU only.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=$(realpath $W/../src); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prefill/engine_v9; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; mkdir -p $O/objs
S=$S O=$O/objs $W/build.sh ops/kernels/vj_hy41_prefill_tiles.hip; python3 -B $S/tools/vj_strict_gate.py --max-vgpr 64 $O/objs/vj_hy41_prefill_tiles.hsaco
C="/opt/rocm-6.4.1/lib/llvm/bin/clang++ -x c++ -std=c++20 -O1 -g0 -mf16c -mavx2 -fsanitize=address -w -Itests/hy41_emu -I. -Iinclude -Iops/kernels -fuse-ld=lld"
cd $S; $R/heavy.sh $C tests/test_hy41_prefill_tiles16.cpp core/gguf_reader.cpp -o $O/tiles16; $R/heavy.sh $C tests/test_hy41_prefill_ffn_emu.cpp -o $O/ffn_emu
export ASAN_OPTIONS=detect_leaks=0
$R/heavy.sh timeout 1200 $O/tiles16 $M-0000{1,2}-of-00002.gguf 2
for l in 30 15 2 10 20; do SKEW=1 TILES16=1 $R/heavy.sh timeout 1200 $O/ffn_emu $l 128; done; echo DONE
