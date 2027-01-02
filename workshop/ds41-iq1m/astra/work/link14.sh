set -euo pipefail
export TMPDIR=$PWD
mkdir -p link14
O=../src
if [ "${1:-}" = preview ]; then
  mkdir -p preview
  git -C ../src archive 2702e06 core/ds41_iq1m_runtime.{cpp,hpp} core/ds41_iq1m_loader.cpp | tar xf - -C preview
  O=preview
fi
nice -n19 cmake -S ../src -B build -DVEGAJET_CPU_ONLY=ON
C="-O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I$O -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated"
export C
printf '%s\n' ../src/tools/ram_t1_decode.cpp $O/core/ds41_iq1m_{runtime,loader}.cpp ../src/core/{ds41_iq1m_plan,ds41_iq1m_kfd_backend,gguf_reader,kfd_runtime,gpu_select,host_preflight,vram_planner,grid_planner,hsaco_bundle,hsaco_gate,quant_repacker,bpe_tokenizer,tokenizer}.cpp | xargs -P4 -n1 bash -c 'o=link14/${1##*/}.o; if [ ! -e "$o" ] || [ "$1" -nt "$o" ] || [ "${REBUILD:-}" = yes ]; then nice -n19 g++ $C -c "$1" -o "$o"; fi' _
nice -n19 g++ -pthread -Wl,--gc-sections link14/*.o -o t1-$1
