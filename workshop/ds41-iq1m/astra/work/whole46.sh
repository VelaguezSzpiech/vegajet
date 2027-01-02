set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
P=${1:-../src}; obj=${2:-whole46}; mkdir -p $obj
if [ "$P" != ../src ];then
 mkdir -p $P
 git -C ../src archive ${FLOW:-4a67dec} core | tar -C $P -xf -
 cp ../src/core/ds41_iq1m_prefill*.hpp $P/core/
 cp ../src/core/offload/ram_prefill.hpp $P/core/offload/
fi
C="-O2 -Wall -Wextra -Wno-unknown-pragmas -std=c++17 -pthread -ffunction-sections -fdata-sections -I$P -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated"
export C obj
printf '%s\n' ../src/tools/iq_prefill_decode.cpp $P/core/{ds41_iq1m_runtime,ds41_iq1m_loader,ds41_iq1m_plan,ds41_iq1m_kfd_backend,gguf_reader,kfd_runtime,gpu_select,host_preflight,vram_planner,grid_planner,hsaco_bundle,hsaco_gate,quant_repacker,bpe_tokenizer,tokenizer}.cpp | xargs -P4 -n1 bash -c 'o=$obj/${1##*/}.o; if [ ! -e "$o" ] || [ "$1" -nt "$o" ] || [ "${REBUILD:-}" = yes ] || [[ $1 == *iq_prefill_decode* ]]; then nice -n19 g++ $C -c "$1" -o "$o"; fi' _
nice -n19 g++ -pthread -Wl,--gc-sections $obj/*.o -o $obj/iq_prefill_decode
h=../../main/work/hs42
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py $h
for n in 64 2000; do
nice -n19 ./$obj/iq_prefill_decode --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t26/split26/use.place $h ../../main/work/t26/in26/fit-code.in $n
done
