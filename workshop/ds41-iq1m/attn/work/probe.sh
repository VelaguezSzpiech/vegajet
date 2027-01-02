set -eu
export TMPDIR=$PWD
mkdir -p build/probe
export C="-O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I../src -I../src/include -I/usr/include/libdrm -I../../main/work/t43/gen/generated"
printf '%s\n' ../src/tools/iq_planes_probe.cpp ../src/core/{ds41_iq1m_runtime,ds41_iq1m_loader,ds41_iq1m_plan,ds41_iq1m_kfd_backend,gguf_reader,kfd_runtime,gpu_select,host_preflight,vram_planner,grid_planner,hsaco_bundle,hsaco_gate,quant_repacker,bpe_tokenizer,tokenizer}.cpp | xargs -P4 -n1 bash -c 'o=build/probe/${1##*/}.o; nice -n19 g++ $C -c "$1" -o "$o"' _
nice -n19 g++ -pthread -Wl,--gc-sections build/probe/*.o -o build/iq_planes_probe
for mode in 0 1; do VJ_IQ_EIGHT=$mode nice -n19 timeout 50 build/iq_planes_probe --cpu; done
