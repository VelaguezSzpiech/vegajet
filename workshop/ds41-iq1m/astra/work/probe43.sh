set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
P=${1:-}; objects=link14
if [ -n "$P" ]; then
objects=$P/objects; mkdir -p $objects
export objects P
printf '%s\n' $P/core/{ds41_iq1m_runtime,ds41_iq1m_loader,ds41_iq1m_plan,ds41_iq1m_kfd_backend,gguf_reader,kfd_runtime,gpu_select,host_preflight,vram_planner,grid_planner,hsaco_bundle,hsaco_gate,quant_repacker,bpe_tokenizer,tokenizer}.cpp | xargs -P4 -n1 bash -c 'o=$objects/${1##*/}.o; if [ ! -e "$o" ]; then nice -n19 g++ -O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I$P -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated -c "$1" -o "$o"; fi' _
fi
nice -n19 g++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -pthread -DVJ_CHECK_GGML -ffunction-sections -fdata-sections -Wl,--gc-sections ${P:+-I$P} -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated ../src/tools/iq_prefill_probe.cpp ggml.o $(find $objects -name '*.o' ! -name 'ram_t1_decode*') -o preprobe43${P:+-preview}
nice -n19 timeout 45 ./preprobe43${P:+-preview} --cpu
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py ../../main/work/hs39
