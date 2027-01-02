set -euo pipefail
export TMPDIR=$PWD
nice -n19 g++ -std=c++17 -O1 -no-pie -fsanitize=address,undefined -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm ../src/tests/test_ram_t1_phases.cpp link14/{ds41_iq1m_runtime,ds41_iq1m_loader,ds41_iq1m_plan,gguf_reader,quant_repacker,bpe_tokenizer,tokenizer}.cpp.o -o phases
nice -n19 timeout 35 ./phases
bash link14.sh delta
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py ../../main/work/kv/hs
nice -n19 ./t1-delta --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place ../../main/work/kv/hs survey-in newdir survey
