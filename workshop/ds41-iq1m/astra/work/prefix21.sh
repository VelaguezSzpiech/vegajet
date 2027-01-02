set -eu
export TMPDIR=$PWD
nice -n19 g++ -std=c++17 -O1 -no-pie -fsanitize=address,undefined -ffunction-sections -fdata-sections -Wl,--gc-sections -I../src -I../src/include -I/usr/include/libdrm ../src/tests/test_iq_prefix.cpp link14/{ds41_iq1m_runtime,ds41_iq1m_loader,ds41_iq1m_plan,gguf_reader,quant_repacker,bpe_tokenizer,tokenizer}.cpp.o -o prefix21
nice -n19 timeout 35 ./prefix21 /srv/ai/work/*iq1m/*00001-of*.gguf h275.place
