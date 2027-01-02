set -eu
export TMPDIR=$PWD
S=$1
nice -n19 g++ -O1 -g -std=c++17 -Wall -Wextra -pthread -I$S -I../src -I../src/include -I/usr/include/libdrm -ffunction-sections -fdata-sections -Wl,--gc-sections -fsanitize=address,undefined -no-pie ${2:-rollback_runtime.cpp} $S/core/ds41_iq1m_runtime.cpp link14/{ds41_iq1m_loader,ds41_iq1m_plan,quant_repacker,gguf_reader,tokenizer,bpe_tokenizer}.cpp.o -o rollrun
nice -n19 timeout 45 ./rollrun
