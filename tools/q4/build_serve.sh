#!/bin/sh
# build_serve.sh OUT: the chat server into OUT, next to the kernels of build_q4.sh. GCC: clang rejects core/json_lite.hpp as C++20.
set -e
src=$(cd "$(dirname "$0")/../.." && pwd); mkdir -p "$1/serve"; out=$(cd "$1" && pwd); o=$out/serve; rocm=${VEGAJET_ROCM_PATH:-/srv/dev/opt/therock-7.12}
cmake -DVJ_UI_DIR="$src/ui" -DVJ_UI_OUT="$o/ui_assets.hpp" -DVJ_UI_ETAG=q4 -P "$src/cmake/generate_ui_assets.cmake"
long_def=
case ${VJ_Q4_LONG_QSA:-0} in 0) ;; 1) long_def=-DVJ_Q4_LONG_QSA=1 ;; *) echo "VJ_Q4_LONG_QSA must be 0 or 1" >&2; exit 2 ;; esac
# Serial/debug host builds let CPU-only CI check the real executable under a small
# memory limit. Neither the release default nor GPU code-generation flags are changed.
case ${VJ_Q4_LOW_MEM_BUILD:-0} in
  0) host_opt=-O2; jobs=${JOBS:-8} ;;
  1) host_opt=-O0; jobs=1 ;;
  *) echo "VJ_Q4_LOW_MEM_BUILD must be 0 or 1" >&2; exit 2 ;;
esac
lastkv_lib=; [ -z "$long_def" ] || lastkv_lib=-lcrypto
export long_def
export src o rocm
printf '%s\n' server bpe_tokenizer tool_call_parser sampler anthropic_shim ds41_chat cors gguf_reader log vj_error pretok_families | while read f; do [ ! -f "$src/core/$f.cpp" ] || echo "$f"; done > "$o/list"
xargs -P "$jobs" -I{} sh -c 'nice g++ -O2 -std=c++17 -I"$src" -I"$o" -c "$src/core/{}.cpp" -o "$o/{}.o"' < "$o/list"
nice g++ $long_def "$host_opt" -std=c++20 -Wall -Wextra -Wno-unused-function -Wno-missing-field-initializers -I"$src" -I"$rocm/include" -c "$src/tools/q4/vj_q4_serve.cpp" -o "$o/vj_q4_serve.o"
nice g++ -O1 -std=c++20 -I"$src" -c "$src/tests/test_q4_chat.cpp" -o "$o/test_q4_chat.to"
g++ "$o/test_q4_chat.to" "$o/bpe_tokenizer.o" "$o/pretok_families.o" "$o/tool_call_parser.o" -o "$out/test_q4_chat"
g++ "$o"/*.o -o "$out/vj_q4_serve" -L"$rocm/lib" -lhsa-runtime64 $lastkv_lib -pthread -Wl,-rpath,"$rocm/lib"
echo "BUILT: $out/vj_q4_serve"
