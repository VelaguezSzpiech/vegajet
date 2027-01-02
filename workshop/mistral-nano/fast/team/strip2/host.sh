#!/bin/bash
set -euo pipefail
source env.sh
bash -n tools/m5n/build_engine.sh
dash -n tools/m5n/build_engine.sh
build "$VJ_THEROCK/lib/llvm/bin/clang++" "${flags[@]}" -DM5N_RADIX -DM5N_LOAD_SSE2 -DM5N_FAST_ARENA -DM5N_WAVE_SPLIT -DM5N_FUSED_ROWS -DM5N_STACKED_SELECT -DM5N_PACKED_SCORE -DM5N_SCORE_COARSE=2 -DM5N_SCORE_FINE=1 -DM5N_FULL_CHUNK -mssse3 -O2 -std=c++20 -Wall -I"$VJ_THEROCK/include" "$@" tools/m5n/vj_m5n_engine.cpp "$P/core/gguf_reader.cpp" -o obj/vj_m5n_engine -L"$VJ_THEROCK/lib" -lcrypto -lhsa-runtime64 -pthread -Wl,-rpath,"$VJ_THEROCK/lib"
