#!/bin/sh
# Build the detached native benchmark (cloud compilation is CPU-only).
# Does not build/run a server, open a GPU, or require UI/parser fixtures.
set -eu
src=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: build_transfer_bench.sh OUTPUT_DIRECTORY}
mkdir -p "$out"; out=$(cd "$out" && pwd); b="$out/transfer-objects"; mkdir -p "$b"
rocm=${VEGAJET_ROCM_PATH:?set VEGAJET_ROCM_PATH to the vendor toolchain}
cxx=${CXX:-g++}
set --
for f in bpe_tokenizer tool_call_parser pretok_families gguf_reader log vj_error; do
    [ -f "$src/core/$f.cpp" ] || continue
    set -- "$@" "$b/$f.o"
    "$cxx" -O2 -std=c++17 -I"$src" -c "$src/core/$f.cpp" -o "$b/$f.o"
done
"$cxx" -O2 -std=c++20 -ffp-contract=off -I"$src" -I"$rocm/include" -c "$src/tools/q4/vj_q4_transfer_bench.cpp" -o "$b/trial.o"
"$cxx" "$b/trial.o" "$@" -o "$out/vj_q4_transfer_bench" -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" -lhsa-runtime64 -lcrypto -pthread
