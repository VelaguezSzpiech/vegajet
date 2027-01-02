#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/build"
base=/srv/dev-bulk/builds/hy41/cert-1229-1229/slots/serve/tag-host-a1/build
cd source
args=(-std=c++20 -O1 -I. -I"$base/cmake/generated" -Iinclude -I/usr/include/libdrm -DHY41_WITH_PROMPT)
case ${1:-engine} in
engine)
    nice -n 15 g++ "${args[@]}" -c tools/hy41_engine.cpp -o ../build/engine.o
    nice -n 15 g++ "${args[@]}" -c tools/hy41_prompt.cpp -o ../build/prompt.o
    g++ -o ../build/hy41_flash ../build/{engine,prompt}.o "$base"/obj/{hsaco_gate,grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
    chmod 0400 ../build/hy41_flash
    sha256sum ../build/{engine.o,prompt.o,hy41_flash} ;;
regress)
    for test in far_one launch_cache q8s_arm; do
        nice -n 15 g++ -std=c++20 -O2 -I. "tests/test_hy41_${test}.cpp" -o "../build/$test"
        nice -n 15 "../build/$test"
    done ;;
unit)
    python3 -B ../build/generate_test.py
    nice -n 15 g++ -std=c++20 -O1 -g -I. -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all ../build/test_list_cache.cpp -o ../build/test_list_cache
    ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 nice -n 15 ../build/test_list_cache ;;
esac
