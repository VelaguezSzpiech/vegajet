set -eu
mkdir -p build
export TMPDIR="$PWD/build"
base="$PWD/../../cert-1229-1229/slots/serve/tag-host-a1/build"
cd source
g++ -std=c++20 -I. -I"$base/cmake/generated" -Iinclude -I/usr/include/libdrm -O1 -DHY41_WITH_PROMPT -c tools/hy41_engine.cpp -o ../build/engine.o
g++ -o ../build/hy41_flash ../build/engine.o "$base"/obj/{prompt,hsaco_gate,grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
chmod 0400 ../build/hy41_flash
sha256sum ../build/hy41_flash
