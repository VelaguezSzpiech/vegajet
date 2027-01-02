set -eu
o=$PWD/hb; mkdir -p "$o"; cd h
p=/srv/dev-bulk/builds/hy41/prod
r=/srv/dev-bulk/builds/hy41/s1227b/spd/merge3
h=/srv/dev/projects/hy41-flash/heavy.sh
f=(-std=c++20 -w -I. -I"$r/cmake/generated" -Iinclude -I/usr/include/libdrm)
MEM=2500M $h g++ "${f[@]}" -O1 --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -DHY41_WITH_PROMPT tools/hy41_engine.cpp -c -o "$o/engine.o"
$h g++ -o "$o/hy41_flash" "$o/engine.o" "$r"/obj/{prompt,hsaco_gate}.o "$p"/obj/{grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
for t in serve prefix; do $h g++ "${f[@]}" -O1 tests/test_hy41_$t.cpp -o "$o/test_$t"; "$o/test_$t"; done
