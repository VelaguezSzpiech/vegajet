#!/bin/bash
# build.sh   whole draft step for the simulator from this lane's branch
E=/srv/dev-bulk/builds/hy41/decode3/draftstep; b=/srv/dev-bulk/builds/hy41/draft/tp; cd /srv/dev-bulk/builds/hy41/decode3/w-early; export TMPDIR=$E
/srv/dev/projects/hy41-flash/heavy.sh timeout 900 g++ -std=c++20 -O1 -w -I. -I$b/cmake/generated -Iinclude -I/usr/include/libdrm tools/hy41_draft_simstep.cpp $b/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $E/simstep; echo "rc $?"
