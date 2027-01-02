set -e; cd /srv/dev/projects/hy41-flash/plain2/src; T=/srv/dev-bulk/builds/hy41/plain2/l2test; export TMPDIR=$T
g++ -std=c++20 -O1 -w -I. -I$T/cmake/generated ../../attn/work/gatecheck.cpp $T/obj/{hsaco_gate,grid_planner,vram_planner,hsaco_bundle}.o -o $T/gatecheck; cd $T/mod; $T/gatecheck *.hsaco | tail -4; $T/gatecheck vj_hy41_warm.hsaco
