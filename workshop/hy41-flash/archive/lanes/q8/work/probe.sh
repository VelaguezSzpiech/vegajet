#!/bin/bash
# probe.sh TOOL  builds tools/TOOL.cpp against the KFD runtime (no CMake) to builds/hy41/q8/bin/TOOL. Call through ../../heavy.sh
set -eu
python3 /srv/dev/projects/hy41-flash/q8/work/gates.py  # the gate table is compiled in
B=/srv/dev-bulk/builds/hy41/q8; mkdir -p $B/bin $B/obj; cd /srv/dev/projects/hy41-flash/q8/src
F="-std=c++20 -O2 -I. -Iinclude -I$B/core/generated -ffunction-sections -fdata-sections -pthread"
O=""; for f in kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner; do O="$O $B/obj/$f.o"; [ $B/obj/$f.o -nt core/$f.cpp ] && { [ $f != hsaco_gate ] || [ $B/obj/$f.o -nt ops/kernels/hsaco_gates.txt ]; } || g++ $F -c core/$f.cpp -o $B/obj/$f.o; done
g++ $F -Wall -Wextra -Wno-missing-field-initializers tools/$1.cpp $O -Wl,--gc-sections -o $B/bin/${2:-$1}.new; mv $B/bin/${2:-$1}.new $B/bin/${2:-$1}
