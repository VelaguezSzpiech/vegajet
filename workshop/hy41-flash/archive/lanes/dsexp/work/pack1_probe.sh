#!/bin/bash
# pack1_probe.sh: build our probe binary against this source tree's KFD runtime.
set -eu
R=/srv/dev/projects/hy41-flash/dsexp
B=/srv/dev-bulk/builds/hy41/dsexp/pack1
mkdir -p "$B/bin" "$B/obj"
cd "$R/src"
python3 -B "$R/work/pack1_gates.py"
F="-std=c++20 -O2 -I. -Iinclude -I/usr/include/libdrm -I$B/core/generated -ffunction-sections -fdata-sections -pthread"
O=""
for f in kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner; do
  [ "$B/obj/$f.o" -nt core/$f.cpp ] || g++ $F -c core/$f.cpp -o "$B/obj/$f.o"
  O="$O $B/obj/$f.o"
done
g++ $F -Wall -Wextra -Wno-missing-field-initializers tools/hy41_exp_probe.cpp $O \
  -Wl,--gc-sections -o "$B/bin/hy41_exp_probe.new"
mv "$B/bin/hy41_exp_probe.new" "$B/bin/hy41_exp_probe"
ls -l "$B/bin/hy41_exp_probe"
