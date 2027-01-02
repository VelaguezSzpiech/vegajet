#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/q8/work
D=/srv/dev-bulk/builds/hy41/q8
export TMPDIR=$D
if [[ $1 == build ]]; then
  python3 -I gates.py
  cd ../src
  F="-std=c++20 -O1 -I. -Iinclude -I$D/core/generated -ffunction-sections -fdata-sections -pthread"
  g++ $F -c core/hsaco_gate.cpp -o $D/obj/hsaco_gate.o
  list=()
  for n in short heads router bundle; do
    g++ $F -DHY41_Q8_BUNDLE -Wall -Wextra -c tools/hy41_q8_$n.cpp -o $D/bin/$n.o
    list+=("$D/bin/$n.o")
  done
  g++ $F "${list[@]}" $D/obj/*.o -Wl,--gc-sections -o $D/bin/bundle
  exit
fi
K=/srv/dev-bulk/builds/hy41/kexp/hs
exec "$D/bin/bundle" "$1" "$D/hs/plain/vj_kfd_base.hsaco" "$D/hs/plain_heads/ref.hsaco" "$D/hs/role/heads.hsaco" "$D/hs/rot/"r{0,1}.hsaco "$K/b1/"nb{8,12,24}.hsaco "$D/hs/short/all.hsaco" "$D/hs/role/roles.hsaco"
