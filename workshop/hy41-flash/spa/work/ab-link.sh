#!/bin/bash
set -euo pipefail
cd /srv/dev/projects/hy41-flash/spa/src
B=/srv/dev-bulk/builds/hy41; O=$B/s1227b/spa/ab; P=$B/prod; export TMPDIR=$O/tmp
python3 -B - "$O" <<'PY'
from pathlib import Path
import sys
s=Path('tests/hy41_replay_kfd.cpp').read_text()
s='#include "core/hy41_far_step.hpp"\n'+s
for a,b in [('bool Device::enqueue_kernel(', '#include "ab-bounds.inc"\nbool Device::enqueue_kernel('),('    launch_raw(c, k.name,', '    abaudit::audit(c,k,g0/g3,g1/g4,g3,ka,n,bar);\n    launch_raw(c, k.name,'),('struct Tell2 { ~Tell2() {','struct Tell2 { ~Tell2() {\n    abaudit::finish();')]:
 assert s.count(a)==1
 s=s.replace(a,b)
Path(sys.argv[1],'abaudit.cpp').write_text(s)
PY
f=(-std=c++20 -w -O1 -I$O/inc -I../work -I. -I$B/s1227b/spd/merge1/cmake/generated -Iinclude -I/usr/include/libdrm)
../../heavy.sh g++ "${f[@]}" -c $O/abaudit.cpp -o $O/obj/abkfd.o
../../heavy.sh g++ -o $O/replay $O/obj/{engine,abkfd}.o $P/obj/prompt.o $B/s1227b/spd/merge1/obj/hsaco_gate.o $P/obj/grid_planner.o $B/prefill/lists/after/gguf.o -lpthread -ldl
printf 'PASS isolated instrumented CPU stand-in link\n'
