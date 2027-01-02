#!/bin/bash
# Integrate our private delta against coordinator headers without merging branches.
set -euo pipefail
L=xchg; B=/srv/dev/projects/qwen4-race/lanes; D=/srv/dev/projects/qwen4-race/swarm; R=/srv/dev/opt/therock-7.12
X=/srv/dev-bulk/builds/qwen4-swarm/lanes/$L
export TMPDIR=$X
cd $B/$L/src
H=$X/headers; mkdir -p $H/tools/q4 $H/ops/kernels/q4
base=${BASE:-d5f1ba5e}
git archive $base tools/q4 ops/kernels/q4 | tar -xf - -C $H
git diff -U1 e0ec30b6 -- tools/q4/q4_runtime.hpp | patch --fuzz=0 -p1 -d $H
cp tools/q4/q4_xchg.hpp $H/tools/q4/
cp ops/kernels/q4/q4_abi_xchg.hpp $H/ops/kernels/q4/
# Diagnostic only: emit the pre-existing rollback timer when BatchChats is destroyed after the timed window.
python3 -B - "$H/tools/q4/q4_batch.hpp" <<'PY'
import sys,pathlib
f=pathlib.Path(sys.argv[1]);s=f.read_text();k='class BatchChats {\npublic:';assert s.count(k)==1
s=s.replace(k,k+'''\n    ~BatchChats() { if (st.rounds) std::printf("BACK phases: rounds %llu rollback %.4f ms/round\\n", (unsigned long long)st.rounds, st.ms[2]/st.rounds); }''')
f.write_text(s)
PY
nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I$H -I. -I$R/include $D/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $X/ab_$L
