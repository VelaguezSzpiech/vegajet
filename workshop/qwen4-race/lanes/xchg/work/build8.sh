#!/bin/bash
# Header-only test overlay of just the placement change against coordinator 308905ab.
set -euo pipefail
L=xchg; B=/srv/dev/projects/qwen4-race/lanes; D=/srv/dev/projects/qwen4-race/swarm; R=/srv/dev/opt/therock-7.12
X=/srv/dev-bulk/builds/qwen4-swarm/lanes/$L
export TMPDIR=$X
cd $B/$L/src
H=$X/headers; mkdir -p $H/tools/q4 $H/ops/kernels/q4
git archive 308905ab tools/q4 ops/kernels/q4 | tar -xf - -C $H
git diff -U4 203b9552 -- tools/q4/q4_runtime.hpp tools/q4/q4_xchg.hpp | patch --fuzz=0 -p1 -d $H
# Diagnostic only: report actual links and log every profile launch's
# tokens/score bits for cross-load comparison. Never print on timed steps.
python3 -B - "$H/tools/q4/q4_runtime.hpp" <<'PY'
import sys,pathlib
f=pathlib.Path(sys.argv[1]);s=f.read_text()
a='        const auto placement = exchange_devices(s, devs);';assert s.count(a)==1
s=s.replace(a,a+'''
        for (auto r : placement) std::printf("PLACEMENT device=%u width=%u\\n",r,s.pcie_min_width(r));
        std::fflush(stdout);''')
a='        if (audit && compute_logits) audit(batch, out, shape);';assert s.count(a)==1
s=s.replace(a,a+'''
        if (rs[0].q.profile && compute_logits) {
            std::printf("PLACECHECK %u",M);
            for (unsigned j=0;j<M;j++) std::printf(" %08x:%08x:%08x",out.tokens[j],__builtin_bit_cast(unsigned,out.val1[j]),__builtin_bit_cast(unsigned,out.margin[j]));
            std::puts("");
        }''')
f.write_text(s)
PY
nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I$H -I. -I$R/include $D/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $X/ab_$L
mkdir -p $X/k
for f in /srv/dev-bulk/builds/qwen4-swarm/attn/k7/*.co; do ln -sf "$f" "$X/k/${f##*/}"; done
