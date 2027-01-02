#!/bin/bash
# Build temporary host overlay against the coordinator. Include the CPU-proven
# all-batch rounding patch on both arms when absent from the shared tree.
set -euo pipefail
L=xchg; B=/srv/dev/projects/qwen4-race/lanes; D=/srv/dev/projects/qwen4-race/swarm; R=/srv/dev/opt/therock-7.12
X=/srv/dev-bulk/builds/qwen4-swarm/lanes/$L
export TMPDIR=$X
cd $B/$L/src
H=$X/headers; mkdir -p $H/tools/q4 $H/ops/kernels/q4
base=${BASE:-59ac50d8}
git archive $base tools/q4 ops/kernels/q4 | tar -xf - -C $H
if grep -q 'split = !sent && M > 8u' $H/tools/q4/q4_runtime.hpp; then
 git diff -U1 0f150fb3 82ad680e -- tools/q4/q4_runtime.hpp | patch --fuzz=1 -p1 -d $H
fi
python3 -B - "$H" <<'PY'
import sys,difflib,pathlib,subprocess
path='tools/q4/q4_runtime.hpp'
a=subprocess.check_output(['git','show','82ad680e:'+path],text=True).splitlines(keepends=True)
b=pathlib.Path(path).read_text().splitlines(keepends=True)
out=pathlib.Path(sys.argv[1])/path;s=out.read_text()
for tag,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
 if tag=='equal':continue
 if i==j:i-=1;k-=1
 old=''.join(a[i:j]);new=''.join(b[k:l]);assert s.count(old)==1,old
 s=s.replace(old,new)
out.write_text(s)
PY
cp tools/q4/q4_xchg.hpp $H/tools/q4/
nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I$H -I. -I$R/include $D/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $X/ab_$L
nice -n 19 g++ -O2 -std=c++20 -I$H -I. -I$R/include $B/$L/work/dispatch13.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $X/dispatch13
ulimit -c 0
nice -n 19 $X/dispatch13
