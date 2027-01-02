#!/bin/bash
# plcheck.sh small | real   layer check in the emulator (program flowp) of dense AND products together, 64 rows, 63 of them text (both groups of 32)
S=/srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; W=/srv/dev-bulk/builds/hy41/split9/pw; cd $S; export F=flowp LOCAL=1 DENSE=1 PRODUCTS=1
echo "program $(sha256sum < $O/flowp | cut -c1-16), dense module $(sha256sum < /srv/dev-bulk/builds/hy41/prefill/engine_v16/mod/vj_hy41_prefill_dense.hsaco | cut -c1-16), worktree $(git -C $W rev-parse --short HEAD), changes $(git -C $W diff HEAD | sha256sum | cut -c1-12)"
case $1 in
small) echo "== small model, 64 rows, 63 text, planted errors"; T=590 PICK=0,1,2 BASE=$O/b-s63 PLANTS=1 ./flow.sh run 3 64 1 0 3 $O/bulk 0 63; echo "rc=$?";;
real) while ! grep -q '^DONE' dcheck63.log; do sleep 20; done; echo "== real weights, 64 rows, 63 text"; T=20000 LONG=1 BASE=$O/b-r63 MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32 ./flow.sh run 42 64 1 0 42 $O/bulk 0 63; echo "rc=$?";;
esac; echo DONE
