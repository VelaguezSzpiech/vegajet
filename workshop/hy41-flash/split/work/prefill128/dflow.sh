#!/bin/bash
# dflow.sh   layer check in the emulator with the joined products: small model with planted errors, then real weights (text tool, layers as in prefill/work/local_chain.sh) at 128 and 64 rows
cd /srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; export DENSE=1 LOCAL=1 LONG=1
echo "== small 64"; PICK=0,1,2 PLANTS=1 BASE=$O/base-small.bin ./flow.sh run 3 64 1 0 3 $O/bulk 0 15; echo "rc=$?"
export MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32 BASE=$O/base-tool.bin
for N in 128 64; do echo "== real tool $N"; ./flow.sh run 42 $N 1 0 42 $O/bulk 0 31; echo "rc=$?"; done; echo DONE
