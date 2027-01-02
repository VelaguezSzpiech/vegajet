#!/bin/bash
# dcheck63.sh   dense products 512/128, real weights, 64 rows, 63 of them text (both groups of 32): layer check in the emulator. Hours; low priority through heavy.sh
S=/srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; cd $S; export F=flowv LOCAL=1 T=20000 LONG=1 BASE=$O/b-r63 MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32
echo "program $(sha256sum < $O/flowv | cut -c1-16), dense module $(sha256sum < $O/vj_hy41_prefill_dense.hsaco | cut -c1-16), commit 9a44b299"
echo "== real, 64 rows, 63 text: DENSE=1"; DENSE=1 ./flow.sh run 42 64 1 0 42 $O/bulk 0 63; echo "rc=$?"; echo DONE
