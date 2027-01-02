#!/bin/bash
# f64.sh   layer check in the emulator at 64 rows with the pieces of 64 rows (own program flow64)
cd /srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; export F=flow64 DENSE=1 LOCAL=1      # no LONG: build and runs stay under 10 minutes, T=590 ends them
export T=590; ./flow.sh build || exit 1
echo "== small 64"; PICK=0,1,2 PLANTS=1 BASE=$O/base-small.bin ./flow.sh run 3 64 1 0 3 $O/bulk 0 15; echo "rc=$?"
export MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32 BASE=$O/base-tool.bin
echo "== real tool 64"; ./flow.sh run 42 64 1 0 42 $O/bulk 0 31; echo "rc=$?"; echo DONE
