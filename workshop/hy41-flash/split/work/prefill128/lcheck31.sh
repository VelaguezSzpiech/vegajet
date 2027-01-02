#!/bin/bash
# lcheck31.sh   real weights, 64 rows, 31 of them text: plain decoding is already kept (base-tool.bin of f64.sh), so each run stays under 10 minutes
S=/srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; cd $S; export F=flowv LOCAL=1 T=590 BASE=$O/base-tool.bin MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32
echo "program $(sha256sum < $O/flowv | cut -c1-16), modules vals $(sha256sum < $O/vj_hy41_prefill_vals.hsaco | cut -c1-16) dense $(sha256sum < $O/vj_hy41_prefill_dense.hsaco | cut -c1-16)"
for w in DENSE=1 LATENTS=1 "DENSE=1 LATENTS=1"; do echo "== real, 64 rows, 31 text: $w"; env $w ./flow.sh run 42 64 1 0 42 $O/bulk 0 31; echo "rc=$?"; done; echo DONE
