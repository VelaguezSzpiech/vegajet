#!/bin/bash
# extra63.sh   two proofs for the plant "latents 1", program flowr, form of full64 (dense, products, latents), real weights. Fixed before the run: layer 17, positions 64 to 127.
S=/srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; W=/srv/dev-bulk/builds/hy41/split9/pw; M=/srv/dev-bulk/builds/hy41/prefill/engine_v16/mod; cd $S
echo "FIXED BEFORE THE RUN: proof 2 is layer 17, positions 64 to 127 (2 blocks). program $(sha256sum < $O/flowr | cut -c1-16), modules dense $(sha256sum < $M/vj_hy41_prefill_dense.hsaco | cut -c1-16) vals $(sha256sum < $M/vj_hy41_prefill_vals.hsaco | cut -c1-16), commit $(git -C $W rev-parse --short HEAD), changes $(git -C $W diff HEAD | sha256sum | cut -c1-12)"
export F=flowr LOCAL=1 DENSE=1 PRODUCTS=1 LATENTS=1 T=6000 LONG=1 BASE=$O/b-r63 MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32
echo "== 1. sound run and plant latents 1, bit by bit, 64 rows, 63 text"; SAME=$O/sound.rec ./flow.sh run 42 64 1 0 42 $O/bulk 0 63; echo "rc=$?"
echo "== 2. layer 17, positions 64 to 127"; SECOND=17 KEPT=63 ./flow.sh run 42 64 2 0 42 $O/bulk 0 63; echo "rc=$?"; echo DONE
