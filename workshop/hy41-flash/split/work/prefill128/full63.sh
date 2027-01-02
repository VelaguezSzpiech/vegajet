#!/bin/bash
# full63.sh small | real   layer check in the emulator (program flowq): dense, products and latents together (full64), latents alone, with planted errors in each of the three; 64 rows, 63 of them text
S=/srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; W=/srv/dev-bulk/builds/hy41/split9/pw; M=/srv/dev-bulk/builds/hy41/prefill/engine_v16/mod; cd $S; export F=flowq LOCAL=1
echo "program $(sha256sum < $O/flowq | cut -c1-16), modules dense $(sha256sum < $M/vj_hy41_prefill_dense.hsaco | cut -c1-16) vals $(sha256sum < $M/vj_hy41_prefill_vals.hsaco | cut -c1-16), commit $(git -C $W rev-parse --short HEAD), changes $(git -C $W diff HEAD | sha256sum | cut -c1-12)"
run() { echo "== $1, 64 rows, 63 text: ${*:2}"; if [ $1 = small ]; then env T=590 PICK=0,1,2 BASE=$O/b-s63 "${@:2}" ./flow.sh run 3 64 1 0 3 $O/bulk 0 63; else env T=20000 LONG=1 BASE=$O/b-r63 MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32 "${@:2}" ./flow.sh run 42 64 1 0 42 $O/bulk 0 63; fi; echo "rc=$?"; }
[ $1 = small ] || while ! grep -q '^DONE' dcheck63.log; do sleep 10; done
run $1 DENSE=1 PRODUCTS=1 LATENTS=1 DIAG_PLANTS=1 LATENT_PLANTS=1; run $1 LATENTS=1; run $1 DENSE=1 PRODUCTS=1; echo DONE
