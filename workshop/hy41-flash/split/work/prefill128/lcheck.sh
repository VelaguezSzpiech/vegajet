#!/bin/bash
# lcheck.sh small | r64 | r128   layer check in the emulator (program flowv): dense with the pieces 512/128 of 64 rows, weighted latents, planted errors
S=/srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense; cd $S; export F=flowv LOCAL=1; case $1 in small) export T=590;; *) export T=9000 LONG=1;; esac
echo "program $(sha256sum < $O/flowv | cut -c1-16), modules vals $(sha256sum < $O/vj_hy41_prefill_vals.hsaco | cut -c1-16) dense $(sha256sum < $O/vj_hy41_prefill_dense.hsaco | cut -c1-16); worktree $(git -C /srv/dev-bulk/builds/hy41/split9/pw rev-parse --short HEAD) with changes $(git -C /srv/dev-bulk/builds/hy41/split9/pw diff | sha256sum | cut -c1-12)"
run() { echo "== $1, $2 rows, $3 of them text: ${*:4}"; local c=(3 $2 1 0 3 $O/bulk 0 $3); [ $1 = small ] || c=(42 $2 1 0 42 $O/bulk 0 $3); env "${@:4}" ./flow.sh run "${c[@]}" | grep --line-buffered -vE "decoded row|^NUDGE"; echo "rc=${PIPESTATUS[0]}"; }
real() { export MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41 TEXT=/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32; }
case $1 in
small) export PICK=0,1,2; run small 64 63 BASE=$O/b-s63 DENSE=1 PLANTS=1; run small 64 63 BASE=$O/b-s63 LATENTS=1 PLANTS=1 LATENT_PLANTS=1; run small 128 127 BASE=$O/b-s127 LATENTS=1 LATENT_PLANTS=1; run small 128 127 BASE=$O/b-s127 LATENTS=1 LATENT_PIECE=64 LATENT_PLANTS=1;;
r64) real; run real 64 63 BASE=$O/b-r63 DENSE=1 PLANTS=1; run real 64 63 BASE=$O/b-r63 LATENTS=1 PLANTS=1 LATENT_PLANTS=1; run real 64 63 BASE=$O/b-r63 LATENTS=1 DENSE=1; run real 64 63 BASE=$O/b-r63 A=today;;
r128) real; run real 128 96 BASE=$O/b-r96 LATENTS=1 LATENT_PLANTS=1; run real 128 96 BASE=$O/b-r96 LATENTS=1 LATENT_PIECE=64 LATENT_PLANTS=1; run real 128 96 BASE=$O/b-r96 A=today;;
esac; echo DONE
