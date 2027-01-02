#!/bin/bash
set -eu
export HY_BUILDS=/srv/dev-bulk/builds/hy41 OPENBLAS_NUM_THREADS=1 HY_GGUF_DIR=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs HY_DRAFT_BF16=/srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors HY_DRAFT_Q8=/srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors
S=../src/tools/hy41_climb
run(){ local tool=$1;shift; for v in "$@"; do echo "ARM $v"; python3 -B ${S}_$tool.py "$v"; done; }
case $1 in
ff) run fo fbase f216 f332 f432; bash fo-confirm.sh f216 f332 f432; python3 -B ${S}_fo_check.py f216 f332 f432; run val lbase l351 l451; run rmq rbase r378 r479; run in ibase i296 i396 i496;;
draft) bash ap-confirm.sh inner a5 b3; run ap a0 b0 a1 b1 a4 a21 b23; run df qbase q0 q1 q4 q5 q132;;
exp) for order in 0123 3210; do export ROW_ORDER=$order; for v in base d8 t2 d5 t208;do echo "ARM $v $order"; python3 -B ${S}_down.py "$v" 23; python3 -B ${S}_score.py "$v";done;done; unset ROW_ORDER; for v in gbase23 gbase21 gbase22 gbase18 gbase16 g2317 g2117 g2220 g1817 g1624 g1620 g2132; do echo "ARM $v"; f=${v#gbase}; [[ $f != "$v" ]] || f=${v:1:2}; python3 -B ${S}_gu.py "$v" "$f";done;;
out) run out obase o495 o390 o290 o44 o45 o411 o412 o312 o212 o311 o211 o350 o470 o472 o477 o491;;
esac
