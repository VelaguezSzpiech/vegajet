#!/bin/bash
# run2.sh LOGNAME "LABEL:DIR:NB ..." SHAPES   as run.sh, arms named one by one, newer probe binary
B=/srv/dev-bulk/builds/hy41/kexp; A=""; for t in $2; do IFS=: read -r l d n <<< "$t"; A="$A,$l:$B/hs/$d/nb$n.hsaco:vj_hy41_q8_row1_nb$n:$n"; done
cd /srv/dev/projects/hy41-flash/kexp/work; TAIL=${TAIL:-400} /srv/dev/projects/hy41-flash/card.sh -c ${CARD:-1} -t 120 "$1" -- env HY41_BASE=$B/hs/base/vj_kfd_base.hsaco ITERS=${ITERS:-48} $B/bin/${BIN:-hy41_row1_probe2} --gpu "${A#,}" "$3"
