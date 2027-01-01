#!/bin/bash
# run.sh LOGNAME "ARMDIR ..." SHAPES   one card, all block sizes of the named arm folders
B=/srv/dev-bulk/builds/hy41/kexp; A=""; for d in $2; do for n in 8 12 24; do A="$A,$d:$B/hs/$d/nb$n.hsaco:vj_hy41_q8_row1_nb$n:$n"; done; done
cd /srv/dev/projects/hy41-flash/kexp/work; TAIL=${TAIL:-200} /srv/dev/projects/hy41-flash/card.sh -c ${CARD:-1} -t 120 "$1" -- env HY41_BASE=$B/hs/base/vj_kfd_base.hsaco $B/bin/hy41_row1_probe --gpu "${A#,}" "$3"
