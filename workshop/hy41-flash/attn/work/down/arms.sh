#!/bin/bash
# arms.sh DIR... : probe arms of all three formats for these build directories (or DIR/23 for one format)
H=/srv/dev-bulk/builds/hy41/attn/down/hs; o=
for d; do for f in 23 21 18; do case $d in */*) [ ${d#*/} = $f ] || continue;; esac; b=${d%/*}
 case $f in 23) s=iq4xs;; 21) s=iq3s;; 18) s=iq3xxs;; esac
 [ -f $H/$b/down$f.hsaco ] && o="$o,$b$f:$H/$b/down$f.hsaco:vj_hy41_down_row1_$s:$f:1"; done; done; echo "${o#,}"
