#!/bin/bash
# pair.sh LOG LAYERS POSITIONS CARDS [kv]   today's kernels against engram3, real contents
B=/srv/dev-bulk/builds/hy41; l=$1; shift
./go.sh $l python3 -B $B/decode3/w-en3/tools/hy41_en3_pair.py ${DUMP:-$B/decode3/en2/dump-base} $B/draft2/eng16/mod ${MOD:-$B/decode3/en3/mod/vj_hy41_engram3.hsaco},$B/draft2/eng16/mod/vj_hy41_engram2.hsaco $B/core/dump-first6/en.hyg $B/decode3/en3/real "$@"
