#!/bin/bash
# pair.sh LOG LAYERS ROWS CARDS [lost]   today's five launches against engram3 for k rows, real contents, one simulator thread
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en3k; W=/srv/dev/projects/hy41-flash/decode3/work/en3k; log=$W/$1; export TMPDIR=$E PYTHONPATH=$B/decode3/w-en3k/tools OPENBLAS_NUM_THREADS=1
/srv/dev/projects/hy41-flash/sim.sh timeout 7000 python3 -B $B/decode3/w-en3k/tools/hy41_en3_rows_pair.py $B/split9/krow/e%d.txt $B/split9/engg/mod $E/mod/mod/vj_hy41_engram3_rows.hsaco $B/core/dump-first6/en.hyg,$B/core/dump-first6/de.hyg $B/decode3/en3/real "${@:2}" > $log 2>&1; echo "rc=$?" >> $log
