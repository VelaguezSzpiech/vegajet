#!/bin/bash
# values.sh build | LAYER [POSITION] [log]   CPU values of split_q, one layer a call. Through ../../light.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; export OUT=/srv/dev-bulk/builds/hy41/line; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
if [ "$1" = build ]; then mkdir -p $OUT/keep; for f in send line line_log; do [ ! -f $OUT/emu/$f.o ] || mv $OUT/emu/$f.o $OUT/keep/; done; exec bash tools/hy41_split_build.sh emu; fi
time timeout 400 $OUT/test_split $W "$@"
