#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clattn/work; bash build.sh s3 > build_s3.log 2>&1; echo rc=$? >> build_s3.log
P=/srv/dev/projects/ds41-iq1m
for m in $((0x5f597ffe)) $((0x5f597ffe | 1<<42)); do nice -n19 env VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_FLOW_OPT=$m b/s3/iq --no-fallback --dry /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf $P/dsdense/work/qual6/place/S315_draft240GiB.place $PWD/mod/a2 $P/main/work/t26/in26/test-prose.in 96; echo "mask $m rc=$?"; done > dry_s3.log 2>&1
