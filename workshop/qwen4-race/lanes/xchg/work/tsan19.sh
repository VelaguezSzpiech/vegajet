#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O VJ_Q4_MAX_ROWS=96 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_GTT_VERIFY=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1
ulimit -c 0
nice -n 19 g++ -std=c++20 -O1 -g1 -fno-omit-frame-pointer -fsanitize=thread -no-pie -I$O/headers -Isrc -I$R/include $O/record19.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $O/tsan19
TSAN_OPTIONS=halt_on_error=1 nice -n 19 taskset -c 6-8 $O/tsan19
