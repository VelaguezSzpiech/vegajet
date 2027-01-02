#!/bin/bash
# checks.sh   the list checks of the engine source on lists of 256, 128 and 64 rows, and planted errors. Compiles only that part of the source.
set -euo pipefail; W=/srv/dev/projects/hy41-flash/split/work/rows256; S=/srv/dev-bulk/builds/hy41/split10/w256; O=/srv/dev-bulk/builds/hy41/split10/r256; R=/srv/dev/projects/hy41-flash; F=$S/tools/hy41_prefill_engine.cpp
n=$(grep -n '^static uint32_t next_prefill_tag' $F | cut -d: -f1); { echo '#include <sys/wait.h>'; echo '#include <unistd.h>'; head -n $((n-1)) $F; cat $W/checks_main.inc; } > $O/checks.cpp
$R/heavy.sh timeout 170 g++ -std=c++20 -O1 -w -ffunction-sections -Wl,--gc-sections -I$S -I/srv/dev-bulk/builds/hy41/plain/engine_way31/cmake/generated -I$S/include -I/usr/include/libdrm '-DVJ_DECODE_CODE="x"' $O/checks.cpp -o $O/checks
$R/light.sh timeout 55 $O/checks
