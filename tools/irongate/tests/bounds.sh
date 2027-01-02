#!/bin/bash
# bounds.sh: accesses behind the end of a buffer: warning inside its last page, failure beyond
cd "$(dirname "$(readlink -f "$0")")"; [ bounds -nt bounds.cpp ] || hipcc -O2 --offload-arch=gfx906 -o bounds bounds.cpp 2>/dev/null; bad=0
t() { out=$(SIM_WORKERS=2 python3 ../record.py --summary ${TMPDIR:-/tmp}/b$$.json -- ./bounds $1 2>&1); rc=$?; rm -f ${TMPDIR:-/tmp}/b$$.json; if [ $rc = $2 ] && { [ -z "$3" ] && ! grep -q WARNING <<<"$out" || { [ -n "$3" ] && grep -q "$3" <<<"$out"; }; }; then echo "PASS $4"; else echo "FAIL $4 (rc $rc)"; echo "$out" | tail -5; bad=1; fi; }
t 0 0 "" "exact buffer: no word"
t 1 0 "touch.*writes behind the end of a buffer: 4 bytes" "one word written behind the end: warning"
t 2 0 "look.*reads behind the end of a buffer: 4 bytes" "three words read behind the end: warning"
t 3 70 "outside memory" "next page: failure"
t 4 0 "a copy writes behind the end" "host copy one word too long: warning"
t 5 97 "past the end of its allocation" "host copy into the next page: stop"
exit $bad
