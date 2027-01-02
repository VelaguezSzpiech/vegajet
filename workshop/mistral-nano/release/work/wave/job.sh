#!/bin/bash
set -euo pipefail
gpuq verify
wave=$(cd "$(dirname "$0")" && pwd)
cd "$wave/../full"
trap 'if [[ -n ${server:-} ]]; then kill -TERM "$server" 2>/dev/null || true; wait "$server" || true; fi' EXIT
phase(){
 local name=$1
 shift
 ! curl -sf http://127.0.0.1:8137/v1/models >/dev/null || exit 1
 echo "$name $(date +%s)"
 python3 -B ../../src/tools/m5n/nano.py serve --swarm --metrics --share-prefix --retain-two --draft-map "$wave/freq64.ids" --engine "$wave/vj_m5n_engine" --prefix-cache "$@" &
 server=$!
 for i in {1..360}; do
   kill -0 "$server" || exit 1
   if curl -sf http://127.0.0.1:8137/v1/models >/dev/null; then
     python3 -Bu "$wave/bench.py" "$name"
     kill -TERM "$server"
     wait "$server" || [[ $? == 143 ]]
     server=
     echo "end $name $(date +%s)"
     return
   fi
   sleep 1
 done
 exit 1
}
if [[ ${1:-} == soak ]]; then
 phase soak --wide-verify
else
 phase save --save-prefix >"$wave/save.log" 2>&1
 grep -E 'prefix snapshot saved|^direct|cards released' "$wave/save.log"
 grep -q 'prefix snapshot saved' "$wave/save.log"
 phase restore --wide-verify >"$wave/restore.log" 2>&1
 grep -E 'prefix snapshot loaded|^turn |^exact|cards released' "$wave/restore.log"
fi
