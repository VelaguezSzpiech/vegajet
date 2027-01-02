#!/bin/bash
# Rerun after interruption, never another simulator alongside a live one.
set -euo pipefail
cd "$(dirname "$0")"
exec 8>/srv/dev-bulk/builds/hy41/astra/down/score.lock
flock -n 8 || { echo 'lane simulator busy'; exit 2; }
export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
run(){
 local script=$1;shift
 for attempt in 1 2 3;do
  ../../sim.sh timeout 1800 python3 -B "$script" "$@" && return 0
  rc=$?; [[ $rc == 124 ]] || return "$rc"
  echo "timeout $script; resume from completed, version-keyed cache"
 done
 return 124
}
bash alias7.sh
run fill.py
run replay7.py
run greedy.py g1_bpd/23 g1_bpd/21 g1_bpd/22 g1_pd/16 g1_bpx/23 g1_bpx/21 g1_bpx/22 g1_px/16 g1_bpr/23 g1_bpr/21 g1_bpr/22 g1_bpr/18
run down7.py 768_rs/23 768_rl/21 768_rla/18 768_js/23 768_jl/21 768_jla/18 768_fs/23 768_fl/21
run greedy.py g1_bpy/23 g1_bpy/21 g1_bpy/22 g1_py/16
