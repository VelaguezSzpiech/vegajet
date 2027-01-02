#!/bin/bash
# plant.sh   the guard against a quiet fall back to today's experts: a copy of the engine in which one layer (20) keeps _v7_ in the way wide must be refused in the dry run
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/decode3/w-wen; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/engine_wide1; T=$O/plant; mkdir -p $T; set -e
python3 -I - $S/tools/hy41_prefill_engine.cpp $T/plant.cpp <<'P'
import sys
s = open(sys.argv[1]).read(); a = 'check_experts(l, layers, print); return l;'; assert s.count(a) == 1
open(sys.argv[2], 'w').write(s.replace(a, 'if (pf::wide_experts) for (auto& x : l) if (x.layer == 20u && x.kernel == "vj_hy41_pre_up_iq3s_v9_t2") x.kernel = "vj_hy41_pre_up_iq3s_v7_t2"; ' + a))
P
I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; $R/heavy.sh g++ -std=c++20 -O1 -w $I -DVJ_DECODE_CODE=\"0875ce182ba98bf5\" -c $T/plant.cpp -o $T/plant.o; $R/light.sh g++ -o $T/plant $T/plant.o $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
. $W/engine_args.sh; export PAUSE=12; ARMTOK=1920 engine_args 64 arms $T --arm-list exact64,wide,fullwide; rc=0; $R/light.sh timeout 100 $T/plant --dry "${A[@]}" > $T/log 2>&1 || rc=$?
[ $rc != 0 ] && grep -q '^FATAL: experts of layer 20: wrong kernel' $T/log && echo "PASS planted old kernel in layer 20 refused: $(grep '^EXPERTS layer 20: vj' $T/log)" || { echo "FAIL not refused, rc=$rc"; tail -2 $T/log; }
rm -f $T/plant $T/plant.o
