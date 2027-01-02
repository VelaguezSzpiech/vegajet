#!/bin/bash
# plant.sh   five planted errors in the way sums must stop the dry run: shared down and kv_a with the piece of full64, q_b of layer 20 in today's kernel, index k with another piece, Engram kv in the kernel of same8
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/plain/diag2; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain/engine_sums1; T=$O/plant; mkdir -p $T; set -e; n=0
python3 -I - $S/tools/hy41_prefill_engine.cpp $T/plant.cpp <<'P'
import sys
s = open(sys.argv[1]).read(); a = 'check_pieces(l, print); return l;'; assert s.count(a) == 1
b = '''{ const char* k = std::getenv("PLANT"); if (k && pf::same_rest) for (auto& x : l) { const std::string w = x.what; pf::DiagKA d{}; if (x.kernel == "vj_hy41_pre_diag_v2") std::memcpy(&d, x.ka, sizeof d);
 if (*k == '1' && w == "shared down") d.chunk[0] = 128u; else if (*k == '2' && w == "qa+gate+kv_a") d.chunk[2] = 256u; else if (*k == '3' && w == "q_b" && x.layer == 20u) { x.kernel = "vj_hy41_pre_gemm_q8"; continue; } else if (*k == '4' && w == "index k") d.chunk[0] = 256u; else if (*k == '5' && w == "engram kv") { x.kernel = "vj_hy41_pre_diag"; continue; } else continue; std::memcpy(x.ka, &d, sizeof d); } } '''
open(sys.argv[2], 'w').write(s.replace(a, b + a))
P
I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; $R/heavy.sh g++ -std=c++20 -O1 -w $I -DVJ_DECODE_CODE=\"0875ce182ba98bf5\" -c $T/plant.cpp -o $T/plant.o; $R/light.sh g++ -o $T/plant $T/plant.o $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
. $W/engine_args.sh; export PAUSE=12; ARMTOK=1920 engine_args 64 arms $T --arm-list exact64,same8,sums8,sums
for k in 1 2 3 4 5; do rc=0; PLANT=$k $R/light.sh timeout 100 $T/plant --dry "${A[@]}" > $T/log$k 2>&1 || rc=$?; if [ $rc != 0 ] && grep -q '^FATAL: pieces' $T/log$k; then n=$((n+1)); grep '^FATAL' $T/log$k; else echo "FAIL plant $k not refused, rc=$rc"; tail -2 $T/log$k; fi; done
[ $n = 5 ] && echo "PASS 5 of 5 planted errors refused"; rm -f $T/plant $T/plant.o
