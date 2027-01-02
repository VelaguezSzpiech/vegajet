#!/bin/bash
# plant.sh   planted errors in the way rows128 must stop the dry run: 1 q_b of a batch of 128 rows with the piece of 128, 2 layer 20 with the plan that mixes, 3 latents with the pieces of 128 rows, 4 layer 20 with half the tile lists, 5 index k with another piece in a tail of 64
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/plain/rows128; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/plain/engine_rows1; T=$O/plant; mkdir -p $T; set -e; n=0
python3 -I - $S/tools/hy41_prefill_engine.cpp $T/plant.cpp <<'P'
import sys
s = open(sys.argv[1]).read(); a = 'check_pieces(l, print); check_rows128('; assert s.count(a) == 1
b = '''{ const char* k = std::getenv("PLANT"); if (k && pf::rows128) for (auto& x : l) { const std::string w = x.what; pf::DiagKA d{}; pf::MoeKA m{}; pf::LatentV2KA v{}; pf::GemmKA g{};
 if (*k == '1' && batch == 128u && w == "q_b" && x.kernel == "vj_hy41_pre_diag") { std::memcpy(&d, x.ka, sizeof d); d.chunk[0] *= 2u; std::memcpy(x.ka, &d, sizeof d); }
 if (*k == '2' && batch == 128u && w == "plan" && x.layer == 20u) x.kernel = "vj_hy41_pre_plan_mix";
 if (*k == '3' && batch == 128u && w == "latents") { std::memcpy(&v, x.ka, sizeof v); v.chunk_w *= 2u; v.chunks = (v.W + v.chunk_w - 1u) / v.chunk_w; std::memcpy(x.ka, &v, sizeof v); }
 if (*k == '4' && batch == 128u && w == "plan" && x.layer == 20u) { std::memcpy(&m, x.ka, sizeof m); m.cap[2] = 512u; std::memcpy(x.ka, &m, sizeof m); }
 if (*k == '5' && batch == 64u && w == "index k") { std::memcpy(&g, x.ka, sizeof g); g.chunk *= 2u; std::memcpy(x.ka, &g, sizeof g); } } } '''
open(sys.argv[2], 'w').write(s.replace(a, b + a))
P
I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; $R/heavy.sh g++ -std=c++20 -O1 -w $I -DVJ_DECODE_CODE=\"0875ce182ba98bf5\" -c $T/plant.cpp -o $T/plant.o; $R/light.sh g++ -o $T/plant $T/plant.o $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
. $W/engine_args.sh; export PAUSE=12; ARMTOK=1920 engine_args 64 arms $T; Z=(); for ((i=0;i<${#A[@]};i++)); do case ${A[i]} in --repeat) i=$((i+1));; *) Z+=("${A[i]}");; esac; done; Z+=(--rows128 --decode-after 2 --ends 0,1,127)
rc=0; $R/light.sh timeout 100 $T/plant --dry "${Z[@]}" > $T/log0 2>&1 || rc=$?; [ $rc = 0 ] && echo "control without a planted error: passes" || { echo "FAIL control rc=$rc"; tail -2 $T/log0; exit 1; }
for k in 1 2 3 4 5; do rc=0; PLANT=$k $R/light.sh timeout 100 $T/plant --dry "${Z[@]}" > $T/log$k 2>&1 || rc=$?; if [ $rc != 0 ] && grep -qE '^FATAL: (pieces|rows128)' $T/log$k; then n=$((n+1)); echo "$k $(grep -m1 '^FATAL' $T/log$k | cut -c1-200)"; else echo "FAIL plant $k not refused, rc=$rc"; tail -2 $T/log$k | cut -c1-300; fi; done
[ $n = 5 ] && echo "PASS 5 of 5 planted errors refused"; rm -f $T/plant $T/plant.o
