#!/bin/bash
# plant.sh   the guards against a quiet fall back: copies of the engine in which layer 20 keeps one old kernel in the way same8small must be refused in the dry run, each of the four small launches and a joined site, a product; and kv_a with another piece length
W=$(cd "$(dirname "$0")" && pwd); S=/srv/dev-bulk/builds/hy41/ffn/small; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/ffn/engine_small1; T=$O/plant; mkdir -p $T; set -e
# one program, the kernel to put back comes from the environment: PLANT_NEW is renamed to PLANT_OLD in layer PLANT_L
python3 -I - $S/tools/hy41_prefill_engine.cpp $T/plant.cpp <<'P'
import sys
s = open(sys.argv[1]).read(); a = 'check_experts(l, layers, print); check_sites(l, print); check_pieces(l, print); check_small(l, layers, print); return l;'; assert s.count(a) == 1
open(sys.argv[2], 'w').write(s.replace(a, 'if (pf::small_launches) for (auto& x : l) if (x.layer == uint32_t(std::atoi(std::getenv("PLANT_L"))) && x.kernel == std::getenv("PLANT_NEW")) { if (std::strcmp(std::getenv("PLANT_OLD"), "piece")) x.kernel = std::getenv("PLANT_OLD"); else if (!std::strcmp(x.what, "qa+gate+kv_a")) { pf::DiagKA d{}; std::memcpy(&d, x.ka, sizeof d); d.chunk[2] = 256u; std::memcpy(x.ka, &d, sizeof d); } } ' + a))
P
I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; $R/heavy.sh g++ -std=c++20 -O1 -w $I -DVJ_DECODE_CODE=\"0875ce182ba98bf5\" -c $T/plant.cpp -o $T/plant.o; $R/light.sh g++ -o $T/plant $T/plant.o $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
. $W/engine_args.sh; export PAUSE=12; ARMTOK=1920 engine_args 64 arms $T --arm-list exact64,same8,same8small
while read -r l new old; do rc=0; PLANT_L=$l PLANT_NEW=$new PLANT_OLD=$old $R/light.sh timeout 100 $T/plant --dry "${A[@]}" > $T/log 2>&1 || rc=$?
  [ $rc != 0 ] && grep -q "^FATAL: .*" $T/log && ! grep -q 'DRY PASS' $T/log && echo "PASS planted $old in layer $l refused: $(grep '^FATAL' $T/log | cut -c1-120)" || { echo "FAIL $old not refused, rc=$rc"; tail -2 $T/log; }; done <<X
20 vj_hy41_pre_plan_s vj_hy41_pre_plan_v2
20 vj_hy41_pre_router_s vj_hy41_pre_router_v2
20 vj_hy41_pre_query_s vj_hy41_pre_query
21 vj_hy41_pre_index_store_s vj_hy41_pre_index_store
20 vj_hy41_pre_site_mix_v2 vj_hy41_pre_site_mix
20 vj_hy41_pre_diag vj_hy41_pre_gemm_q8
20 vj_hy41_pre_diag piece
X
rm -f $T/plant $T/plant.o
