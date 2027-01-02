#!/usr/bin/env bash
set -euo pipefail
cd /srv/dev/projects/ds41-iq1m/flow/work
export TMPDIR=$PWD/gtmp HOME=$PWD PYTHONDONTWRITEBYTECODE=1
mkdir -p gtmp obj_cur
I="-Ibuild_cur/generated -I../src -I../src/include -I../src/tools -I/usr/include/libdrm"
CXXF="-std=c++17 -O3 -DNDEBUG -fopenmp -march=znver1 -Wall -Wextra -Wno-unknown-pragmas $I"
CORE_FILES=(
  bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan
  ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight
  hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker
  tokenizer vram_planner
)
TO_BUILD=()
for f in "${CORE_FILES[@]}"; do
  src="../src/core/$f.cpp"
  obj="obj_cur/$f.o"
  if [[ ! -f "$obj" || "$src" -nt "$obj" || ../src/core/ds41_iq1m_flow_m6.hpp -nt "$obj" || ../src/core/ds41_iq1m_kfd_backend.hpp -nt "$obj" || ../src/core/kfd_device.hpp -nt "$obj" || build_cur/generated/hsaco_gates.inc -nt "$obj" ]]; then
    TO_BUILD+=("$src:$obj")
  fi
done
for t in iq_flow_m6_probe iq_prefill_decode; do
  src="../src/tools/$t.cpp"
  obj="obj_cur/$t.o"
  if [[ ! -f "$obj" || "$src" -nt "$obj" || ../src/core/ds41_iq1m_flow_m6.hpp -nt "$obj" || ../src/core/ds41_iq1m_kfd_backend.hpp -nt "$obj" || ../src/core/ds41_iq1m_prefill_engine.hpp -nt "$obj" || ../src/core/ds41_iq1m_prefill_flow_m6.hpp -nt "$obj" || ../src/core/ds41_iq1m_prefill_m6.hpp -nt "$obj" ]]; then
    TO_BUILD+=("$src:$obj")
  fi
done
if (( ${#TO_BUILD[@]} > 0 )); then
  printf '%s\n' "${TO_BUILD[@]}" | xargs -P 4 -I{} bash -c '
    pair="{}"
    src="${pair%%:*}"
    obj="${pair##*:}"
    nice -n19 g++ '"$CXXF"' -c "$src" -o "$obj"
  '
fi
CORE_OBJS=()
for f in "${CORE_FILES[@]}"; do CORE_OBJS+=("obj_cur/$f.o"); done
nice -n19 g++ -o iq_flow_m6_probe_cur obj_cur/iq_flow_m6_probe.o "${CORE_OBJS[@]}" -fopenmp -lpthread -ldl
nice -n19 g++ -o iq_prefill_decode_cur obj_cur/iq_prefill_decode.o "${CORE_OBJS[@]}" -fopenmp -lpthread -ldl
echo "BUILT iq_flow_m6_probe_cur and iq_prefill_decode_cur"
