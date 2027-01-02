#!/usr/bin/env bash
# Bottleneck-table (d476e7) micro-arm window: test 4 (launch floor + fused-vs-slab bandwidth) and
# test 1/5 (per-type MUL_MAT cost on gfx906 via llama.cpp's test-backend-ops).
# One bench_record run per arm, wrapper mode. GPU must be free.
# Usage: btnlk_micro.sh <t1|t5|t4>
set -u
ROOT=$HOME/local-ai
cd "$ROOT" || exit 1
IMG=sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c
FB=$HOME/src/llamacpp-gfx906-furnace/build-gfx906
REPO=$HOME/src/llamacpp-gfx906-furnace
NO_REPACK="-e GGML_CUDA_REPACK_Q3_K=0 -e GGML_CUDA_REPACK_Q4_K=0 -e GGML_CUDA_REPACK_Q5_K=0 -e GGML_CUDA_REPACK_Q6_K=0 -e GGML_CUDA_REPACK_IQ=0 -e GGML_CUDA_REPACK_Q4_0=0 -e GGML_CUDA_REPACK_Q8_0=0 -e GGML_CUDA_REPACK_Q5_1=0"
ALL_ON="-e GGML_CUDA_REPACK_Q3_K=1 -e GGML_CUDA_REPACK_Q4_K=1 -e GGML_CUDA_REPACK_Q5_K=1 -e GGML_CUDA_REPACK_Q6_K=1 -e GGML_CUDA_REPACK_IQ=1 -e GGML_CUDA_REPACK_Q4_0=1 -e GGML_CUDA_REPACK_Q8_0=0 -e GGML_CUDA_REPACK_Q5_1=0"

tbops() {   # $1 = run id suffix, $2 = env string, $3 = type filter, $4 = purpose
  local slug; slug=$(printf %s "$1" | tr "A-Z" "a-z")
  local rid="$(date -u +%Y%m%dT%H%MZ)-d476e7-$slug"
  python3 scripts/bench_record.py run --id "$rid" --session d476e7 --kind benchmark \
    --purpose "$4" --engine "$ROOT/run/bench/minexpert" --image "$IMG" \
    --flags "minexpert K=${MINEXPERT_K:-3072} M=${MINEXPERT_M:-1024} n=1 (expert-shaped matvec), MINEXPERT_ONLY=$3, repack env: $2" \
    -- sudo -n docker run --rm --name "minexpert-$1" --device=/dev/kfd --device=/dev/dri --ipc=host \
       --user 1000:1000 --group-add 992 --group-add 44 \
       -v "$FB":/bin-fb:ro -v "$ROOT/run/bench":/bench:ro \
       -e LD_LIBRARY_PATH=/bin-fb/bin:/opt/rocm-6.4.4/lib -e HSA_OVERRIDE_GFX_VERSION=9.0.6 \
       -e MINEXPERT_ONLY=$3 $2 \
       --entrypoint /bench/minexpert "$IMG" ${MINEXPERT_K:-3072} ${MINEXPERT_M:-1024} ${MINEXPERT_ITERS:-200} ROCm0 2>&1 | tail -4
  echo "RUNID=$rid"
}

micro() {   # $1 = run id suffix, $2 = binary, $3 = purpose
  local slug; slug=$(printf %s "$1" | tr "A-Z" "a-z")
  local rid="$(date -u +%Y%m%dT%H%MZ)-d476e7-$slug"
  python3 scripts/bench_record.py run --id "$rid" --session d476e7 --kind benchmark \
    --purpose "$3" --engine "run/bench/$2" -- $ROOT/run/bench/$2 2>&1 | tail -2
  echo "RUNID=$rid"
}

case "${1:-}" in
  t4)
    micro t4-bwm3 bwm3 "Test 4: does fusing the top-10 routed expert slabs (10 x 2.07 MiB, ~20 MiB per layer) into one kernel beat 10 separate per-slab kernels, and what is the empty-kernel launch floor?"
    micro t4-bwm4 bwm4 "Test 4: empty-kernel launch cost on the MI50 - back-to-back, four-stream and dependent-chain - to bound how much of a 22 ms token can be launch overhead"
    ;;
  t1)
    # One run, all IQ1_M/DQ/IQ formats at the same expert shape, every repack switch off (canonical kernels).
    tbops t1-fmt-canonical "$NO_REPACK" "" \
      "Test 1: canonical (unrepacked) expert-shaped matvec cost of IQ1_M vs Q4_0/Q8_0/IQ4_NL (plus Q6_K/IQ3_XXS/IQ2_XS) on gfx906, identical shapes and data for every format"
    ;;
  t5)
    tbops t5-q3k-repack0  "$NO_REPACK" "q3_K" "Test 5: Q3_K MUL_MAT with the furnace repack OFF (canonical Q3_K kernels)"
    tbops t5-q3k-repack1  "$ALL_ON -e MINEXPERT_REPACK=1" "q3_K" "Test 5: Q3_K MUL_MAT with the furnace repack ON (Q3_K stored and run as Q6_K planes) - the delta the table says does not exist"
    tbops t5-iq3xxs-repack0 "$NO_REPACK" "iq3_xxs" "Test 5: IQ3_XXS MUL_MAT, repack OFF (control)"
    tbops t5-iq3xxs-repack1 "$ALL_ON -e MINEXPERT_REPACK=1" "iq3_xxs" "Test 5: IQ3_XXS MUL_MAT with every repack enabled - if IQ3_XXS is not repacked this must equal the control"
    ;;
  t5r)
    for t in q3_K iq3_xxs q6_K Q4_0; do
      tbops "t5-buft-$t-off" "$NO_REPACK" "$t" "Test 5: $t matvec, canonical (repack-off) kernels, weight in the default device buffer"
      tbops "t5-buft-$t-on"  "$ALL_ON -e MINEXPERT_REPACK=1" "$t" "Test 5: $t matvec with the weight placed in the backend's extra (GCN repack) buffer type, as llama's loader does, repack switches on"
    done
    ;;
  t5trace)
    tbops t5-q3k-trace "$ALL_ON -e GGML_CUDA_REPACK_TRACE=1" "q3_K" \
      "Test 5 evidence arm: GGML_CUDA_REPACK_TRACE=1 with the Q3_K repack enabled - does the Q3_K matvec actually take the repacked kernel path?"
    ;;
  *) echo "usage: $0 t1|t4|t5|t5trace"; exit 2 ;;
esac
