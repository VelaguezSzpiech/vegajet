#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-205 hardware follow-up, NOT evidence of a schema-2 GPU backend.
# Checked GGUF-to-ModelDesc adaptation + stateless CPU prefill are implemented.
# Schema-2 binding now exists in ir/gpu: F32 dense/MoE, explicit packed Q8/Q4
# Linear overrides, lifetime-planned arena and synchronous KFD executor.
# MANUAL_RUN.sh J5a / VJ-204-ir-bind queues a no-model synthetic dense GPU smoke
# (finite FP32 logits max_abs_err <=1e-3). GPU execution is not yet observed.
# The two real-model executables named below now exist as build outputs of the
# gfx906 build (cmake/lanes/vj205.cmake):
#   VJ205_DENSE -> build/gpu-gfx906/test_vj205_dense_gpu
#   VJ205_MOE   -> build/gpu-gfx906/test_vj205_moe_gpu
# MANUAL_RUN.sh runs both through `q --cards 0 ...` with VJ_GPU_DEVICES=0 after
# J5a (steps VJ205_DENSE and VJ205_MOE). Each driver loads only its compared block
# of $VEGAJET_MODEL_PATH, runs the independent CPU IR reference, binds the same
# schema-2 graph through the KFD executor, and compares FULL-vocabulary logits at
# every teacher-forced token position: cosine >= 0.9999 and max_abs <= 1e-5 at
# every position, all finite, shapes checked. The JSON report keeps every
# position's numbers and the model digest. Nothing here observed a GPU run yet;
# no result of these jobs is claimed.
# Attention explicitly opts into FP16 KV; CPU dense fixture F32 drift is 0.00108057,
# so this is not a claim of full-model FP32 or frozen-oracle bit-exact parity.
# Missing GPU semantics still reject: scaled/partial RoPE, sinks/windows, GPT-OSS
# activation/routed bias, native MXFP4 and persistent KV/state. Real-model jobs
# below must not skip those operations or substitute a successful CPU run.
# Supply executable job scripts from the rig integration harness; each script
# must load its real model, lower through universal::lower::lower_model, compare
# teacher-forced full-vocabulary logits at identical token positions against the
# frozen legacy engine, and exit nonzero on any failed criterion below.
set -euo pipefail
build="${VJ205_BUILD:-build-lane}"
# CPU preflight must pass: five RoPE types beyond original context and tiny
# GGUF files -> CLI -> full NumPy logits (absolute error <= 1e-4).
ctest --test-dir "$build" -R '^(vj_ir_rope_scaling|vj_ir_gguf_cli)$' --output-on-failure --no-tests=error
[[ "${VJ205_CPU_ONLY:-0}" == 1 ]] && exit 0
: "${VJ205_DENSE_JOB:?set executable dense real-model lowering/parity job}"
: "${VJ205_MOE_JOB:?set executable MoE real-model lowering/parity job}"
: "${VJ205_GPTOSS_JOB:?set executable source-MXFP4 real-model lowering/parity job}"
for job in "$VJ205_DENSE_JOB" "$VJ205_MOE_JOB" "$VJ205_GPTOSS_JOB"; do
    [[ -x "$job" ]] || { printf 'Missing parity job executable: %s\n' "$job" >&2; exit 2; }
done
# All jobs: finite full logits, cosine >=0.9999 at EVERY position, model/source
# quant digests + max/mean error, no spills, no >1% performance regression, and
# zero UE/DE ECC deltas. Preserve the queue JSON and activation mismatch trace.
# Dense: Llama/Qwen GQA, causal prefill and decode, tied/untied heads.
tools/rig_queue.sh --cards 0 --label VJ-205-dense -- "$VJ205_DENSE_JOB"
# MoE: Qwen3/Mixtral, forced expert routes, top-k normalization policy, no double weighting.
tools/rig_queue.sh --cards 0 --label VJ-205-moe -- "$VJ205_MOE_JOB"
# GPT-OSS: source MXFP4 (no Q4/Q8 repack), real RoPE scaling, attention sinks,
# and full/sliding layers with positions before/at/after the window boundary.
# VJ205_GPTOSS stays a documented SKIP: there is no gpt-oss model on disk, and the
# schema-2 VM refuses source MXFP4, attention sinks/sliding windows, the gpt-oss
# activation and routed expert bias, so a job could only fail closed today.
tools/rig_queue.sh --cards 0 --label VJ-205-gptoss -- "$VJ205_GPTOSS_JOB"
