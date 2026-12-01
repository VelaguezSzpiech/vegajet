#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-205 hardware follow-up, NOT evidence of a schema-2 GPU backend.
# Checked GGUF-to-ModelDesc adaptation + stateless CPU prefill are implemented.
# Schema-2 GPU binding must land before these jobs can qualify GPU execution.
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
tools/rig_queue.sh --cards 0 --label VJ-205-gptoss -- "$VJ205_GPTOSS_JOB"
