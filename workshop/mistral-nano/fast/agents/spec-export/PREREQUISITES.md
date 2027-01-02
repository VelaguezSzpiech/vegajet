# Prerequisites for Real Mistral 5 Nano Speculative Draft Training (`torchspec-vegajet`)

This converter (`nano_spec_export.py`) prepares aligned, English-only, leakage-audited datasets from existing Mistral 5 Nano `.taps` + `.mtp` captures. **Converting existing `B/bench` files does NOT make real Nano depth-3 QAT training runnable.**

Based on the offline audit in `B/agents/spec-helium/RESULT.md` and direct inspection of `B/bench` and `/srv/dev/projects/torchspec-vegajet`, the following prerequisites must be satisfied before any real Nano QAT run:

## 1. Software / Environment Prerequisites (Converter)
- **Pure-CPU inspection / dry-run / `npz` backend:**
  - Python 3.12+ with `numpy` (works under `/usr/bin/python3` with zero `torch` import).
  - Read-only Tekken tokenizer file `/srv/dev-bulk/builds/m5n/engine/work/tekken.json` (used solely for privacy-safe English checks; no text is ever emitted).
- **TorchSpec `OfflineDataset` (`offline-pt`) backend:**
  - Python with CPU-capable `torch` (and `torchspec` to load/consume via `OfflineDataset`). Present in `/srv/dev/opt/venvs/rocm-kl-lora/bin/python` (`torch 2.8.0+rocm6.3`; `torchspec.offline.dataset` and `torchspec.vegajet.trainer` import cleanly, while `torchspec.data.utils` fails with `ModuleNotFoundError: No module named 'numba'`).
  - Always invoke with `VJ_ALLOW_GPU=0 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""` so no GPU runtime initializes.

## 2. Dataset & Capture Prerequisites (Blocker for Real QAT)
- **Existing `B/bench/*.taps` + `*.mtp` (27 pairs, 1.04 GB) are insufficient for real QAT:**
  - They cover **only 3 unique underlying workloads/questions** (`code`, `edit`, `prose`) repeated across 3 wrapper suites (`original`, `answer`, `public`) and 3 context stops (`8192`, `249984`, `1047552`).
  - Splitting naively by filename, suite, or stop causes severe workload/question leakage across `train`/`eval`.
  - Use them only for format/plumbing checks and offline draft acceptance eval (`fast_drafts.py`).
- **Missing companion target logits:**
  - Existing `B/bench/*.f32` (51 files, `quality.{1..4}`, `stop=249984`, 640 rows each) are **unpaired** with `.taps/.mtp`.
  - No synthetic logits or synthetic last-verified hidden states are created by `nano_spec_export.py` (`has_target_logits=false`, `has_last_verified_tap=false`).
- **What to capture for real QAT:**
  - A diverse multi-hundred-sample **strictly English** corpus across coding, editing/agentic tool loops, reasoning, and prose, with **strictly disjoint workloads/questions** between `train` and `eval`.
  - Paired hidden states (`aux_layer_ids` + post-norm `last_hidden_states`), exact token IDs, assistant-only `loss_mask`, and optional sparse top-k (`k=64`) target logits aligned row-for-row.
  - Note on `mask_mode`:
    - `continuation` (`f"{question_rows},{cont_rows}"`): supervises all 255 captured continuation tokens (`first` + 254 subsequent tokens).
    - `mtp_targets` (`f"{question_rows + 1},{cont_rows - 1}"`): supervises only the 254 tokens predicted by recorded MTP steps (excludes `first`, which came from target prefill).

## 3. `torchspec-vegajet` Blockers (From `spec-helium/RESULT.md`, Not Edited Here)
No fleet or `torchspec-vegajet` edits were made by this lane. Before real Nano QAT:
1. **Fix `vegajet_fleet.yaml` `engines.nano` descriptor mismatches:**
   - `hidden_size`: `4096` -> `3072`
   - `vocab_size`: `131072` -> `262144`
   - `aux_layer_ids`: `[31]` -> `[40]` (or `[3, 12, 21, 22, 32]` for mixer taps + post-norm `head_in` readout `40`)
2. **Real Nano `blk.40` MTP draft adapter & repacker:**
   - Current `MTPDepthDraftModel` is a generic dense GQA SwiGLU stub with flat state keys, not Nano's `blk.40` (`NoPE MQA 16Q/1KV hd=256`, DSA sparse indexer `4 heads hd=128 topk=2048`, 512-expert latent shortcut MoE top-10 `latent=768 hidden=4096`, `routed_scale=3.16`, squared-ReLU tanh clamp `16.0`, score-space `router_biases`, 1 shared expert, `Q8_0` + ggml `MXFP4`).
   - Current `repack.py` (`mtp_safetensors`) is a pass-through stub (no `Q8_0`/`MXFP4` packing or `blk.40.*` key mapping).
3. **Trainer memory & target-logit wiring:**
   - `MTPDepthModel` computes full-vocab `[B, span, 262144]` FP32 logits and softmax for both student and teacher without anchor subsampling or chunking.
   - `trainer.py` does not pass sparse `target` logits (`use_sparse_target_logits` is unused) and does not load GGUF `output_norm.weight` when `last_hidden_states_prenorm=true`.
4. **Verifier-based losslessness gate:**
   - `eval_ab.py`'s offline `token_diffs == 0` compares dataset ground truth against itself; real losslessness requires replay against the actual Nano verifier.
5. **Respect `read_only_workspace: true`:**
   - Always pass an isolated explicit `--out` directory; never edit live Nano workspaces or fleet configs from an experiment lane.
