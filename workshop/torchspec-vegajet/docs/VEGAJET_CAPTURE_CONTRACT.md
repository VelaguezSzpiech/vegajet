# VegaJet Universal Offline Capture Contract for TorchSpec

This document specifies the minimal, descriptor-driven capture contract between any VegaJet inference engine (DeepSeek-V4.1-Flash, Hy4.1 Flash, Qwen4-35B-A3B, Mistral 5 Nano) and `torchspec-vegajet`'s offline replay dataset (`OfflineDataset`, schema `version: 1` `pt`).

## 1. Zero-C++-Change Paths (Already Supported Today)

VegaJet already ships three binary dump formats that `torchspec-vj capture` ingests directly with **zero C++ modifications**:

1. **`VJHS` (`--dump-hidden FILE.vjhs`, `ornith_gpu.cpp` / `dflash_diff.py`)**:
   - Header: `"VJHS"` (4B) + `u32 version=1` + `u32 n_tokens` + `u32 n_states` + `u32 D`
   - Payload: `i32 ids[n_tokens]` + `f32|f16 hidden[n_tokens, n_states, D]`
   - `torchspec-vj capture --vjhs dump1.vjhs ...` slices the descriptor's `aux_layer_ids` + final hidden state into TorchSpec's `samples/<sha1>.pt`.
2. **`ds41-dump-hidden/1` (`--dump-hidden FILE.npz`, `core/ds41_dump_hidden.cpp`)**:
   - Uncompressed `.npz` with `tokens` (`int32 [n]`), `h_layer_<L>` (`float32 [n, D]`), and optional `h_layer_<L>_decode<k>`.
   - `torchspec-vj capture --npz dump1.npz ...` extracts the exact `aux_layer_ids` (e.g. `[37, 38, 39]` for DS4.1 DSpark) + final layer state.
3. **`VJLG v1` (`--dump-logits FILE.vjlg`, `core/vjlg_dump.cpp`)**:
   - Header: `"VJLG"` (4B) + `u32 version=1` + `u32 n_rows` + `u32 vocab`
   - Payload: `f32 logits[n_rows, vocab]`
   - Optional companion `--vjlg` flag stores exact sparse top-k (`k=64`) target logits from the running quantized/overlay VegaJet binary alongside hidden states so L1/KL distillation matches quantized/Unbound output distributions without target-head drift.

## 2. Minimal Descriptor-Driven Batch Capture Extension (Optional C++ Phase)

When an engine binary does not yet support dumping hidden states over a multi-conversation JSONL file in a single model load (avoiding repeated model reload overhead across 200–1,000 English chats), extend its `--dump-hidden` path with one descriptor-driven batch flag (no model-name branches):

- CLI: `--dump-hidden-batch INPUT.jsonl --dump-hidden-dir OUT_DIR --dump-layers L0,L1,... [--dump-last-hidden] [--dump-topk-logits 64]`
- Input JSONL row: `{"id": "<str>", "token_ids": [int, ...], "loss_mask_rle": "0,128,1,64", "split": "train"|"eval"}`
- Output per row in `OUT_DIR`: one `VJHS` or `ds41-dump-hidden/1` `.npz` file named `<id>.npz` (plus optional `<id>.topk.npz`), immediately convertible via `torchspec-vj capture --npz OUT_DIR/*.npz --engine <id> --out <dataset_dir>`.
- Safety guarantees:
  - Runs prefill-only over the actual running quantized/overlay weights (zero target-weight modification).
  - Respects `/etc/workstation/llm-thermal.conf` pause gates (`88 °C` junction / `71 °C` HBM) and `gpuq` leases.
  - Strictly English workloads (`language: "en"`): coding, agentic tool loops, long reasoning, general prose.

## 3. Deployed Draft Repack Contracts

| Engine | Repack Format | Exact Binary Contract | Verification Gate |
|---|---|---|---|
| **Hy4.1 Flash** (`hy41`) | `hy41_dfly21_q8` | 91-key safetensors (`model.dfly_layers.*`): ggml `Q8_0` (`FP16 scale + 32 int8 = 34B/block`, stored as `U8 [rows, cols/32*34]`) for 2D matrices, BF16 for norms/gates/sinks/`slot_scale`/`confidence_head.proj.weight`/`logit_correction.out_proj.weight` (bit-exact with `hy41_dfly_q8.py`). Drop-in for `hy41_flash --draft-q8`. | `repack --verify` + paired `base -> cand -> base` A/B gate (`0` token diff) |
| **DeepSeek-V4.1-Flash** (`ds41`) | `ds41_dspark_overlay` | 23-plane safetensors (`core/ds41_dspark_draft_overlay.hpp`): `mtp.0.main_proj`, `mtp.{0,1,2}.attn.wq_a` in `F8_E4M3` + 32×32 `F8_E8M0` scales + 15 BF16 norms/confidence planes. Drop-in via `VEGAJET_DSPARK_DRAFT_OVERLAY=<path>`. | `verify_ds41_dspark_overlay()` + paired A/B gate (`0` token diff) |
| **Qwen4-35B-A3B** (`qwen4`) | `dflash2_serving` | TorchSpec DFlash2 serving `config.json` + `model.safetensors` (low-concurrency N ≤ 8 interactive profile). | `repack --verify` + paired A/B gate |
| **Mistral 5 Nano** (`nano`) | `mtp_safetensors` | Pure-PyTorch unrolled depth-3 MTP safetensors *(workspace read-only; never auto-deployed)*. | Isolated eval only |
