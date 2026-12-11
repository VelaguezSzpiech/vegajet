# Qwen4Exp (Qwen4-35B-A3B) native port

Status: **milestone 1 done (CPU)** — CPU reference forward pass in VegaJet, verified layer by layer against
llama.cpp. GPU kernels are not written yet; nothing here is GPU-verified.

## Why a hand port
The universal GGUF lowering (`ir/lower/gguf_adapter.cpp`) accepts `llama`, `qwen2`, `qwen3moe`, `gpt-oss` only.
`qwen4exp` adds four-stream hyper-connections, QSA sparse attention with a pooled-key indexer, a PLE n-gram hash
embedding (a 160M-row table), a sigmoid-gated DeltaNet variant and its own MTP block. The spec is llama.cpp
`src/models/qwen4exp.cpp` plus `models/delta-net-base.cpp` and the ggml CPU op bodies.

## Milestones
| # | Deliverable | State |
|---|---|---|
| 1 | CPU reference `models/qwen4exp/qwen4exp_ref.*`, tool `vj_qwen4exp_ref`, op unit test `test_qwen4exp_ref_ops`, parity/trace tools | done (CPU) |
| 2 | Long-context check: a prompt with more than 2048 tokens so the QSA indexer actually selects (below 512 complete blocks QSA is dense causal attention) | open |
| 3 | gfx906 kernels (`ops/kernels/vj_qwen4exp.hip`, 14 kernels, gate PASS) + KFD runner `vj_qwen4exp_gpu` (layer split over the cards, PLE gathered from host RAM); QSA block selection still open (dense attention, exact up to 2048 + 3 tokens) | done for <= 2K context; verified on the rig |
| 4 | Plugin wiring (`Qwen4ExpModel::prefill/decode_step`), `vegajet run/bench/serve`, TP=3 and per-card workers | open |
| 5 | MTP draft head on GPU + batched verify (K + 1 tokens per trunk pass, exact FP32 GDN / PLE rollback records) | done; verified on the rig |

## Verification method (milestone 1)
Greedy token parity against llama.cpp is not a usable gate for this model: llama.cpp's own CPU and GPU backends
pick different tokens on the same prompt (step-0 logit gaps differ by up to ~0.9), because small rounding
differences move MoE routing and are amplified through 40 layers of hyper-connections. Verification is therefore
layer by layer:

1. `llama-eval-callback` (llama.cpp CPU build, `-fa off`) dumps every named tensor for a prompt.
2. `VJ_Q4REF_TRACE=<file> vj_qwen4exp_ref <model> --tokens <ids> --n 1 --emulate-ggml-cpu` records the same named
   points (`hc_mixed`, `linear_attn_out`, `attn_output`, `ffn_out`, `l_last`, `result_*`). `--emulate-ggml-cpu`
   rounds matmul activations the way ggml's CPU backend does (q8_0 for Q8_0 weights, bf16 for BF16, f16 for F16,
   and f16 q / softmax for the f16 KV cache).
3. `tools/qwen4exp_trace_compare.py <evalcb.log> <trace>` compares the sums per layer; the `EL` lines compare the
   corner values llama prints.

Result on a 10-token prompt (UD-Q8_K_XL): layer-0 outputs agree to 3-4 decimals for every op type (hc mix exact,
GDN out ±3e-4, MoE out ±3e-4, QSA attention out in layer 3 ±1e-3); the residual drifts to ~1-4 % (sum) by layer 38
with no step at any layer. Free-running greedy decode of the plain f32 reference against llama.cpp GPU: 32/32 on a
math prompt, divergence at a near-tie on the others (the same prompts also diverge between llama.cpp CPU and GPU).

CPU reference speed: ~2 tok/s on 24 threads (it computes from the mmapped quantized rows; it is an oracle).

## gfx906 runner (milestones 3 and 5)
`vj_qwen4exp_gpu <model> --hsaco <dir> --tokens <ids> [--n N] [--mtp K] [--chunk M] [--check-ref]`
- Every pass runs up to `kMaxVerify` = 4 tokens: dense GEMVs dot each weight row with all M token vectors (weights
  streamed once), the recurrent kernels (GDN conv, gated delta step, PLE conv history) walk the tokens in order and
  write the state after each token into FP32 rollback records; `commit(keep)` restores the record of token keep - 1.
  Attention appends KV cells for all M tokens and masks causally per row.
- `--mtp K` (K <= 3): MTP catch-up over the kept tokens (batched), K - 1 chained drafts, one verify pass of K + 1
  tokens, greedy acceptance. Prompts are prefilled 4 tokens per pass.
- `--check-ref` steps the CPU reference in lockstep and compares every row of every pass (also with `--chunk 4`).

Historical rig result (3x MI50, UD-Q8_K_XL, 13/14/13 layer split, 175 W; current rig: `docs/RIG_POLICY.md`): lockstep vs CPU reference 236/236 top-1 (4 prompts);
batched rows of a 4-token pass match to 1e-4; MTP K = 1..3 token-identical to plain greedy on 3 chat prompts x 256
tokens. Decode tok/s (B = 1): plain 33.2-36.3; MTP K=1 39.1-47.3; K=2 31.5-41.6; K=3 24.1-35.6; prefill ~57-60 tok/s.
Acceptance K=1 67-97 %, K=2 43-77 %. K = 1 is the best setting until the routed-expert GEMVs stop scaling with M
(expert union / repacked dot4 kernels).

## Corrupted load data, not a model-file defect (corrected 2026-12-04)
Earlier runs (about 16:30 to 19:14 on 2026-12-04) read `blk.18.ffn_up_exps.weight` expert 248, row 448, Q8_0 block
29 with a NaN f16 scale (0xfe82). Any token routed to that expert in layer 18 turned NaN; MTP verify rows did, which
produced NaN logits, an out-of-range token id and a card page fault before the guard existed.

The published file does **not** contain it:
- **Hash:** both UD-Q8_K_XL parts match Hugging Face's SHA-256 (`fd55f4db...87fa9c7`, `537fac73...db067ba0e`).
- **Bytes on disk:** the scale is 0x0ff8 (0.000486), and a rescan finds 0 non-finite scales.
- **Mechanism:** the bad value came from a corrupted copy in host memory. The host has non-ECC RAM, the page was later
  evicted and re-read from disk, and no MCE, EDAC or disk errors were logged. Details are in
  `docs/qwen4_deep_telemetry_audit.md`.

The guard stays as a corrupt-load detector: the runner and the CPU reference read non-finite scales as 0, log them,
and the runner stops cleanly on a non-finite argmax.

**Consequence for evidence:** suite outputs recorded before the reload (Sprint 1 297fef3, Step 2 cd03dd3) ran on
the corrupted copy. GPU-vs-CPU lockstep stayed meaningful, because both read the same copy, but absolute token
streams from that period are not references; re-record them from a hash-verified load.

