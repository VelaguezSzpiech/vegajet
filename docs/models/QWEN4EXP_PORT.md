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
| 3 | gfx906 kernels: hyper-connection mix/combine, QSA block selection, PLE gather from host RAM; reuse Ornith GDN / MoE / attention kernels where shapes match; hsaco gate | open |
| 4 | Plugin wiring (`Qwen4ExpModel::prefill/decode_step`), `vegajet run/bench/serve`, TP=3 and per-card workers | open |
| 5 | MTP draft path on GPU, benches vs the llama.cpp baseline on the same rig | open |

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
