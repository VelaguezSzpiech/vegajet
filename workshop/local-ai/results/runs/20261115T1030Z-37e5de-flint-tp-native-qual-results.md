# Flint TP-AMAX native qualification results (session 37e5de, 2026-11-15)

Release: $MNT/h/ai-runtime-work-59afbb/mi50-native-engine/releases/20261115T095627Z-tp-633272
Source: pinned llama.cpp e574a17b062be51b98e239ccd3d3743e3d902333 + flint-tp-amax.patch (opt-in AMAX max collective)
Model: flint-UD-Q4_K_XL.gguf sha256 63c2ecc461ca545134b670c660e76fa20f47240f8d39b6510bfd21c4dd6e072f
Env: native (no Docker in serving path), fp32-exact SUM wire (GGML_CUDA_AR_BF16_THRESHOLD=0), c=32768, f16 KV, -fa on, 150 W cap, 170 s bound per run, guard active throughout

## GPU operator test (test_meta_amax.sh --gpu, both MI50s)
7/7 PASS. Fixes applied during qualification:
1. ggml-cuda.cu allreduce nbytes hard-assert -> graceful reject (uneven shards now take generic fallback; provenance fixes/2026-11-15-allreduce-nbytes-graceful-reject.md)
2. SUM deficit (89088 vs 89090, exactly 2.0) root-caused: upstream allreduce FP32->BF16 wire round-trip (GGML_CUDA_AR_BF16_THRESHOLD default 1, "matches NCCL"). Partials 43008+46082 -> bf16 43008+46080 = 89088. NOT a patch bug; disabled for exact-precision qualification (fixes/2026-11-15-gpu-operator-test-findings.md). Diagnostic env gate GGML_META_NO_FAST_ALLREDUCE kept.

## Real-weight qualification arms (correctness smoke: chat/JSON/tool-schema kit smoke + exact-response)
| Arm | Decode t/s | Prefill t/s | Correctness |
|---|---|---|---|
| single-card control (prior runs 0310Z) | 56.5-58.6 | 416 | smoke 3/3 |
| dual-layer | 57.2 (17.47 ms/tok, 500 tok) | 160.9 | smoke 2/2 + exact-response EXACT |
| dual-tp (TP-AMAX) | 43.96 (22.75 ms/tok, 500 tok) | 87.9 | smoke 2/2 + exact-response EXACT (identical string to dual-layer) |
| dual-layer + ngram lookup (n=4,m=4) | 55.72 (17.95 ms/tok, 500 tok) | 29.6 (spec init overhead) | output OK; acceptance 3/493 calls, mean acc len 1.56 |

## Verdicts
- dual-layer: correct, statistically equal to single-card short-context (57.2 vs ~58); the earlier "slower at depth" finding stands.
- dual-tp: CORRECT on real weights (the AMAX blocker is genuinely fixed; parity string identical) but ~23% slower than layer split: the generic peer-copy butterfly stages through pinned host memory per layer. Optimization target for the external session: direct P2P HIP collective or RCCL; note PCIe asymmetry <pci-48> x16 (~15.76 GB/s) vs <pci-45> x8 (~7.88 GB/s).
- lookup speculation: REJECTED for generation workload (55.72 vs 57.2 no-spec; acceptance too low on prose). Candidate only for copy-heavy agentic traffic (file re-emission), untested there.
- Production profile unchanged: SINGLE CARD remains the best Flint profile (~58 t/s). Second card = VRAM headroom (Q5/Q6 later).
- bf16 wire round-trip: available as explicit labeled precision/perf tradeoff arm later.

Logs: $HOME/local-ai/run/mi50-tuning-duallayer-101711Z, mi50-tuning-dualtp-102007Z, mi50-tuning-duallayer-lookup-102249Z (server.log each), /tmp/flint-*-37e5de.log, /tmp/meta-amax-gpu-fp32wire.log
