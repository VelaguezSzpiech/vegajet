# W36A — offline verify HC and indexer

Opt in with `VJ_DS41_VERIFY_HC_FUSED=1` and `VJ_DS41_VERIFY_IDX_BATCH=1` on the existing fast verify configuration. The former enables the split AR path; the streaming pre variant uses the existing fast-verify row bindings. FP4 and selection promotion require the fast-misc scalar symbols. Keep batched attention enabled to promote operations between ring write and attention. Defaults stay unchanged.

## What changed

- HC uses 24 dot workgroups and an independent collapse workgroup per token. Only row zero reduces the HC sum of squares. A wrapping arrival counter elects the last dot WG to do Sinkhorn; no grid spin. Collapse uses the previous site's coefficients, computes RMS with float4 loads and rereads the immutable residual to emit quantized output without a global raw row. Each WG checks the preceding AR verdicts before publishing.
- The original pre already used a 25×M grid and vector loads. The 480 KiB estimate counts the residual once, but not the 24 projections, their weights, repeated sum-of-squares work, last-arrival synchronization or 20 dependent Sinkhorn iterations. At M=6 the dot loop alone requests 22.5 MiB before caching. The original split also stored a `[M][5120]` raw row, not a second four-stream residual. These are source observations, not a measured bottleneck attribution.
- CSA kernels reuse the scalar bodies. Batching validates scalar operand rebasing and patches `pos0` on cached replay. Visibility is `(pos0 + m + 1) / source_ratio`. Compressed FP4 stores retain the last writer per group. Stateful pooling loops in one WG; windows revisiting an undo slot stay scalar. No indexer cut separates a scalar ring writer and its consumer.

## Evidence

- CPU CTest: `test_ds41_verify_hc_idx_batch`, `test_ds41_fast_verify`, `test_ds41_verify_ar_post_split` passed. The TP3 40-layer mock captures 926 → 706 packets/rank at M=6 (40 HC and 180 side launches removed), not a live trace. It checks warm/cold scheduling, flag switches, scalar ring fallback, and M=2–6. HC CPU replay max absolute error across widths was 7.16e-7 or less; Q8, Q8_1 and BF16 matched bytewise. CPU side replay covers both FP4 formats, grouped and ungrouped positions, masks, score, selection, pool and a future-key negative control.
- Offline TheRock 7.12 gfx906: `tools/vj_strict_gate.py --max-vgpr 40 --kernarg-map ops/kernels/vj_ds41_verify_hc_idx.abi` passed with the rebuilt CPU gates. No private/SGPR spills, flat operations, LDS-direct dword loads or `s_bfe_i64`. The separate `--audit` returned zero, all drains OK and zero hazards. Both HC entries have advisory low x4/wait flags (0.60 and 0.62); this is not a clean `--require-audit-pass` result.

| Entry | VGPR | LDS B | Code B | Explicit args B |
|---|---:|---:|---:|---:|
| HC mix/collapse | 32 | 72 | 5444 | 152 |
| HC pre stream | 29 | 72 | 5276 | 152 |
| Pool | 23 | 16 | 2604 | 104 |
| Score | 22 | 128 | 1272 | 104 |
| FP4 | 13 | 0 | 3200 | 104 |
| Select | 27 | 19488 | 10008 | 104 |

- No GPU access. Device token parity, rollback under rejected speculation, actual launch counts and latency (including the 5 µs pre and 3.5–4.5 ms/step goals) require coordinator validation before enabling by default.
