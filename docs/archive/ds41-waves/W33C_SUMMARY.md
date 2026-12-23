# W33C — DS41 verify micro-batching (offline)

`VJ_DS41_VERIFY_MICRO_BATCH=1` opts in for M=2–6. Unset or `0` leaves the new object unloaded. The all-rank planner requires valid row bindings and matching scalar symbols and geometry; otherwise existing scheduling applies. The cache key distinguishes the opt-in.

## What the log counts

`setup_replica` probes one token before runtime native cuts, attention pairing, undo copies and template replay. `328 × 6 + 389 = 2357` is a naive expansion, **not** an observed packet count. The supplied aggregate does not identify the live per-tag frequencies. Set `VJ_DS41_VERIFY_MICRO_AUDIT=1` on a cold template to log actual rank-0 `emit_one` counts by tag/symbol and total max-rank packets. Compare identical positions and flags off/on. Cached runs need not re-expand any scalar steps.

Each unpromoted occurrence in `emit_one` produces six packets at M=6 (240 for 40 sites), excluding separate undo copies. Each eligible micro row replaces six with one. The scalar inventory is conditional:

- `rms_quant_pair` (including fast), `rms_quant`, `quant_f32` (aux modes 0–4): new strided row kernels. Tight RMS rows may already batch under FAST_VERIFY. Plain `hc_pre` reuses its native Y grid.
- `csa_rope_ring_fused` + `csa_attn`: reuse the existing guarded causal pair, including position patches and rollback, not independent ring writes across a wrap. Long-context split still requires its separate opt-in. A short eligible pair goes 12 → 2 plus unchanged undo copies.
- `csa_pool`, `csa_fp4` including fast, `csa_score`, `csa_select`, `ring_write`, `ring_fuse`, `csa_rope`, `csa_rope_fused`, `attn_chain`: no new cuts through shared state, append destinations or selection chains.
- `hc_split`, `hc_post`, `hc_pre_fused`, `hc_post_ar_fused`, `hc_boundary_fused`, `hc_attn_boundary_fused`, `f32_to_bf16`, `wo_a`, router/logit variants, trunk GEMVs, head/screen and K7 retain existing promotions or ordered fallbacks. K7 GU/down are not scalar-expander tags. Dual QKV RMS arrival words, Engram/gather and candidate selection/apply are not newly parallelized.

## Verification

TheRock 7.12 gfx906, positional HSACO argument (this checkout has no `--hsaco` option), `--max-vgpr 40 --no-atomics --abi-header ops/kernels/vj_ds41_verify_micro_batch.hpp` plus built scanner and manifest gates: RMS 24 VGPR / aux 27 VGPR, 4524 B total text, no spills, LDS, LDS dword loads or `s_bfe_i64`. Both ELF entries have a single 160-byte by-value argument, 16-byte alignment, 160-byte segment, no hidden tail.

CPU CTest passed: `test_ds41_verify_micro_batch`, `test_ds41_fast_verify`, `test_ds41_verify_batch_attn`, `test_ds41_rms_quant_cpu`. The synthetic three-rank, 40-layer FAST_VERIFY capture uses two padded auxiliary quant sites per layer; the RMS pair was already batched. Per-rank packets off → on: M2 842 → 762; M3 1082 → 922; M4 1322 → 1082; M5 1562 → 1242; **M6 1802 → 1402**. At M6, 480 scalar auxiliary packets became 80; 960 opaque fixture packets remained scalar. BAR0 count stayed 480. CPU checks exercise padded row addressing, RMS emulation (including the fast reference), pure quant known-answer vectors and malformed inputs.

No GPU execution. Live model counts, GPU numerical parity and latency remain unverified.
