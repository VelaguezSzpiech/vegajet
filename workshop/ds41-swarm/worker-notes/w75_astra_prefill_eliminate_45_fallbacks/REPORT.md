# W75 — 40-layer Recipe D prefill, TP3, M=256

**12,800 → 1,070 packets per rank (−91.64%); 592 → 80 BAR0 collectives.** The extra 512 were Engram all-gathers, not reductions. The actual AllReduce count was 80 both times. All three ranks matched. This is CPU dispatch evidence, not a throughput or live token-parity result.

| Rank | Before packets | Before BAR0 | After packets | After BAR0 |
|---|---:|---:|---:|---:|
| 0 | 12,800 | 592 | 1,070 | 80 |
| 1 | 12,800 | 592 | 1,070 | 80 |
| 2 | 12,800 | 592 | 1,070 | 80 |

## What changed

There were **46** scalar sites, not 45. Removing their 11,776 packets leaves 1,024 unchanged. Replacing them takes 46 packets: 40 WqB GEMMs, two Engram quantizations, two Engram GEMMs and two gate/injection launches.

* **WqB: 10,240 → 40.** The plan reserved 49,152 bytes for each Q row on all ranks. TP3 actually has 24/16/24 heads, so the middle rank writes only 32,768 bytes. Its failure of the compact GEMM check forced all three ranks to emit M scalar GEMVs. `core/vm_engine.cpp` uses the rank-local pitch throughout WqB → RoPE → CSA for that layer’s named dataflow value, without shrinking the allocation or globally changing other users of a recycled VA. The replay checked each half-chunk's Q pointer and stride on every rank, not just counts.
* **Engram layers 1 and 14: 1,536 → 6.** The sharded KV projection had a padded local output and required an FP32 peer gather before gating. `core/vm_lower_ds41.cpp` selects replicated KV weights when both fast prefill and batch trunk are enabled. The existing compact projection path now works; `core/ds41_prefill_trunk.hpp` validates compact HC/KV planes and repacks the existing 36-byte Engram ABI for 4×M workgroups. The gather is eliminated at plan construction, never skipped on sharded weights. The replay checked that each gate consumes the full projection output. No BAR0 protocol or kernel change.
* **Tradeoff:** the planner's aggregate weight ledger rises from 83.69 to 84.17 GiB (about 0.16 GiB more per rank on average). The 30.5 GiB/rank mock arena fit at ctx=2048. The same plan also uses replicated Engram for subsequent decode, overriding the sharding toggle in this mode. Check live memory at the deployment context and decode latency before adoption. Host Engram lookups/uploads still iterate over tokens; this removes serial GPU dispatches, not all host loops.
* Compression, indexer, WO, router, RMS and CSA were already batched. The two 128-row ring passes per layer preserve causal window lifetime. The remaining 80 collectives are 40 HC-boundary and 40 grouped-MoE reductions. The capture checks nonzero VA, SYSTEM scope, increasing epochs, grid and ≤64 tiles; existing M=256 dispatches use 64 tiles.

## Evidence and reproduction

`prefill_zero_fallbacks.patch` is relative to the **working files**, including the pre-existing untracked trunk header, not HEAD. `bash patch.sh` compares the five bases against the source tree read-only, checks forward application in `orig/` and reverse application in `snap/`. Apply from the matching repository root with `git apply /path/to/prefill_zero_fallbacks.patch`. All work here is local to this staging directory.

`bash verify.sh` is the reproduction driver. `capture.cpp` uses production `open_and_plan`, executor, `VmEngine::create` and `prefill_chunk_ds41` with promoted defaults, TP3, all 40 layers, no MTP, ctx=2048, position 0, 256 token IDs of 1, body only. Pack: `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d`. Flags: `VJ_DS41_FAST_PREFILL=1 VJ_DS41_BATCH_TRUNK=1 VJ_DS41_PREFILL_M=256 VJ_DS41_PREFILL_TRACE=1`. The recording MockBackend supplies synthetic peer addresses, discards uploads and returns zero readbacks; large weight upload is disabled for this replay. It uses the real pack layout and host Engram reader, **not** GPU computation. `before.log` and `final.log` contain engine counters and independent submission totals. `tag.py` adds attribution only to temporary engine copies; their packet streams matched the uninstrumented captures exactly. `before.packets.tsv` and `after.packets.tsv` contain every rank-0 packet, grid, BAR0 flag, epoch, launch index, layer, owner tag, first role and kernarg size. `audit.py` checks totals and builds the tables below.

### CPU checks

* `test_ds41_prefill_trunk`: exit 0 (`trunk_final.log`), including missing-rank and padded-router fallback controls. `test_ds41_prefill_safety`: exit 0 both hermetic (`safety_cpu.log`) and with Recipe D as the optional pack (`safety_checked.log`, `safety_checked.status`). Synthetic M=16 + tail 5 versus serial: 21 tokens bit-exact, maximum difference 0. The optional **two-layer** real-weight upload tests passed all three K7/HC variants. This does not prove numerical parity of the full 40-layer M=256 path.
* The optional test initially allocated all 40 expert banks in an 8 GiB two-layer fixture. `models/ds41_pack_binder.cpp` now selects the same blocks for experts as for non-experts. Full-plan packets were unchanged by this fix. The test mock now models 60 CUs and a full peer aperture so M=6 verify has dedicated RX banks without starving M=16 prefill. The stale test expectation for a scalar K7 post was replaced by checks for **zero** scalar posts, exact batched count, per-rank in-place M=16 D=5120 posts and correct geometry. The fixture respects `TMPDIR`. No production preflight check was relaxed. Earlier failed runs are under `diagnostics/`.
* `test_ds41_pack_binder`: OK (`binder.log`); `test_ds41_prefill_m256_oracle`: PASS for grouped MoE M=128/256/512 and ABI/CSR controls (`oracle.log`); privacy audit PASS (`privacy.log`).

### Kernel review

No HSACO was changed. `bash gate.sh` passed `vj_strict_gate.py --max-vgpr 64` with the captured host ABI map and manifest checks (`strict.log`). **Exception to a no-FLAT policy:** the existing `vj_vm_batch_ops.hsaco` requires `--allow-flat` for its BAR0 kernel (18 FLAT operations); the unqualified gate rejects it. No such allowance for other objects. `python3 -B audit.py` verified all 26 emitted symbols: max 59 VGPR, zero scratch and SGPR/VGPR spills, wave64, zero `s_bfe_i64`, matching ELF ABI, max LDS 20,744 B, max per-entry text 10,008 B. The existing multi-entry VM GEMM and batch-ops objects exceed 24 KiB **aggregate** text (31,920 / 49,476 B); these are not new objects or whole-object size passes.

W74 review: no `vj_mla_flash_prefill` dispatch appears; swapping that object would not affect this trace. The Q8 64×64 kernel runs 19 times both ways, so swapping it cannot remove the serial launch sites. W74 flags a separate correctness issue: the snapshot Q8 source adds the suboffset in both `wbase`/`xbase` and `koff`. Validate W74’s corrected Q8 separately against scalar results before live use; no W74 object was substituted here. M=512 splitting increases the number of AR packets and does not address the M=256 fallbacks. No GPU timing or 10× speedup is inferred.

## Exact rank-0 breakdown

| Rank 0 symbol | Before | After | VGPR after |
|---|---:|---:|---:|
| `vj_ds41_engram` | 512 | 2 | 18 |
| `vj_ds41_engram_gather` | 512 | 0 | — |
| `vj_ds41_fp4_row_fast_m` | 32 | 32 | 13 |
| `vj_ds41_hc_post` | 80 | 80 | 16 |
| `vj_ds41_hc_pre` | 1 | 1 | 14 |
| `vj_ds41_hc_pre_fused` | 80 | 80 | 40 |
| `vj_ds41_idx_score_m` | 16 | 16 | 22 |
| `vj_ds41_idx_select_fast_m` | 16 | 16 | 27 |
| `vj_ds41_pool_m` | 4 | 4 | 23 |
| `vj_ds41_trunk_gemv_b` | 10752 | 0 | — |
| `vj_ds41_verify_csa_attn_m` | 80 | 80 | 40 |
| `vj_ds41_verify_rms` | 4 | 4 | 24 |
| `vj_ds41_verify_rms_pair` | 40 | 40 | 24 |
| `vj_ds41_verify_rope_ring_long_m` | 80 | 80 | 30 |
| `vj_ds41_verify_router_logits` | 40 | 40 | 32 |
| `vj_mla_olora_w4_v2` | 40 | 40 | 38 |
| `vj_prefill_gemm_q8_64x64_kernel` | 19 | 19 | 59 |
| `vj_prefill_moe_q3_combine` | 40 | 40 | 9 |
| `vj_prefill_moe_q3_dn8` | 40 | 40 | 51 |
| `vj_prefill_moe_q3_dns8` | 40 | 40 | 49 |
| `vj_prefill_moe_q3_gu8` | 40 | 40 | 55 |
| `vj_prefill_moe_q3_prep` | 40 | 40 | 13 |
| `vj_router_sqrtsf_topp_r3k6` | 40 | 40 | 15 |
| `vj_vm_batch_ar_kernel` | 80 | 80 | 25 |
| `vj_vm_gemm_q4_kernel` | 48 | 88 | 33 |
| `vj_vm_gemm_q8_kernel` | 0 | 1 | 30 |
| `vj_vm_gemm_w4a8_lds_kernel` | 80 | 81 | 51 |
| `vj_vm_quant_batch_kernel` | 44 | 46 | 21 |
| **Total** | **12,800** | **1,070** | |

### Outer dispatch groups

Owner is the plan launch entering emission. Ring groups include index and CSA packets; K7 groups include the down epilogue and AR. Role is the first role of that group, not necessarily every subpacket’s weight.

| Owner tag | First role | Symbol | Before | After |
|---|---|---|---:|---:|
| `csa_pool` | `attn_comp_norm.weight` | `vj_ds41_pool_m` | 4 | 4 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_fp4_row_fast_m` | 32 | 32 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_idx_score_m` | 16 | 16 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_idx_select_fast_m` | 16 | 16 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_verify_csa_attn_m` | 80 | 80 |
| `csa_rope_ring_fused` | `-` | `vj_ds41_verify_rope_ring_long_m` | 80 | 80 |
| `engram` | `engram_q.weight` | `vj_ds41_engram` | 512 | 2 |
| `engram_kv_gather` | `-` | `vj_ds41_engram_gather` | 512 | 0 |
| `hc_boundary_fused` | `-` | `vj_ds41_hc_post` | 40 | 40 |
| `hc_boundary_fused` | `-` | `vj_ds41_hc_pre_fused` | 40 | 40 |
| `hc_boundary_fused` | `-` | `vj_vm_batch_ar_kernel` | 40 | 40 |
| `hc_pre` | `-` | `vj_ds41_hc_pre` | 1 | 1 |
| `hc_pre_fused` | `-` | `vj_ds41_hc_pre_fused` | 40 | 40 |
| `k7_gu` | `-` | `vj_ds41_hc_post` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_combine` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_dn8` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_dns8` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_gu8` | 40 | 40 |
| `k7_gu` | `-` | `vj_prefill_moe_q3_prep` | 40 | 40 |
| `k7_gu` | `-` | `vj_vm_batch_ar_kernel` | 40 | 40 |
| `quant_f32` | `-` | `vj_vm_quant_batch_kernel` | 4 | 4 |
| `rms_quant` | `indexer.k_norm.weight` | `vj_ds41_verify_rms` | 4 | 4 |
| `rms_quant_pair` | `attn_q_a_norm.weight` | `vj_ds41_verify_rms_pair` | 40 | 40 |
| `router` | `exp_probs_b.bias` | `vj_router_sqrtsf_topp_r3k6` | 40 | 40 |
| `router_logits` | `ffn_gate_inp.weight` | `vj_ds41_verify_router_logits` | 40 | 40 |
| `trunk_gemv` | `attn_comp_gate.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 3 | 3 |
| `trunk_gemv` | `attn_comp_kv.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 4 | 4 |
| `trunk_gemv` | `attn_o_b.weight` | `vj_vm_gemm_q4_kernel` | 40 | 40 |
| `trunk_gemv` | `attn_o_b.weight` | `vj_vm_quant_batch_kernel` | 40 | 40 |
| `trunk_gemv` | `attn_q_b.weight` | `vj_ds41_trunk_gemv_b` | 10240 | 0 |
| `trunk_gemv` | `attn_q_b.weight` | `vj_vm_gemm_q4_kernel` | 0 | 40 |
| `trunk_gemv` | `engram_kv.weight` | `vj_ds41_trunk_gemv_b` | 512 | 0 |
| `trunk_gemv` | `engram_kv.weight` | `vj_vm_gemm_q8_kernel` | 0 | 1 |
| `trunk_gemv` | `engram_kv.weight` | `vj_vm_gemm_w4a8_lds_kernel` | 0 | 1 |
| `trunk_gemv` | `engram_kv.weight` | `vj_vm_quant_batch_kernel` | 0 | 2 |
| `trunk_gemv` | `indexer.attn_k.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 4 | 4 |
| `trunk_gemv` | `indexer.attn_q_b.weight` | `vj_vm_gemm_q4_kernel` | 8 | 8 |
| `trunk_gemv` | `indexer.proj.weight` | `vj_prefill_gemm_q8_64x64_kernel` | 8 | 8 |
| `trunk_gemv_dual` | `attn_q_a.weight` | `vj_vm_gemm_w4a8_lds_kernel` | 80 | 80 |
| `wo_a` | `attn_o_a.weight` | `vj_mla_olora_w4_v2` | 40 | 40 |
