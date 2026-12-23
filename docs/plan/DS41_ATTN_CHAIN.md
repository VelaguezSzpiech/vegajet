# DS4.1 raw M=1 attention launch collapse

`VJ_DS41_FUSE_ATTN_CHAIN=1` is opt-in (default `0`). It replaces W4A4 `wq_b` plus `csa_rope_ring_fused` with `vj_ds41_attn_chain`. Each wave already owns two adjacent projection rows; in the rotary tail, its half-waves exchange the reduced scalars and rotate before storing Q. Separate workgroups rotate KV and side rows and write the current 528-byte window slot. The next launch remains the ordering boundary. No cross-WG hand-off was added, no collective changed, and `VJ_DS41_FUSE_ATTN_BOUNDARY` was not changed. Non-W4A4, fast prefill, and plans with DSpark enabled keep the original sequence.

`VJ_DS41_FUSE_DUAL_QKV_RMS=1` is a separate, default-off opt-in for the earlier `wq_a`/`wkv` stage. With `VJ_DS41_TRUNK_GEMV=1`, `VJ_DS41_FUSE_QKV=1`, and `VJ_DS41_RMS_QUANT=1`, it replaces the 256-thread dual GEMV and RMS pair with one `vj_ds41_dual_qkv_rms` dispatch per eligible layer. It uses the non-ultra GEMV and original RMS arithmetic even if narrow GEMV or fast RMS variants are enabled elsewhere. Each side's last workgroup normalizes that side's completed projection and resets its own rank-local arrival word, without waiting for the other side. Verify replays this launch per token rather than using a grid-Y RMS batch kernel. The launch-count reduction is for M=1; device parity and wall time require silicon runs.

## Exact launch audit

The 40-layer Recipe D pack, TP=3, produced **557 → 517 launches/token** in the CPU CLI dry-run: 40/40 layers lowered, zero generic fallbacks, zero bad descriptors, and no missing ops in either arm. Both `WOA_TP3` and `SHARD_ATTN_TP3` gave the same exact one-launch-per-layer drop in the pack plan test. The requested `<450` was **not** reached; wall-time and live numerical parity were not measured.

Audit profile: `ZERO_VM_BLOCKS=1 FUSE_BOUNDARY=1 FUSE_QKV=1 FUSE_ROPE_RING=1 FUSE_ATTN_PRE=1`, plus `K7_MOE=1 K7_FUSE_Q=1 K7_HC_POST=1 RMS_QUANT=1 FUSE_WO_Q=1 WOA_TP3=1 CSA_SPLITKV=1 FAST_MISC=1 TRUNK_ALL_W4=1` (all prefixed `VJ_DS41_`), with DSpark, legacy router fusion/GEMV, FFN→attention boundary fusion and fast prefill off. The tables use the replicated Q/striped O arm. They enumerate plan launches; grids are derived from `core/vm_ds41_dispatch.cpp` and the binder’s rank/position rules, not sampled AQL. Grid notation is workgroups × threads (e.g. `9 × 256` is `grid_x = 2304`). `p` is token position, `L` the layer, `K` the KV source, `I` the selection source, `r` the source compression ratio, and `C` the bound context capacity. Role names use canonical binder spelling.

### Common ordered sequence (layer 0 is an exact example)

| Before | After | Tag / entry point | Grid | Inputs | Outputs |
|---:|---:|---|---|---|---|
| 1 | 1 | `hc_pre_fused` / `vj_ds41_hc_pre_fused` | 25 × 256 | `$hc`, `$premix0` (L0) or `$fpre` (others), attention mHC fn/scale/base and norm weights | `apre,apost,acomb,arq,ars` (`an,amx,ac` nominal) |
| 2 | 2 | `trunk_gemv_dual` / `vj_ds41_trunk_gemv_dual` | 224 × 256 (160 + 64) | `arq,ars`, `attn_q_a.weight`, `attn_kv.weight` (W4A8 here) | FP32 `qr,kv` |
| 3 | 3 | `rms_quant_pair` / `vj_ds41_rms_quant_pair` | 2 × 256 | `qr,kv`, `attn_q_a_norm.weight`, `attn_kv_norm.weight` | packed int4 `qq`, scales/sums `qs`, FP32 `kvn` (`qn` nominal intermediate) |
| 4 | — | `trunk_gemv` / `vj_ds41_trunk_gemv_b` | 360 × 256 | `qq,qs`, `attn_q_b.weight` (W4A4) | unrotated FP32 `qh` |
| 5 | — | `csa_rope_ring_fused` / `vj_ds41_rope_ring_fused` | 9 × 256 without index work | `qh,kvn`, position/table | rotated `qh,kvn` in place, `win[L][p % 128]` |
| — | 4 | `attn_chain` / `vj_ds41_attn_chain` | 361 × 256 without index work | `qq,qs`, `attn_q_b.weight`, `kvn`, position/table | rotated `qh,kvn`, `win[L][p % 128]` |
| 6 | 5 | `csa_attn` / `vj_ds41_csa_attn` | 64 × 256 for `p < 128`, otherwise 256 × 256 with split-KV on | rotated `qh`, `win[L]`, `cmp[K],sel[I]` for `r > 0`, `attn_sinks.weight`, position/table, optional split workspace | BF16 `ob` with inverse RoPE; status |
| 7 | 6 | `wo_a` / `_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj` | (22,8,1) WGs on ranks 0/1, (20,8,1) on rank 2; 256 threads/WG | `ob`, rank-local `attn_o_a.weight` W4 strips | FP32 `oa` |
| 8 | 7 | `trunk_gemv` / `vj_ds41_trunk_gemv_b` | 360 × 256 | FP32 `oa`, rank-local `attn_o_b.weight`; W4A4 quant prologue | partial `mo` |
| 9 | 8 | `hc_boundary_fused` / `vj_ds41_hc_boundary_fused` | 25 × 256 | `mo`, BAR0 peers/epoch, `$hc`, `apre,apost,acomb`, FFN mHC fn/scale/base and norm weights | updated `$hc`, `$fpre,fpost,fcomb,fr`; status (`fn,fmx,fc` nominal) |
| 10 | 9 | `router_logits_r3k6` / `vj_ds41_router_logits_r3k6` | 34 × 256 (136 BF16 router rows) | `fr`, `ffn_gate_inp.weight`, `exp_probs_b.bias` | `lg,ids,wt` and effective-k scratch |
| 11 | 10 | `k7_gu` / `vj_ds41_k7_gu_fused` | 168 × 512 (7 slots × 768/32 rank-local groups) | `fr,ids`, routed Q3 gate/up and shared W4 gate/up weights | `keq,kes,kesum` |
| 12 | 11 | `k7_down` / `vj_ds41_k7_down` | 59 × 1024 (ceil(5120/88)) | `keq,kes,kesum,ids,wt`, routed/shared down weights, BAR0 peers/epoch, `fpost,fcomb,$hc` (`fr` is a shape carrier) | all-reduced `fo`, updated `$hc`; status |

### Layer-specific insertions (order within each block is exact)

| Block / slot in common sequence | Tag / entry point | Grid | Inputs | Outputs |
|---|---|---|---|---|
| Engram, before 1 | `trunk_gemv` / `vj_ds41_trunk_gemv_b` | 360 × 256 | host `$enL`, `engram_kv.weight`; fused quant (W4A8 on L1, Q8 on L14) | `ekv` |
| Engram, next | `engram` / `vj_ds41_engram` | 4 × 256 | `ekv,$hc`, pre-multiplied `engram_q.weight × engram_k.weight` | updated `$hc` |
| Pool source, after 3 | `trunk_gemv` / `vj_ds41_trunk_gemv_sk` | 256 × 256 | `arq,ars,attn_comp_kv.weight` | `cv`, split-K partials/counter scratch |
| Pool source, next (ratio 2 only) | `trunk_gemv` / `vj_ds41_trunk_gemv_sk` | 256 × 256 | `arq,ars,attn_comp_gate.weight` | `cg`, split-K partials/counter scratch |
| Index source (all pool sources are also index sources), after preceding projections or after 3 | `trunk_gemv` / `vj_ds41_trunk_gemv_b` | 360 × 256 | `qq,qs,indexer.attn_q_b.weight` | `iq` |
| Index source, next | `trunk_gemv` / `vj_ds41_trunk_gemv_sk` | 16 × 256 | `arq,ars,indexer.proj.weight` | `iw`, split-K partials/counter scratch |
| Pool source only, next | `csa_pool` / `vj_ds41_pool` | 1 × 256 | `cv`, `cg` and pool state for ratio 2, `attn_comp_norm.weight`, `p` | `cln`, updated pool state for ratio 2 |
| Pool source only, next | `quant_f32` / `vj_ds41_quant_aux` | 1 × 256 | `cln` (unrotated) | `clq,cls` |
| Pool source only, next | `trunk_gemv` / `vj_ds41_trunk_gemv_b` | 16 × 256 | `clq,cls,indexer.attn_k.weight` | `ik` |
| Pool source only, next | `rms_quant` / `vj_ds41_rms_quant` | 1 × 256 | `ik,indexer.k_norm.weight` | `ikn` |
| After 5 (before) / 4 (after), pool sources | `csa_fp4` / `vj_ds41_fp4_row_fast` | 1 × 256 | rotated `ikn`, target group `p/r` | `ikey[L][p/r]` (FP4 dequantized to FP32) |
| Pool source, next | `csa_fp4` / `vj_ds41_fp4_row_fast` | 2 × 256 | rotated `cln`, target group `p/r` | packed `cmp[L][p/r]` |
| Index source, next | `csa_fp4` / `vj_ds41_fp4_row_fast` | 16 × 256 | rotated `iq` | `iqf` (FP4 dequantized to FP32) |
| Index source, next | `csa_score` / `vj_ds41_idx_score` | ceil(`C/r`) × 256 | `iqf,iw,ikey[K]` and visible count floor((`p+1`)/`r`) | `isc` |
| Index source, next (then common CSA) | `csa_select` / `vj_ds41_idx_select_fast` | 1 × 256 | `isc`, visible count; candidate mask for L24/28/32/36 | ascending `sel[L]`; candidate mask built at L20 |

With those insertions, the before-arm RoPE/ring grid is **14 × 256** on full pool/index sources and **13 × 256** on index-only sources. The corresponding after-arm chain grids are **366 × 256** and **365 × 256**. Both rotate the side rows (`ikn,cln` at `p+1-r` and `iq` at `p`); the before arm additionally rotates Q in those RoPE workgroups. In sharded-head mode, the before arm substitutes local head counts (22/21/21) in RoPE/CSA; after-arm chain counts are unchanged because each rank still hits the 360-WG projection cap. The normal WOA_TP3 grid above does not describe that mode's touched-group `wo_a` sharding.

| Layers | Before | After |
|---|---:|---:|
| L1 (Engram only) | 14 | 13 |
| L2, L8 (ratio-2 pool + index sources) | 25 each | 24 each |
| L14 (Engram + ratio-2 pool/index source) | 27 | 26 |
| L20 (ratio-1 pool/index and mask source) | 24 | 23 |
| L24, L28, L32, L36 (index only) | 17 each | 16 each |
| Other 31 backbone layers | 12 each | 11 each |
| Outside backbone: `hc_pre` / `vj_ds41_hc_pre` (20 × 256, `$hc,$fpre → hcur`), then `head` / `vj_ds41_head` (360 × 256, `hcur`, output norm/head weights and BAR0 → greedy next token) | 2 | 2 |
| **Total** | **557** | **517** |

## Other seams evaluated

- Merging the whole RoPE/ring kernel into CSA would make independently scheduled attention WGs read the new ring slot before its writer. An explicit local copy of that row per consumer or a grid hand-off would be required. On the index layers, CSA also sits after FP4, scoring and selection. The chosen fusion preserves all those edges.
- `trunk_gemv_dual` already partitions the independent `wq_a`/`wkv` WGs. The next RMS/quant launch needs complete rows, not partial tiles. Folding it in would need cross-WG synchronization or recomputation. Using the existing unsplit dual launch for the pool GEMVs would change the split-K reduction tree; only three layers have a compressor gate anyway.
- `wo_b` already folds its quantization prologue in this arm. Putting it into `wo_a` would require exchanging the projected activation across WGs. The FP4 entries total 16, selection eight, Engram two; these cannot deliver another 40 launches alone. Adjacent FP4 rows on the four pool layers are a possible smaller follow-up. Score→selection and Engram projection→gate have full-row dependencies.

## Offline evidence and limits

- W4A4 CPU replay: exact projected/rotated FP32 Q and side outputs (max absolute error `0`), exact ring bytes, including wrapped slots, 64/22/21 heads, and a negative control for skipped Q rotation and corrupted ring data. This tests the operator seam, not live token IDs.
- CLI dry-run reports and `test_ds41_attn_chain_dryrun`: `557 → 517` in both TP plans. The latter asserts the precise per-layer substitutions and that every other launch is unchanged. `test_ds41_csa_dispatch` checks packed argument bytes, grid and position patch offsets and rejects malformed descriptors.
- TheRock gfx906: **39 VGPR, 59 SGPR, 5,120 B LDS, 8,120 B text**, zero private/SGPR/VGPR spills, zero LDS-direct dword loads, `s_bfe_i64=0`, hidden kernarg start at 256. `vj_strict_gate.py --max-vgpr 40` and the repository manifest/ISA gates passed. The baseline trunk object compiled byte-identically.
- The separate, hermetic `test_ds41_attn_chain_bound` uploads synthetic pack images and runs the real binder and host AQL submitter on three mock ranks. A ratio-2 consumer uses the producer's compression/selection VAs but its own window, at position 129. The test compares unset and explicit `0` packet and kernarg bytes, and verifies equal packet order, BAR0 epochs/fences and ring-slot budgets across ranks (local grid sizes and addresses may differ under head sharding). No GPU bind, live greedy token parity or launch-gap savings are claimed. Coordinator should A/B greedy token IDs and latency with the real pack before adopting the opt-in.
