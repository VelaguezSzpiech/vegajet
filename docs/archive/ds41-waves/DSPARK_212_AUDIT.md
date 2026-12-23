# Neural DSpark: 212-dispatch proposal audit

## Scope and reproduction

The 212 count is **per rank per proposal**, not the sum of packets across TP=3. It is reproducible with the bound `test_ds41_dspark_e2e` fixture, using Recipe D, sharded attention, fused HC and ring write, `DSPARK_STRAIGHT`, five input/noise rows and verifier `M=4` (three proposals). All five block KV rows are needed by noncausal attention, even in the last stage. The first two stages process all five queries; only the last stage can drop the two unused output queries. The same fixture has 255 proposal packets (76 VM) without the straight rewrite. The prompt's 6.88 ms, 45.9 tok/s and 224.6 GB/s are supplied silicon measurements, not measurements from this worker.

```sh
VJ_DSPARK_AUDIT_SCHEDULE=1 ctest --test-dir build/cpu-release \
  -R '^test_ds41_dspark_e2e$' -V
```

`DSparkAudit <ultra> <packet> <layer> <tag> <symbol>` prints the **bound** rank-0 symbol in program order. `core/vm_lower_ds41.cpp:expand_dspark` expands the row dependencies; `core/vm_engine.cpp:setup_replica` binds standalone packets and `prepare_dspark_proposal` collects the actual proposal indices and checks the cross-rank schedule. `core/vm_ds41_dispatch.cpp` packs the HC, RoPE, WoA, ring and router descriptors; `core/vm_dspark_straight.hpp` packs the tiled dense, norm and expert descriptors. `core/ds41_dspark_fast_draft.hpp` describes a separate synthetic replay/preflight contract. Its `build_replay` packet list is not the schedule that `prepare_dspark_proposal` enqueues.

## Ordered packet map (one-based, inclusive)

Ranges with one operation execute it once per row in ascending order. The two interleaved ranges are expanded by the formulas below; every packet from 1 through 212 is covered exactly once. Layer 40 is `mtp.0`, layer 41 `mtp.1`, layer 42 `mtp.2` in the fixture.

| Operation | `mtp.0` | `mtp.1` | `mtp.2` | Bound entry |
|---|---:|---:|---:|---|
| Embed anchor and four noise rows | 1–5 | — | — | `vj_dspark_lookup` |
| Attention HC pre + norm/quant, per row | 6–10 | 76–80 | 146–150 | `vj_ds41_hc_pre_fused` |
| Tiled `wq_a` | 11 | 81 | 151 | `vj_dspark_tile_q8_halfwave` / `_m3` |
| Tiled block `wkv` | 12 | 82 | 152 | `vj_dspark_tile_q8_halfwave` |
| Q RMSNorm + quant | 13 | 83 | 153 | `vj_dspark_tile_norm` |
| KV RMSNorm | 14 | 84 | 154 | `vj_dspark_tile_norm` |
| Tiled `wq_b` | 15 | 85 | 155 | `vj_dspark_tile_w4a4` |
| Rotate all Q rows | 16 | 86 | 156 | `vj_ds41_rope_tail_multi` |
| Rotate all KV rows | 17 | 87 | 157 | `vj_ds41_rope_tail_multi` |
| Encode/store all five block KV rows | 18–22 | 88–92 | 158–162 | `vj_ds41_ring_fuse` |
| Noncausal attention, per query | 23–27 | 93–97 | 163–165 | `vj_dspark_attention` |
| Rotate all attention outputs (inverse) | 28 | 98 | 166 | `vj_ds41_rope_tail_multi` |
| Interleaved BF16 cast and grouped `wo_a` | 29–38 | 99–108 | 167–172 | see below |
| Tiled activation quant for `wo_b` | 39 | 109 | 173 | `vj_dspark_tile_quant` |
| Tiled `wo_b` | 40 | 110 | 174 | `vj_dspark_tile_w4a4` |
| Seven-packet attention-post/FFN chain, per query | 41–75 | 111–145 | 175–195 | see below |
| **Stage subtotal** | **75** | **70** | **50** | **195 before the head** |

- BF16/`wo_a`: for zero-based query `q`, packet `base + 2*q` is `vj_ds41_f32_to_bf16`; `base + 2*q + 1` is `olora_wo_a_w4_kernel`. Bases are 29, 99, 167; query counts are 5, 5, 3.
- FFN: packet `base + 7*q + offset`, with bases 41, 111, 175 and query counts 5, 5, 3:

| Offset | Operation | Bound entry |
|---:|---|---|
| 0 | Attention HC post | `vj_ds41_hc_post` |
| 1 | FFN HC pre / norm | `vj_ds41_hc_pre_fused` |
| 2 | Router logits and input quantizations (independent WG partitions) | `vj_dspark_f32` |
| 3 | Router top-k / route weights | `vj_router_sqrtsf_topp_r2k3` |
| 4 | Routed Q3 + shared W4 gate/up, SwiGLU, quant | `vj_dspark_moe_gu` |
| 5 | Routed/shared down, combine and add | `vj_dspark_moe_down` |
| 6 | BAR0 AllReduce + FFN HC post | `vj_ds41_hc_post_ar_fused` |

### Head and sequential intra-block fixup (17 packets)

| Packet(s) | Operation | Bound entry |
|---:|---|---|
| 196–198 | HC collapse for the three output rows | `vj_ds41_hc_pre` |
| 199 | Tiled RMSNorm + head activation quant | `vj_dspark_tile_norm` |
| 200 | Tiled Q8 base logits | `vj_dspark_tile_q8_ffn` with fast dot enabled in this fixture |
| 201, 204, 207 | Markov embedding lookup using anchor / previous winner | `vj_dspark_lookup` |
| 202, 205, 208 | Markov bias GEMV | `vj_dspark_f32` |
| 203, 206, 209 | Add bias to corresponding base logits and TP mailbox argmax | `vj_dspark_argmax` |
| 210–212 | Confidence projections | `vj_dspark_confidence` |

**Total:** 75 + 70 + 50 + 17 = **212**; **zero VM packets**. The serial Markov chain is the fixup; it has no additional hidden per-token launch. The anchor staging, aggregate readback, and AQL synchronization are not kernel packets in this count. The three main hidden taps and the `verify_seed` work run on the target/seed side. The straight fixture counts 18 seed packets separately: main projection `(quant, GEMV, norm)` and three five-packet `(quant, main wkv, KV norm, RoPE, ring write)` chains. This DSpark chain has **no `eh_proj`**. Most inflation is explicit: 91 row-level FFN/boundary packets, 26 cast/`wo_a` packets, 28 single-row attention/KV packets, and 17 head packets. Collapsing just the first three proposed fusion seams cannot eliminate every per-query launch; a ≤80 design also needs weight-once row batching across multiple FFN/boundary phases.

## Ultra increment: 212 → 187, not ≤80

`VJ_DS41_DSPARK_ULTRA_DRAFT=1` implies the existing straight draft path when DSpark is enabled. It replaces three KV RoPE launches plus 15 ring writes with three fused fixed-slot block writers, and 13 attention packets with three 2D launches. Writes complete before the attention packet. No new inter-WG spin or BAR0 state. The original BAR0 collectives, system scopes, epoch streams and Markov ordering are unchanged. Stage counts become **66 / 61 / 43**, plus the same 17 head packets. Norm/quant and gate/up/SwiGLU/quant co-location already existed; cross-query router/expert batching and a BAR0/HC/next-norm fusion are not implemented here.

## Weight bytes and what the four flags actually do

There is **no executable all-four-flags schedule** in this revision from which to report an exact block traffic count or a silicon roofline:

- `DSPARK_W4_MTP` selects `GemvQ4A8` for `wq_a`, `wkv` and `main_proj` where the pack marks the matching FP8 transcode, and marks native FP8 `wo_a` for W4 upload. Main projection is target/seed work. W4A8/A4 straight GEMVs and W4 `wo_a` already issue 16-byte code loads.
- `DSPARK_HEAD_Q2` can allocate and upload a full-vocabulary Q2 draft copy (the target head remains unchanged), but `draft_head_q2_va` and `draft_head_q2_meta_va` are not consumed by the proposal head binder. `expand_dspark` emits `GemvQ8Dp4a`; a shortlist Q2 projection would also need a matching compact/striped copy. Ultra refuses this combination instead of silently running Q8.
- `DSPARK_MAX_EXPERTS=2` caps live routes; it doesn't shrink the bank, nor remove the third scheduled slot. The sentinel ID skips the third slot's routed GEMVs. Shared stays W4.
- `DSPARK_Q2_EXPERTS` changes routed ops/tag (`k7_q2`) and requests the Q2 image. It doesn't match the straight Q3/A4 gate/up/down binder and is quarantined in `VmEngine::create` on KFD. Ultra explicitly refuses it, without bypassing the quarantine.

The following are exact **matrix payload** formulas under the requested formats, not measured HBM bytes. W4 is `9*R*K/16` bytes (packed codes + FP16 scale per 32 weights); Q2 is `5*R*K/16` (8 code bytes/32 + 4 metadata bytes/64). Add 16 bytes per Q2 image/slab for allocated guard storage, not to the matrix bytes consumed by dot products. The same accounting distinguishes the proposal and seed boundaries:

| Matrix | Bytes (per rank) | Proposal stream multiplicity |
|---|---:|---|
| `wq_a` W4 | 3,686,400 | 3 |
| `wkv` W4 | 1,474,560 | 3 (another 3 in seed) |
| `wq_b` W4 (`H` local heads) | `368640*H` | 3 |
| `wo_a` W4 (`G` local touched groups) | `2359296*G` | 13 at M=4 |
| `wo_b` W4 | `2949120*G` | 3 |
| 2 routed Q2 + 1 shared W4 gate/up/down (`I` local inter, equally split routed/shared) | `18240*I` | 13 at M=4, assuming exactly two live IDs per query |
| Compact Q2 head (`N` local shortlist rows) | `1600*N` | 1 if tiled across proposals |
| FP32 Markov bias | `1024*N` | 3 |
| `main_proj` W4 | 44,236,800 | 0 (1 in seed) |

For example, with 64 heads, eight groups, balanced 32K shortlist `(10944,10944,10880)`, and illustrative aligned inter splits `(704,704,640)` for 2048, the touched group spans have sizes `(3,4,3)`. The table's per-launch streaming subtotal (no reuse **between** launches; one load per tiled projection) is **376,430,592 / 414,842,880 / 359,849,984 B**. At the calibrated 841.2 GB/s for the middle rank this is **0.493 ms** of ideal streaming on that rank, or **0.580 ms** at 715 GB/s. With perfect same-stage weight reuse and only the same two routed IDs in each stage, the middle-rank subtotal drops to **169,648,128 B** (~0.202 ms at 841.2 GB/s). Both numbers exclude HC and router weights, norm/activation/KV reads and writes, cache effects, actual expert IDs, workgroup rereads, synchronization, BAR0 and compute. They are scenario bounds for the listed matrix traffic only, not a latency prediction. Separately, the baseline's 13 one-row FP16 FFN collectives send exactly `13 * 2 peers * 5120 * 2` = **266,240 B** of remote payload per rank, excluding flag stores and protocol overhead. The three head mailboxes send `3 * 2 peers * (8 B pair + 4 B epoch)` = **72 B** per rank. Exact live accounting requires the real pack and bound rank geometry, the chosen IDs per row, context length, and a trace/counters to separate logical traffic, cache hits, and HBM bytes.

## ISA and offline validation

- Q8 wave: aligned `U4` code read, with four neighbouring lanes selecting their original 4-byte word. This preserves the per-lane FMA and final reduction order. `global_load_dwordx4 ... glc slc`, no `MUL32` in that symbol. The logged fast-dot fixture binds half-wave/FFN variants instead; the Q8-wave bandwidth measurement cannot be inferred from its dispatch count.
- Q3 expert: `buffer_load_dwordx3 ... glc slc` for exactly 12 bytes, `U4` activations as before. A blind `uint4` load would claim 16-byte alignment and read past a tight 12-byte block. Q2 head and K7 code are in `vj_ds41_head_q2.hip` and `vj_ds41_k7_q2.hip` (existing b64 loads matching 8-byte sub-blocks), not in `vj_ds41_dspark.hip`.
- `vj_dspark_argmax` is the pre-existing spin/mailbox kernel in the modified DSpark object. Its disassembly shows payload `global_store_dword ... glc slc`, `s_waitcnt vmcnt(0)` and `buffer_wbinvl1_vol` before flag publication, and `global_load_dword ... glc slc` at the poll. This is the existing nontemporal load plus system fence, **not** a new AGENT acquire atomic. There are no mailbox writes or spin waits in the new kernels; no fused BAR0 protocol is certified here.
- TheRock 7.12 gfx906 strict gates passed for `vj_ds41_dspark` and `vj_dspark_straight` (including kernarg maps), and for `vj_ds41_attn_chain` which shares the RoPE/ring leaves. The new block store is 24 VGPR / 4,300 B, batched attention 21 VGPR / 1,516 B, and the Q8 wave is 44 VGPR / 3,068 B. Sizes are per kernel; the straight object's aggregate `.text` is 36,632 B. Logs and disassemblies are under `build/dspark-isa/`.
- The CPU E2E binds and replays the schedules with a mock backend and checks proposal counts, the shortlist/scalar head golden, and the unchanged BAR0 epoch schedule. The CPU RoPE/ring test compares the fused leaves to the separate rotation and ring encoder, including slot guards and a corruption control. Tier 2 passed all seven DSpark CTest cases plus the two RoPE/ring and attention-chain CPU cases. Neither test runs GPU attention or proves end-to-end silicon parity or the 600 GB/s / 1.5 ms targets.
