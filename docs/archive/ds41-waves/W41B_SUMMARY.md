# W41B — 68-packet DSpark MRI and opt-in DLoop

## What the 5.27 ms measurement does and does not show

The owner reported **5.27 ms per proposal submission** on the W38B_2 chat run with the three-layer Ultra Q3 draft (73/163 accepted, 37/55 first-token matches). **77.5 µs** is that wall interval divided by 68, not a measure of per-packet overhead. This worker did not run on the GPU. The CPU fixture with a striped 32K shortlist binds the same **68 proposal kernel packets per rank, zero VM packets**. It does not measure silicon times or establish a multi-ms culprit.

`VJ_DS41_DSPARK_MRI=1` brackets the second base proposal in each generation request on replica 0 / rank 0. It uses `vj_kfd_stamp_realtime` and the existing tagged AQL submission: 69 stamps interleaved with 68 original packets in **one chunk**, all TP peers submitted before waiting. After drain it reports each bound kernel symbol, calls, total ms and µs/call. The stamp deltas include the instrumentation and the device scheduling gaps; collective time includes rank 0's peer waits. The report excludes build/input staging, host drains, status and proposal readback. For comparison with the owner baseline, separately run with `VJ_SPEC_PROF=1` and MRI off. With MRI on, the sampled submission's `submit_drain` includes the instrumented schedule.

### Exact schedule: TP=3 Ultra, three proposals, 32K draft shortlist

The table is the ordered bound schedule from `VJ_DSPARK_AUDIT_SCHEDULE=1` on `test_ds41_dspark_shortlist_e2e`; packet numbers are one-based. `core/vm_lower_ds41.cpp` groups the independent rows, `core/vm_engine.cpp` binds and validates the replay. The first two MTP layers run five queries each; the last runs three but still produces all five block KV rows.

| Packet(s) by MTP layer | Bound kernel | Purpose |
|---|---|---|
| 1 | `vj_dspark_lookup_batch` | Anchor and noise rows |
| 2 / 20 / 38 | `vj_ds41_hc_pre_fused_batch` | Attention HC pre, RMS/quant |
| 3 / 21 / 39 | `vj_dspark_qkv_dense` | Q-A and block KV projections |
| 4 / 22 / 40 | `vj_dspark_qkv_norm` | Q/KV norms; Q quant |
| 5 / 23 / 41 | `vj_dspark_tile_w4a4` | Q-B projection |
| 6 / 24 / 42 | `vj_ds41_rope_tail_multi` | Forward Q RoPE |
| 7 / 25 / 43 | `vj_dspark_block_store` | RoPE + encode five draft KV rows into separate block scratch |
| 8 / 26 / 44 | `vj_dspark_attention_batch` | Query-head workgroups over committed window and all block rows |
| 9 / 27 / 45 | `vj_ds41_rope_tail_multi` | Inverse output RoPE |
| 10 / 28 / 46 | `vj_dspark_woa_w4` | Grouped W4 output-A |
| 11 / 29 / 47 | `vj_dspark_tile_quant` | Output-B activation quant |
| 12 / 30 / 48 | `vj_dspark_tile_w4a4` | Output-B projection |
| 13 / 31 / 49 | `vj_ds41_hc_post_batch` | Attention HC post, no AR in the sharded mixer path |
| 14 / 32 / 50 | `vj_ds41_hc_pre_fused_batch` | FFN HC pre / norm |
| 15 / 33 / 51 | `vj_dspark_f32_batch` | Router logits and input quantizations |
| 16 / 34 / 52 | `vj_router_sqrtsf_topp_r2k3_batch` | Three live routed experts |
| 17 / 35 / 53 | `vj_dspark_moe_gu_batch` | Routed Q3 + shared W4 gate/up, SwiGLU, quant |
| 18 / 36 / 54 | `vj_dspark_moe_down_batch` | Routed/shared down and combine |
| 19 / 37 / 55 | `vj_ds41_hc_post_ar_fused_batch` | Batched BAR0 AR + FFN HC post |
| 56 | `vj_ds41_hc_pre_batch` | Collapse the three output rows |
| 57 | `vj_dspark_tile_norm` | Draft head RMS/quant |
| 58 | `vj_dspark_tile_q8_ffn` | Three-row tiled base LM head |
| 59 / 62 / 65 | `vj_dspark_lookup` | Markov embedding of previous winner (first uses anchor) |
| 60 / 63 / 66 | `vj_dspark_f32` | Markov bias GEMV |
| 61 / 64 / 67 | `vj_dspark_argmax` | Add bias, TP mailbox argmax, publish winner |
| 68 | `vj_dspark_confidence_batch` | Learned confidence projections (not vocabulary probabilities) |

- **Three BAR0 sum reductions** (one per MTP layer) plus **three ordered TP argmax mailbox handoffs**. Payload for the sum reductions is `2 peers × (5+5+3) rows × 5120 × 2 B = 266,240 B` sent per rank, excluding signals/protocol. The head's handoffs serialize the three Markov stages. There is no host wait between the kernels of the 68-packet batch. The CPU stages the anchor embedding and words before submit; then waits for rank completion and separately reads status and the packed proposal. Target-side tap/projection/seed work is **not part** of the 68 packets.
- **Base head weight image:** 32,768 × 5,120 Q8 weights at `1 + 2/32` bytes/weight = **170 MiB** total. The fixture stripes 10,944 / 10,944 / 10,880 rows (about 56.8 / 56.8 / 56.4 MiB), and tiles three activations into one dispatch. The separate FP32 Markov bias streams a 32 MiB logical matrix per step, 96 MiB across three steps (roughly 32 MiB per rank total); this is logical matrix payload, not measured HBM traffic.
- **Serial work inside packets:** `vj_ds41_dspark.hip` streams up to 128 prefix + 5 block KV rows per query/head, with ten WG barriers per iteration in the dot/softmax path and a loop-carried online softmax. In `vj_dspark_batch.hiph`, `batch_dot` reuses a weight load across matched queries but serializes the live query slots; `moe_down_batch` visits row-major expert owners in order (up to 15 candidate slots in each five-query layer, fewer with duplicate routes), then the shared expert. In `vj_dspark_woa.hip`, four waves handle four output rows, staging all query activations in 2,048-column chunks and reusing each W4 load across queries. The single-WG argmax scans its local stripe then folds 255 candidates in lane 0 before the peer mailbox.

These are candidates for the MRI, not a measured latency split. In particular, changing attention or expert accumulation order would not be a demonstrated bit-exact cut. **No `VJ_DS41_DSPARK_ULTRA_V2` or speedup claim** without a measured hotspot and a safe parity-backed change.

## DLoop

Section 3.2 Eq. (2) gates the **latest whole block** with `sum(log p_i) >= g`; A.8.3 uses Eq. (3)'s previous draft hidden context with the last draft token as the new anchor, without training new weights. With the default stage limit, `VJ_DS41_DSPARK_DLOOP=1` keeps a three-proposal Ultra block even with M=5 or M=6 available. Without DLoop, the existing draft width follows the configured verify width. It computes the gate from normalized base+Markov logits over the actual draft domain (the shortlist if active), not the separate learned confidence projection. `VJ_DS41_DLOOP_LOGP_MIN` defaults to `-0.35`; `VJ_DS41_DLOOP_MAX_LOOPS` defaults to 2 **total stages**, capped by verifier draft capacity. Current DS41 verify tops out at six rows, so at most one extension can fit. M=5 keeps one extension token; M=6 keeps two (**K=5 drafts plus the root**, not six drafts). The request and context limits also cap K. No extension is attempted with relaxed CoPrune/AcceptMoE or forced serial verification.

Stage two anchors on draft token 3 and advances positions by 3. The previous stage's three final collapsed rows (positions of the old anchor and first two guesses) feed each MTP layer's existing main-KV projection into a cloned **draft** window. The second proposal reads only the cloned windows; neither the target KV nor the committed DSpark window is modified. One existing target `step_batch` verifies the accumulated chain; it commits the root and matching prefix, restores displaced circular rows in reverse order, and yields the target bonus. `dloop_loops` counts extra proposals and `dloop_accepted` counts accepted extension tokens; `dloop_gate_seed` measures extra host gating and scratch preparation.

This is an offline correctness-first path, not a demonstrated throughput win. The gate transfers **768 KiB** for a 32K shortlist (three pairs of FP32 base/bias rows) in a coalesced readback, followed on a pass by **39 local seed packets per rank** (three cloned windows and nine quant/proj/norm/store chains), then a second proposal. Live acceptance, slot/epoch safety on silicon and net tok/s still need coordinator measurements. A device-side exact normalization would avoid the bulk gate readback but would require separately gated kernel work.

## CPU validation

- `test_ds41_dspark_dloop_cpu` exercises the threshold boundary and log normalization, a three-token position advance, the scratch binding and hidden-source selection, one M=6 verification, and every rejection index 0–4 plus full acceptance across the ring wrap. It uses the real acceptance/undo control path with synthetic kernel outputs and modeled circular writes; it does not claim GPU numeric parity.
- `test_ds41_dspark_mri_mock` supplies synthetic timestamp ticks and checks the second-proposal-only, rank-0 sample and the 68-packet formatted breakdown. The mock's 0.680 ms is **not** a performance measurement.
- CPU-release built `vegajet` and the selected tests; 15 DSpark, tag-MRI and DS41 verify CTest cases passed. `tools/privacy_audit.sh` passed.
- No HSACO or kernel source was changed; the conditional strict HSACO audit is not applicable.
