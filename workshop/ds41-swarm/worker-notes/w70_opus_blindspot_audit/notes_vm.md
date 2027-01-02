# Raw M=1 host-path audit (read-only)

Paths are relative to `repo/core`. Estimates are per token.

## 1. The zero-host raw replay never runs on Recipe D (silent, −0.5 to −0.8 ms)
- The gate at vm_engine.cpp:15697-15701 requires the embedding to be Q8_0. Recipe D's `pack.idx` stores `embed.weight` as **BF16** (disk type 30), and `token_embd` aliases it. So the replay is always off.
- No warning is printed: the `[ds41-raw] zero-host unavailable` message (:15772) is only reached after the gate passes.
- Live evidence: `wave48a_live/W48A_3` (run with `VJ_DS41_RAW_ZERO_HOST=1`) logged `zero_host=0` on 64/64 tokens. No log anywhere shows `zero_host=1`. The W54B "proof" run also set `VJ_RANK_MRI`/`TAG_MRI`, which force the legacy path (:15693).
- Promoted flags that are therefore dead:
  - `RAW_FAST_REPLAY` (prebaked, patch-only)
  - `RAW_CSA_WOA_FUSE` (:16504)
  - `SKIP_IDX_SHORT` (:16508)
  - BAR0-only SYSTEM fences (kfd_aql.hpp:129). The live path uses `assign_aql_batch_fences` (vm_engine.cpp:25855), which adds SYSTEM fences around each of ~80 BAR0 collectives.
  - pinned result gather
- HANDOFF's `SKIP_IDX_SHORT` credit actually belongs to `sol_chain`.
- Measured legacy host cost (W48A): submit 0.33-0.40 + upload 0.21 + readback 0.06 ms ≈ 0.7 ms (total − gpu_wait).
- **Fix:** add a BF16/F32 seed, copying the verify fallback at :20020-20026. Confirm it engaged with `VJ_DS41_RAW_HOST_MRI=1` (prints `zero_host=1 reuse=1`).

## 2. Host blocking per token, live legacy async-Engram path (−0.15 to −0.3 ms beyond #1)
There are 7 synchronous round trips per token, all with the GPU idle:
1. Input copy, coordinated publish + wait (:16095 → :14516-14527; ~31 µs measured)
2. Slice 0 (layer 0) drain (ds41_engram_async_stage.hpp:61-67)
3. Layer-1 row copy + wait (:16562-16566)
4. Slice 1 (layers 1-13) drain
5. Layer-14 row copy + wait
6. Slice 2 (layers 14-39 + head) drain
7. 64 B IoBlock readback via `dispatch_sync` (:16658 → kfd_runtime.cpp:3637)

- The slices are not prebaked: `submit_engram_group` calls `enqueue_launches` (:26132-26143), rebuilding all ~383×3 packets with kernargs written to WC VRAM.
- `submit_group` stages every rank before ringing any doorbell (kfd_runtime.cpp:3375-3407), so the whole build runs while the GPU is idle.
- **Fix:** submit the whole token at once. Gate each Engram consumer with a barrier-AND packet on a host-signalled HSA signal, and do the row copy inside the slice.

## 3. Engram I/O (+1.0 to 1.4 ms on cold tokens)
- Reads are issued in `begin(tok,pos)` (vm_engine.cpp:15637, vm_ds41_engram_host.cpp:143-160). They need the sampled token for the n-gram hash.
- There is no M=1 speculative prefetch; `prefetch_batch` exists only for verify.
- Each token does 24 rows × 2 layers × (4 KiB weight + 4 KiB scale) windows (vj_engram_t0_prefetch.cpp:246-247): **96 O_DIRECT reads, ~384 KiB for 12.7 KB of useful data**.
- `$MNT/h` is ntfs3 on a **SATA 850 EVO** (sdf), which is IOPS-bound.
- Measured: join ≈ 1.3 ms (S2K_host_pre_trace.log) and post-submit read 1.35-1.76 ms (S2N_async_engram_solo.log).
- Only layer 0 (~0.25 ms) is in flight to hide the layer-1 read, so the GPU stalls about 1-1.4 ms. The layer-14 read is hidden.
- The LRU (64 MB at vm_ds41_engram_host.hpp:45; 512 MB at engram_io.hpp:58) serves repeated-prompt benchmarks with no I/O. The 11.49 ms is likely warm, and real serving is slower.
- **Fixes:** keep the scale regions in RAM (6.1 GB), which halves the IOPs; read layer-1 windows first; use 512 B windows; move the tables to NVMe.

## 4. Sampling
- Argmax runs on the GPU (BAR0 tropical argmax, vm_engine.cpp:7030-7043). Only 64 B come back from rank 0.
- Logits are copied only under `VJ_TOPK_DUMP` or the host fallback.
- The token is fed back by the host: it decodes the BF16 embedding row (:15859) and uploads it as x/res/hc×4 on every rank.

## 5. Defaults, gates, sharding
- **ON** in ds41_defaults.hpp:25-36: the 45 listed toggles, including TRUNK_ALL_W4, SHARD_ATTN_TP3 + 24_16_24, ENGRAM_T0/ASYNC_STAGE and RAW_*. WOA_37V is forced to 0.
- **OFF:** RAW_DUAL_CHAIN_FUSE, KV_COMP_FUSE, HC_FN_BF16, RAW_WOB_MEGA_59/T64, ROUTER_FUSED/ONEPASS/136_ULTRA.
- **Silent gates:**
  - Q8 embedding requirement (section 1).
  - `WOA_TP3` is displaced by `SHARD_ATTN_TP3` (vm_lower_ds41.cpp:1405).
  - `scalar` needs VERIFY=0 (vm_lower_ds41.cpp:412). `serve`'s VERIFY=6 default disables RAW_SOL_V2, RAW_MEGA and RAW_IDX_FUSE.
  - `serve --raw` skips **all** promoted toggles (ds41_defaults.hpp:115).
  - Raw mega needs topp≤0 and 136 router rows (vm_lower_ds41.cpp:2462-2482).
  - The 24/16/24 split needs 64 heads at TP=3 (ds41_shard_attn_tp3.hpp:38).
  - None of these print a warning.
- **24/16/24 balance:**
  - Per layer, ranks 0/2 read 8.85 + 7.08 + 8.85 MB (wq_b, wo_a, wo_b). Rank 1 reads 5.90 + 4.72 + 5.90 MB.
  - That is ~330 MB/token, about 0.46 ms of HBM time, less for rank 1. MoE weights stay at 33.3% per rank.
  - **Ranks 0/2 are the critical path.** Moving MoE rows to rank 1 could save ~0.1 ms.

## 6. wo_a and attention bytes
- The "bf16" dry-run line is only a probe (ds41_bringup.cpp:332-345).
- At runtime wo_a is **W4 VJ_Q4_DOT8**, group-sharded 3/2/3: `fp8_native && TRUNK_ALL_W4` (models/ds41_pack_binder.cpp:104-112, ds41_woa_w4.hpp:29-36).

Bytes per rank per token (rank 0 vs rank 1 where they differ):

| Tensor | Format | Sharding | Bytes per rank per token |
|---|---|---|---|
| wq_a | W4 | replicated | 147.5 MB |
| wkv | W4 | replicated | 59 MB |
| wq_b | W4 | head-split | 353.9 / 235.9 MB |
| wo_a | W4 | group-split | 283.1 / 188.7 MB |
| wo_b | W4 | K-strip | 353.9 / 235.9 MB |
| comp gate + kv | Q8 | replicated | 19.5 MB |
| indexer | | replicated | 25.3 MB (still read at pos<512) |
| hc_fn | FP32 | replicated | 157 MB |

- trunk_audit "NxMB" means N calls with M MB **in total**.
- trunk_audit overstates wo_b by using the full K (vm_engine.cpp:2424): it reports 943.72 MB vs ~354 MB actually read. Real bytes/rank ≈ 838 MB, not 1427.68 MB.
- TRUNK_ALL_W4 is lossy against FP8.

## 7. Per-token O(layers) work
- The legacy path rebuilds every packet (kfd_runtime.cpp:2728-2860), copies the slice vectors (ds41_engram_async_stage.hpp:116-121), and patches the +12 word on all ~383 launches per rank (:16076).
- The inactive replay would patch only changed dwords (kfd_runtime.cpp:3105-3150).

## Ranked
1. Replay dead: −0.5 to −0.8 ms
2. Engram cold SATA I/O: +1-1.4 ms in real serving, likely masked by the LRU in benchmarks
3. Engram drains and idle enqueue: −0.15 to −0.3 ms
4. `begin()` before the doorbell: ~55 µs
5. MoE rebalance: ~0.1 ms
6. Serve-mode traps
