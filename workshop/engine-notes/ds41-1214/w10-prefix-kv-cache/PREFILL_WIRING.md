# DS41-1214 Prefix-KV Prefill Wiring Checklist (Genesis v2 + w4 + w9)

Status: **spec + verified bookkeeping library**. Nothing here touches `$EXP/src`, the GPU or `gpuq`. Every item marked
*[engine]* is a change the live-tree owner must make; items marked *[done]* ship in this directory.

## 0. Ownership split
| piece | owner | state |
|---|---|---|
| block/snapshot id allocation, radix tree, refcounts, LRU, host-tier policy, chunk plan, final-token guard | `vj_prefix_kv_radix.{hpp,cpp}` | **[done]**, 178 checks pass (ASan/UBSan) |
| device pools (kv plane, index plane, ring-snapshot slots), page-table plumbing, copies | engine | *[engine]* |
| ring/KV row formats (528 / 288 / 68 B), 4-layer KV sharing | w4 (`layer_plan_kvshare_delta.patch`) | read-only dependency |
| dense large-M prefill kernels | `VJ_FAST_PREFILL=1`, `vj_prefill_gemm_q8.hsaco` | reuse, unchanged |
| batched AllReduce in `prefill_chunk` | `VJ_BAR0_AR_BATCH=1` | reuse, unchanged |
| grouped MoE prefill + Engram prefill cache | w9 | integrate (section 6) |

## 1. Device memory layout (per GPU, KV is replicated: 1 KV head => every GPU needs all of it)
Pool bytes = 4.52 GiB/GPU (`KV_CACHE_BUDGET.md`). Allocate once at engine start from `ds41::make_config(pool_bytes, 64, stride)`:
- `kv_pool`   : `num_blocks x 46080 B` (B=64). Page `id` holds, for the 4 source layers [2,8,14,20], 32/32/32/64 compressed rows x 288 B.
- `idx_pool`  : `num_blocks x 28288 B`. Page `id` holds the 8 index-source layers' key rows (68 B) at their own ratio.
- `ring_pool` : `num_snapshots x 2,906,112 B` = 43 layers x 128 slots x 528 B, laid out exactly like the live ring (slot = pos % 128).
- one extra **live ring** (not in the pool) for the running sequence (reserved by `make_config`).
- Recommended default: `block_tokens=64`, `snapshot_stride_blocks=8` -> **709,632 cached tokens/GPU** (raw upper bound 4.18 M, see budget 5b).
- `block_tokens` must be a multiple of 16 (= candidate_block_size 8 compressed rows at ratio 2) and of 2 (ratio); 64 and 128 both qualify.

The attention gather already goes through a per-row virtual index (w4 `vj_kv_gather_*`, "compressed row v of the SOURCE layer's cache"). The
prefix cache only changes *how row v is translated*: `row v -> kv_pool[block_table[v / rows_per_block]] + v % rows_per_block`.
*[engine]* teach the gather kernel's compressed-row address calc to use a block table (rows_per_block = 32 for ratio-2 sources, 64 for L20).
Window rows never go through the table: they stay in the live ring.

## 2. Request lifecycle (the only call sequence the engine needs)
```
m  = pc.acquire(tokens, n, {.min_suffix_tokens = have_tail_state ? 0 : 1})
if m.matched_tokens:   copy ring_pool[m.ring_snapshot] -> live ring          // 2.9 MB, ~10 us on HBM2
                        set s_prev/compressor state from snapshot             // see section 7, item 3
pc.alloc_private(m.seq, ceil(n/B) - matched/B, &table)  // table = m.block_table ++ new
plan = plan_prefill(m.matched_tokens, n, B, {chunk_tokens, stride, dspark_context_rows})
for chunk in plan.chunks:
    prefill_chunk(r, tokens + chunk.begin, pos0 = chunk.begin, M = chunk.end - chunk.begin, ... )  // existing API
    if chunk.capture_ring_snapshot: id = pc.alloc_snapshot(); copy live ring -> ring_pool[id]; snaps.push({chunk.end, id})
    # LM head + DSpark only if chunk.run_lm_head, on row chunk.head_row (section 3)
decode: when pos % B == 0 -> alloc_private(1); on each block boundary stage a ring snapshot (keep only the newest)
turn end: res = pc.commit(seq, all_tokens, snaps, tail_tag)   // apply res.remaps: use res.block_table
          pc.release(seq)                                       // blocks stay cached, ref 0, LRU-evictable
```
Rules: (a) never write to a block returned by `acquire` (immutable, shared); (b) the partial tail block is private and is the only block
decode writes; (c) apply `Remap`s from `commit` (another sequence committed the identical block first); (d) `fork()` returns `CowCopy` list - issue one device copy
(all planes) per entry, and duplicate the live ring for the child.

## 3. Final-token-only LM head + DSpark guard
Existing `VmEngine::prefill_chunk(r, toks, pos0, M, why, preds_out, ...)` is also the verify path, so `preds_out != nullptr` runs the LM head on **all M rows**.
*[engine]* For plain prefill chunks pass `preds_out = nullptr` (or add a `head_row` argument) on every chunk where `PrefillChunk::run_lm_head == false`, and on the last chunk gather
hidden row `head_row = n-1-begin` into the head GEMV (M=1) and into the DSpark 3-layer drafter (targets 37,38,39). Per prefill that is 1 head row = 1.32 GFLOP
instead of `(n-matched)` rows (`13,371 GFLOP` for a 10,100-token cold prompt, test output). `plan_prefill` encodes this; `test_prefix_kv_radix` proves rows == 1.
Caveat: DSpark's 3 nextn layers keep a 128-slot ring (budgeted in the 43-layer snapshot). If the drafter needs its own context rows (not just the draft step on token N-1), set
`PrefillPlanOptions::dspark_context_rows` (max 128); it only affects the reported row count, not the chunking.

## 4. Eviction + host tier
- Pool-full alloc evicts LRU **unpinned leaves** first; interior blocks of live prefixes are never evictable (children keep them) and pinned sequences are never touched.
- Snapshot-full alloc strips the LRU unpinned snapshot (the block stays; the match simply backs off to a shallower snapshot).
- Optional host tier: set `cfg.spill/restore/drop_host` + `host_capacity_blocks`. `spill(SpillInfo)` must copy kv page + idx page (+ ring slot if `snap != kNoId`) to pinned host RAM and
  return a non-zero handle. `restore(handle, block, snap)` copies back during `acquire`. Use the `hipMemcpyAsync` queue of the *copy* engine; `acquire` is the sync point.
  (Recommendation: spill only when idle PCIe; a 74 KiB block restore is ~5 us at 14 GB/s, a 2.9 MB snapshot ~200 us, so keep snapshots sparse.)

## 5. Engram (w9/w5) interaction - IMPORTANT
Engram layers [1,14] hash n-grams up to `engram_max_ngram_size = 4` over *token ids*. A suffix prefill that starts at `matched` needs the **3 preceding tokens**
(`tokens[matched-3 .. matched-1]`) as left context for the first suffix rows, otherwise the first 3 suffix positions hash a truncated n-gram and diverge from a cold run.
*[engine/w9]* pass `left_ctx = tokens[max(0,matched-3) .. matched)` into `prefetch_chunk_async` for chunk 0. Cached positions issue **0 Engram lookups** (saves `M x 48` NVMe lookups per skipped chunk).

## 6. Genesis v2 integration hooks (env + order)
| hook | where | what to do |
|---|---|---|
| `VJ_FAST_PREFILL=1` | `fast_prefill_suite.hpp::fast_prefill()`, used by `prefill_chunk` | keep on; prefix cache only reduces `M` and moves `pos0` to `matched` (pos0 is already a parameter). Chunk size from `plan_prefill` must stay within the suite's tile rules (multiple of 64 is safe). |
| `VJ_BAR0_AR_BATCH=1` | `bar0_ar_batch_env()` in `vm_engine.cpp`, `vj_vm_bar0_ar_batch.hsaco` | unchanged; fewer chunks => fewer batched AllReduce launches. Do not skip AR for the 1-row head step. |
| MLA MTP/nextn fix | `vm_engine.cpp` ~5167 (line numbers drift; search the nextn MLA branch) | unchanged; nextn layers 40-42 have ring-only state, snapshotted with the other 40 layers. |
| w4 `kv_source_layer_ids [2,8,14,20]` | `ops/layer_plan.hpp` (`attn_kv_source_layer_id`) | block table is per *source* cache; consumers (L3-7, 9-13, 15-19, 21-39) own nothing and share the same table. |
| w4 ring rows (528 B) | `window_ring_write_kernel` (slot = pos % ring_slots) | snapshot = byte copy of the 43 rings; restore = byte copy back. No re-quantisation => bit exact. |
| w9 grouped MoE prefill | `vj_prefill_moe_grouped_dot8.hip` | consumes the suffix chunk only (M = 64..1024). Token buckets are per chunk, no cross-chunk state. |
| w9 Engram prefill cache | `vj_engram_prefill_cache` | skip cached positions; left-context of 3 tokens (section 5); the host-RAM LRU also serves the suffix chunk. |
| gpuq | n/a | all of the above is CPU; first GPU use must go through `gpuq run` with project approval. |

Suggested rollout: (1) allocate pools, no matching (`acquire` with n=0 path) -> byte-identical outputs; (2) enable matching with `stride=1` on a short fixture and diff logits against cold
prefill (must be bit-exact; the unit test is the CPU analogue); (3) switch to stride 8; (4) turn on the host tier.

## 7. Open items needing a decision (not guessed)
1. **Exact-hit logits**: a fully cached prompt still needs hidden/logits for token N-1. Either store them via `commit(..., tail_user_tag)` (engine keeps a small hidden-state side table keyed by the tag; 4 mHC streams x 5120 x 2 B = 40 KiB), or call `acquire` with `min_suffix_tokens=1` (recompute back to the last snapshot block: 512 tokens at stride 8, 64 at stride 1).
2. **Index-key cache sharing**: budget assumes each of the 8 index-source layers owns its key rows. If the engine shares fewer, change `kIdxRatios`/plane bytes only.
3. **Compressor carry-over** at block boundaries (ratio-2 pooling windows): assumed stateless at multiples of 2 tokens. If the compressor keeps a partial window or overlap rows, add them to `snapshot_bytes` and the ring snapshot copy.
4. **YaRN / absolute positions**: prefix reuse is position-exact (same tokens at same absolute positions from 0), so no RoPE re-rotation is needed; a shared prefix **must start at position 0** (radix root = BOS-prefixed prompt).
5. **Vision tokens** (image_token_id 129264): image embeddings are not a function of token ids alone; hash image content into the block hash (or exclude blocks with image tokens) before enabling multimodal reuse.
