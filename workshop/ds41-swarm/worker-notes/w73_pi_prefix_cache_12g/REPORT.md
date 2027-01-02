# W73 — Single-copy DS4.1 Prefix KV Cache in <= 12 GiB Host RAM

**Deliverable:** `/srv/dev-bulk/vj-ds41-swarm/w73_pi_prefix_cache_12g/prefix_cache_12g.patch` + this report.

**Offline discipline:** all work was CPU-only (`g++`, `git apply --check`, host unit test). No `/dev/kfd` access, no `gpuq`, and `/srv/dev-bulk/vj-ds41-swarm/repo` was never modified. The patch applies cleanly to the current worktree (`git -C repo apply --check prefix_cache_12g.patch` → OK).

---

## 1. Audit of existing repo support

Searched `core/` for `radix`, `prefix`, `kv_cache`, `snapshot`, `restore`, `server.cpp`, `vm_engine.*`:

| Existing component | What it actually covers | Gap for DS4.1 prefix caching |
|---|---|---|
| `core/prefix_cache.{hpp,cpp}` (`vegajet::prefix::RadixCache`) | Generic radix tree over **refcounted paged-KV blocks** (`BlockPool`), optional GDN/SSM recurrent snapshots, LRU leaf eviction. Used by `core/cont_batch`, `core/kv_ship`, tests. | No connection to `vm_engine.cpp` / DS4.1 CSA state; block-based paged KV, not the four CSA source layers' position-addressed `cmp`/`ikey`/`pool` + 128-token `win` ring. |
| `core/cont_batch.{hpp,cpp}` | Continuous batching scheduler over `RadixCache` (for generic engines). | Not used by DS4.1 pack `serve` (DS41 pack forces one request slot; `--slots >1 -> 1`). |
| `core/kv_cache.{hpp,cpp}` | Footprint calculator + Q8/Q4/TQ3 KV tier planner. | Planning only; not a cache. |
| `core/kv_ship.{hpp,cpp}` | Prefill-node -> decode-node page shipment; imports into `RadixCache`/`PageStore`. | Transport/paged-KV only; no DS4.1 CSA state, no host RAM cap/spill, no `win` ring. |
| `core/recurrent_snapshot.hpp`, `snapshot_recurrent()` / `restore_recurrent()` in `vm_engine.cpp` | GDN/PLE recurrent region snapshots for verify/tree rollback. | Only the regions listed in `RankState::recurrent_regions` (GDN/PLE); DS4.1 `csa_layers` regions were **not** registered as prefix-cacheable state. |
| `core/vm_engine.cpp` `setup_replica()` `csa_layers` / `csa_alloc()` | Allocates DS4.1 per-sequence CSA state inline in a local `std::map<int32_t, CsaLayer>`. | State pointers were local and discarded after setup; no host descriptor, no restore/upload path, no prompt-prefix hook. |

**Conclusion:** the existing `prefix_cache` is a different (paged-KV) abstraction and was left untouched. This patch adds a dedicated module, `core/prefix_cache_12g`, owning chunk hashing, radix/chunk trie, exact byte layout, <= 12 GiB host cap, LRU eviction, optional NVMe spill, and wires only the DS4.1 prompt-prefill path to it.

---

## 2. Exact DS4.1 KV-state audit (`v4.1-flash-1214-recipe-d`, 3x MI50)

Config facts (read from the pack config `config.json`, not guessed):
- `num_hidden_layers = 40`, `num_nextn_predict_layers = 3` (DSpark MTP; default `VJ_DS41_DSPARK=0` keeps the plan backbone-only at 40 layers).
- `compress_ratios`: layers 0..1 = `0`; layers 2..19 = `2`; layers 20..39 = `1`; MTP layers = `0`.
- `kv_source_layer_ids = [2, 8, 14, 20]` → sources **2, 8, 14** have ratio 2; source **20** has ratio 1.
- `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]` (only the four kv-source layers allocate `ikey`; later index-only layers only write `sel`/score scratch).
- `sliding_window = 128`, `head_dim = 512`, `index_head_dim = 128`, `index_topk = 512`, `max_position_embeddings = 1048576`.

### 2.1 What `vm_engine.cpp` actually allocates

From `setup_replica()` `struct CsaLayer { win, block, cmp, ikey, pool, sel, iqf, score }` and `csa_alloc`/`csa_rows`:

| State | Allocation (exact source formula) | Layers | Persistent across tokens? |
|---|---|---|---|
| `win[L]` | `window * (D + D/32) = 128 * (512 + 16) = 128 * 528 = 67,584 B` | **every CSA layer** (all 40 backbone layers; MTP layers have their own state only when DSpark is armed) | Yes — 128-slot ring (`slot = pos % 128`); prefix cache saves/restores it. |
| `cmp[S]` | `csa_rows(r) * 288 = ceil(ctx/r) * 288` | 4 kv-source layers (**2, 8, 14** r=2; **20** r=1) | Yes — compressed FP4 KV rows (288 B: 512 dim E2M1 packed + E4M3 block scales). |
| `ikey[S]` | `csa_rows(r) * (128 * 4) = ceil(ctx/r) * 512` | same 4 kv-source layers | Yes — indexer keys stored as dequantised E2M1 FP32 rows (512 B = 128 × fp32). |
| `pool[S]` | default `CsaPool` / `CsaIndexTail`: `r * 2 * 512 * 4` = **8,192 B** for r=2; **not allocated** for source 20 (r=1, no gate pool). With `VJ_DS41_KV_COMP_FUSE=1`, `kv_comp_fused` allocates `2048*4 = 8,192 B` for **all 4** sources (+ `sync` 576 B scratch that self-resets/zeroes at sequence start). | 3 sources default (24,576 B) or 4 with KV_COMP_FUSE (32,768 B) | Yes — small per-source compressor state; cached (fixed size per chunk snapshot). |
| `sel`, `score`, `iqf`, candidate mask, `block` (draft KV) | per-token scratch / draft scratch | various | **No** — overwritten every token (or reset-zeroed); not part of prefix state. `sel` is regenerated identically by the restored `ikey`/score path. |

**Replication across ranks:** in the 1214 TP3 plan the mixer is replicated (`ds41_replicate_mixer` true) and even with `VJ_DS41_SHARD_ATTN_TP3`/`24-16-24` head sharding, only `attn_q_b` / `q` RoPE / `csa_attn` heads / `wo_a` / `wo_b` are sharded; compressor/indexer projections, ring writes, `cmp`/`ikey`/`pool`/`win` updates and the single `wo_b` AllReduce leave every rank with **bit-identical** KV state. Therefore the host cache stores **one single copy**; the engine downloads from rank 0 and uses `Backend::upload_many_same()` to stage the host source once and upload it to all 3 ranks.

### 2.2 Exact bytes per token and context size

Per token scanned by the 4 source layers:
- **cmp:** `3 × (288 / 2) + 288 / 1 = 432 + 288 = 720 B/token`
- **ikey:** `3 × (512 / 2) + 512 / 1 = 768 + 512 = 1,280 B/token`
- **compressed total:** **2,000 B/token** (cmp 720 + ikey 1,280)

Fixed state (not per-token):
- **win:** `40 × 128 × 528 = 2,703,360 B` (**2.578 MiB**)
- **pool:** `24,576 B` default (3 sources) or `32,768 B` with `VJ_DS41_KV_COMP_FUSE=1` (4 sources)

| Context | Compressed `cmp+ikey` | + fixed win/pool (default / KV_COMP_FUSE) | Total |
|---|---:|---:|---:|
| **128K** (131,072 tok) | `2000 × 131072 = 262,144,000 B` = **250.0 MiB** (262.14 MB) | `2,703,360 + 24,576/32,768 = 2,727,936 / 2,736,128 B` | **264,871,936 B = 252.60 MiB** (264.87 MB) / 264,880,128 B with KV_COMP_FUSE |
| **1M** (1,048,576 tok) | `2000 × 1048576 = 2,097,152,000 B` = **2000.0 MiB** (1.953 GiB) | `2,727,936 / 2,736,128 B` | **2,099,879,936 B = 2002.60 MiB ≈ 1.956 GiB** (2.100 GB) / 2,099,888,128 B with KV_COMP_FUSE |

**Reconciling the brief's `128K ~114 MB` / `1M ~890 MB`:**
- `cmp` alone is `720 B/token` → 128K = **90.0 MiB** (94.4 MB), 1M = **720 MiB** (755 MB); the `128K` compressed total including `ikey` is **250.0 MiB** and 1M is **2000.0 MiB**.
- The 128K ≈ 114 MB / 1M ≈ 890 MB figures in the brief correspond to ~870–890 B/token, i.e. they appear to omit most of `ikey` (or assume a compressed `ikey` layout). Actual `vm_engine.cpp` stores `ikey` as `128 × fp32 = 512 B` per compressed row (`csa_alloc(csa_rows(ratio) * 512, ...)`, `ikey_stride = idx_dim * 4`), so the true per-token compressed state is **2,000 B/token**; the cache cap, chunk sizing, and unit test use the exact measured allocation bytes above, not the rough estimate.
- The `win` ring is a **fixed 2.578 MiB** per snapshot (128 slots per 40 layers), not a per-token array. Storing a window snapshot for **every** 128-token chunk costs `2,703,360 B / 128 = 21,120 B/token` (very expensive); therefore the module treats per-chunk window snapshots as optional LRU-evictable payload and restores from the deepest stored window **anchor**, with the caller prefilling/replaying any remaining tokens (≤ 128 tokens when the matched node has its own anchor; design supports reprising from a shallower anchor).

---

## 3. Cache design (implemented in `core/prefix_cache_12g.{hpp,cpp}`)

1. **Chunk-hashed radix / trie**
   - Fixed 128-token chunks (`kChunkTokens = 128`). Each node stores its 128 exact token ids and a 128-bit chunk hash (`h0/h1` FNV/mix); children are keyed by hash and every match does an exact token `memcmp` — a hash collision cannot return a wrong prefix.
   - `match()` walks once from root, O(chunks); `restore()` walks the same path and touches LRU timestamps.
   - Supports divergence inside a chunk (matches only complete cached chunks), longer prompts with partial tail (matches full chunks), branches sharing prefix chunks, and arbitrary chunk-aligned hits.

2. **Exact chunk byte layout**
   - `Layout::regions` mirrors the engine `prefix_kv_regions` order: `Window`, `Cmp`, `Ikey`, `Pool`.
   - A chunk starting at token `S` (multiple of 128) stores:
     - `Cmp`/`Ikey`: rows `[S/ratio, (S+128)/ratio)` at byte offset `(S/ratio)*row_stride`, slice `(128/ratio)*row_stride` (ratio 1/2 both divide 128).
     - `Pool`: full fixed snapshot bytes.
     - optional `Window`: all 40 × 128 × 528 B ring bytes at this chunk's end.
   - `Layout::bytes_at(tokens)`, `compressed_per_token_bytes()`, `fixed_state_bytes()` and `summary()` report the exact audit numbers above.

3. **Strict <= 12 GiB host RAM pool + LRU + NVMe spill**
   - `kHardCapBytes = 12 GiB` and `kDefaultCapBytes = 12 GiB`; `PrefixCache` constructor clamps any request (`clamp_capacity`) to `<= 12 GiB`; `VEGAJET_PREFIX_CACHE_GIB` parse also clamps `64` -> `12 GiB`.
   - Host RAM is allocated **lazily** (no 12 GiB reservation at startup): `bytes_used` counts chunk data + optional window blob + token metadata; `check_invariants()` asserts `bytes_used <= capacity` and tree/accounting consistency.
   - Eviction order when adding a chunk: (a) optional Window snapshots in LRU order (they are 2.7 MiB each), (b) if a live spill directory exists, spill LRU compressed payload to NVMe and free RAM copy, (c) without spill (or when all spillable), drop LRU leaf nodes not on the protected current prefix chain. If a single protected chain cannot fit, insertion fails closed and the cache stays <= cap.
   - Spill files are `chunk_<id>.bin` under the configured directory; restore transparently reads spilled chunks from disk (counted in `spill_reads`). `clear()`/destructor remove spill files.

4. **Environment contract**
   - `VEGAJET_PREFIX_CACHE` — default on for DS4.1 plans; `0/off/false/no` disables.
   - `VEGAJET_PREFIX_CACHE_GIB` — default **12**; clamped strictly to `<= 12 GiB` (`parse_cache_gib_bytes`).
   - `VEGAJET_PREFIX_CACHE_SPILL` — unset/empty = no spill; `1/on/true/yes/auto` = default directory `/srv/dev-bulk/vj-prefix-cache`; any other value = explicit directory path.
   - The cache is automatically left off for non-DS4.1 plans, multi-slot continuous batching (`max_batch_slots != 1`), DSpark/MTP draft plans, and `--dump-hidden` runs (fail-safe, no behavior change).

5. **Engine integration (`core/vm_engine.cpp`, `core/vm_engine.hpp`)**
   - `setup_replica()` now records every persistent CSA region at its `csa_alloc` site (`kv_record`, deduplicated by VA): 40 `win` regions, 4 `cmp`, 4 `ikey`, 3 or 4 `pool` regions. No allocation or dispatch changes; only metadata vector (`RankState::prefix_kv_regions`).
   - `VmEngine::create()` calls `prefix_cache_setup()` once: verifies all replicas/ranks have the same region map (metadata equal, per-rank VAs stored separately), builds `Layout`, creates `PrefixCache`, logs the cap/layout summary.
   - Hook lives **only in `prefill_batch()`** (the path used by both `vegajet bench` and `vegajet serve` `generate()`), never in `step()` / decode: zero per-token decode overhead and no change to the 104.99 tok/s Raw M=1 spine.
   - On prompt start: `prefix_cache_restore_prompt()` matches prompt chunks, finds the deepest stored Window anchor on the matched path, calls `reset_sequence()` via `before_write`, then:
     - downloads each chunk's compressed delta from **rank 0 only** (`StateIO::read` -> `Backend::download(rank0,...)`),
     - uploads each delta / the anchor window to **all ranks** with one `Backend::upload_many_same()` per slice (single host source, replicated destinations),
     - sets `*pos = anchor_tokens` and `prefix_start = anchor_tokens`; if the hit covers the entire prompt, the final token is re-run at position `N-1` idempotently (same deterministic KV row/slot, head produces exact next token).
     - If a matched node has no window snapshot (e.g. evicted), the restore walks to a shallower ancestor anchor and returns `anchor_tokens < matched_tokens`; `prefill_batch` then prefills from that anchor (the `<=128`-token SWA replay path when the missing anchor is one chunk; exact because the anchor's ring and compressed rows are restored and the replay reproduces the deterministic rows).
     - On hard I/O failure, engine resets state and falls back cleanly to normal prefill from 0 (generation correctness never depends on cache success).
   - During prefill, at every 128-token boundary `prefix_cache_save_boundary()` downloads `cmp`/`ikey` slices (row range for that chunk), `pool`, and the 128-slot `win` ring from rank 0 and inserts/updates the chunk node; batch-prefill chunk sizes are capped to land exactly on 128 boundaries so the ring is captured at the true boundary. Already-cached nodes only refresh LRU (no redundant PCIe data read; missing window fills are read separately).
   - Every cache hit logs `[vegajet] prefix cache HIT: matched=... restored=... chunks, ms (tok/s cached-prefix read)`.

---

## 4. CPU unit test (`tests/test_prefix_cache_12g.cpp`)

Built CPU-only (`g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic`) and run; output:

```
DS4.1 KV audit: compressed=2000 B/tok (cmp 720 + ikey 1280), fixed=2,736,128 B
  (win 40x128x528 + pool 4x8192); state@128K=264880128 B (252.6 MiB), @1M=2099888128 B (2002.6 MiB)
layout: regions=52 (win=40 cmp=4 ikey=4 pool=4) compressed=2000 B/tok fixed=2736128 B
  chunk_data=288768 B win=2703360 B bytes@128K=264880128 B bytes@1M=2099888128 B
save/restore byte integrity: 4784128 bytes exact (0 mismatches)
LRU eviction: cap=1157120 B, used=1157120 B, evicted=1 chunks, nodes=4 (invariants OK)
NVMe spill: 3 chunks spilled, 3 spill reads, RAM used=290816 B <= cap=578560 B, restore exact
test_prefix_cache_12g: OK (hash match, 12 GiB cap/LRU, exact save/restore, NVMe spill)
```

What it proves:
1. **Layout audit + cap:** exact `2000 B/token` compressed, `2,736,128 B` fixed (52-region kv_comp_fused shape; default omits the ratio-1 pool region), exact `bytes_at(128K)` / `bytes_at(1M)`; default/hard cap both `12 GiB`; `parse_cache_gib_bytes("64") == 12 GiB`; `parse_spill_dir("1") == /srv/dev-bulk/vj-prefix-cache`.
2. **Exact hash matching:** full 8-chunk hit, longer prompt partial-tail handling, divergence inside chunk 3 → 3 chunks, 500-token prompt → 3 full chunks, changed first token → 0, branch sharing first 2 chunks then diverging gives branch=4 chunks while original remains 8; `check_invariants()` passes; exact token compare prevents wrong hits.
3. **Exact save/restore byte integrity:** fake 1024-token state (all 52 regions including 40 window rings + cmp/ikey/pool) filled with deterministic pseudo-random bytes; save 8 chunks; zero device state; restore with `before_write` hook; compare every compressed row slice + full window/pool regions = **4,784,128 bytes exact, 0 mismatches**. Also tests window-anchor fallback: under tight capacity with LRU window eviction, matched 3 chunks restores from anchor 1 chunk (`anchor_tokens=128`) and `check_invariants()` passes.
4. **LRU eviction under cap:** 4 one-chunk branches fill the cap; match touches branch 0; adding branch 4 evicts the LRU leaf (branch 1) only, retaining branches 0/2/3/4; `bytes_used <= cap`; invariants OK. A single chain larger than the cap fails closed on the overflowing chunk with `bytes_used <= cap`.
5. **NVMe spill:** with 2-chunk cap and a temp spill dir, 4-chunk prompt spills 3 chunks to `chunk_<id>.bin`, stays under cap (`290,816 B <= 578,560 B`), restores all 4 chunks byte-identically via 3 spill reads.

Additional offline verification:
- `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check prefix_cache_12g.patch` → clean.
- Patched `core/vm_engine.cpp` syntax-checked with the repo's CPU build flags/include paths (`g++ -std=c++17 -fsyntax-only ...`) → no errors (only pre-existing unrelated unused-variable warnings).
- Patch dry-run applied to a clean base copy and the module+test compiled/ran from the patched tree.

---

## 5. Performance expectation and zero-regression argument

- **Cached prefix read rate:** for a 128K full hit the host transfers ~265 MB once to the backend and broadcasts via `upload_many_same` to 3 ranks (no host-side 3× copy; GPU state restore is a few bulk downloads/uploads, not prefill compute). Even at a conservative 0.5 GB/s effective PCIe broadcast, 265 MB takes ~0.5 s → `131072 / 0.5 ≈ 260,000 tok/s`, far above the 10,000+ tok/s target. For 1M (~2.10 GB) at 0.5 GB/s → ~4.2 s → ~250,000 tok/s. The engine log line reports the measured effective tok/s per hit. If a prefix hit diverges at an internal chunk boundary whose window snapshot was evicted, the restore falls back to the deepest stored anchor and replays the remaining chunks (≤ 128 tokens per missing anchor chunk); default per-chunk window capture keeps anchors resident for typical 10K–128K agent prompts and LRU keeps recent anchors under the 12 GiB cap.
- **Decode spine untouched:** `step()`, `run_token_program()`, verify, and all decode dispatch code are unchanged. The only hot-path additions are confined to `prefill_batch()` prompt boundaries, plus a cheap setup metadata record. With `VEGAJET_PREFIX_CACHE=0` the only difference is the metadata vector in setup. No host RAM is committed until chunks are saved; the cache never exceeds `capacity_bytes <= 12 GiB`.
- **Correctness:** restore writes the exact saved bytes for `cmp`, `ikey`, `pool`, and the 128-slot `win` ring to every rank, and resets all per-token scratch/value/barrier state first. The unit test proves zero byte drift across the full state layout and the window-anchor fallback. For a full-prompt hit the final token is re-executed idempotently to obtain the head prediction without changing the restored KV bytes.

## 6. Patch file map

- `core/prefix_cache_12g.hpp` — new public layout/StateIO/PrefixCache API + 12 GiB/default/spill env parsers.
- `core/prefix_cache_12g.cpp` — new chunk hash/trie, LRU eviction under cap, NVMe spill, exact chunk encode/decode & restore.
- `tests/test_prefix_cache_12g.cpp` — new CPU unit test.
- `CMakeLists.txt` — add `core/prefix_cache_12g.cpp` to `vegajet_core`, register `vj_test(test_prefix_cache_12g)`.
- `core/vm_engine.hpp` — `RankState::PrefixKvRegion` + `prefix_kv_regions`; `VmEngine` cache members/helpers.
- `core/vm_engine.cpp` — record persistent CSA regions at `csa_alloc` sites; setup cache in `create()`; restore/save hooks only in `prefill_batch()`.
