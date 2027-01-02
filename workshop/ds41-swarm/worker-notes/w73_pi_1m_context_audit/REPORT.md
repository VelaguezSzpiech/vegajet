# W73 — 1M-Context Enablement & Audit (DeepSeek-V4.1-Flash-1214, 3× MI50)

**Scope:** offline CPU + compilers + Python only. `/dev/kfd` was never opened, `gpuq` was never invoked, and
`/srv/dev-bulk/vj-ds41-swarm/repo` was never modified. All outputs are in
`/srv/dev-bulk/vj-ds41-swarm/w73_pi_1m_context_audit/`.

**Deliverables**
| File | Purpose |
|---|---|
| `ctx_1m_fixes.patch` | Clean `git apply`-able fix set (224 lines, 3 files). Applies to the repo working tree snapshot at 2026-12-18 ~17:52 (HEAD `df41fc7` + concurrent W71 working-tree edits); `git apply --check` passes and both patched TUs were compiled with the repo's `-O3 -std=c++17` flags. |
| `niah_eval.py` | Live NIAH recall harness for `32K / 128K / 512K / 1M` contexts (stdlib only; `--dry-run` offline self-test; auto `gpuq` server launch; exact tokenizer-based haystack sizing; 8 MiB body guard; HTTP-400 auto-shrink; cooldown). |
| `REPORT.md` | This audit. |
| `work/` | Offline reproduction harness: `vram_audit.cpp` (MockBackend arena sizing with real pack metadata), `apply_patch.py` (patch generator), probe object archives. |

---

## 0. Executive Summary — Three 1M Blockers Found and Fixed

1. **45 GiB of wasted, ctx-linear VRAM allocations (hard 1M blocker).**
   `setup_replica` unconditionally allocated a universal-VM per-layer KV/latent cache for every `bd.mixer[L]` layer
   based on the model blueprint, even for a fully standalone DS41 plan that never reads it. With
   `kv_lora = 512`, `qk_rope = 64`, that is `2 * (512 + 64) = 1152 B/token/layer × 40 layers = 46,080 B/token`
   = **45.0 GiB at ctx = 1,048,576**. In the real 30.5 GiB arena the engine failed during attach with
   `replica 0: rank 0: no room for the state of layer 2` (layers 0+1 consume 2.25 GiB, layer 2 needs a third 1.125 GiB).
   **Fix:** allocate the universal-VM `k_cache/v_cache/latent_cache/rot_key_cache` only for layers that actually
   bind a universal-VM mixer opcode (`PagedKvStore`, `FlashDecodeGqa`, `LatentAttention`, `Gdn*`, `MlaAbsorb`,
   `Indexer*`, `KPool*`, `QkNormRopeKv`) or the Ling straight-MLA kernels (`LingMlaPost`, `LingMlaLatent`);
   DFly2 (`dfly2::env_dir()`) keeps the old allocation for its target layers. Zero kernel/dispatch change.

2. **`kCsaFastSinglePosCut = 513` off-by-one at token 513 for the ratio-1 layers 20..39.**
   The short kernels (`vj_ds41_sol_csa`, `vj_ds41_csa_fast`) guard `pos <= 512` **and** `cv = (pos + 1) / ratio <= 512`.
   Layers 20..39 have `compress_ratios = 1` and `kv_src = 20`, so at `pos = 512` they have `cv = 513 > 512`
   (`n_sel = 512`). With `VJ_DS41_CSA_SPLITKV=0` (`wph == 1`) the host selected the short kernel for `pos < 513`,
   so `sol_csa` refused at `pos = 512` (wrote status=1, produced no output). Additionally `sol_csa` was only kept
   up to `pos = 128` when split-KV was on, because the SOL cut was tied to the split-KV grid-shrink cut; this
   interaction also depended on the raw replay spec cache *not* rebuilding at pos 128 (it accidentally kept the
   SOL kernel through pos 511).
   **Fix:** ratio-aware `csa_fast_single_pos_cut(ratio)` (`ratio==0 → 513`, `ratio==1 → 512`, `ratio>=2 → 513`;
   derived from `pos <= 512` and `cv <= 512`), used by `pack_csa_attn` and by the setup grid cut. When SOL replaces
   `csa_fast`, the cut is now the SOL capability cut (`512` ratio-1 layers, `513` ratio-0/2 layers) independent of
   `in.wph`; the baseline handoff grid is `csa_attn_grid_x(in.wph, cut, lheads)` (wph=4 → 256 WGs). Verified:
   `grid_patches` = `cut=512 × 20` (layers 20..39) + `cut=513 × 20` (layers 0,1,2..19) for both split-KV on and off.

3. **Raw prebaked-replay spec cache only keyed two position bands (stale kernel/grid hazard).**
   `RawTokenReplay::slices[i]` caches prebuilt AQL specs keyed only by `slice.context`; `context` only flipped
   `pos >= 128` under `VJ_DS41_RAW_CSA_WOA_FUSE=1` and `pos < 512` under `VJ_DS41_SKIP_IDX_SHORT`. Kernel/grid
   switches performed by `apply_grid` at 128/512/513 did not all change the key (e.g., with fusion off and skip-idx
   on, only bit 8 changed). Combined with the skip-idx path (which is valid only because `sol_csa` uses identity
   selection for `cv <= n_sel`), this was a latent correctness hazard for decode crossing a cut, for verify plans
   (where `sol == false` so `csa_fast`, which always reads `sel`, would get no identity shortcut), and for the
   ratio-1 cut. **Fix:** `slice.context` now carries explicit high-bit bands for `pos >= 128`, `pos >= 512`,
   `pos >= 513` (low 3 bits keep their fuse semantics, bit 8 keeps skip-idx semantics), and `skip_short_idx` is
   gated to `ds41_verify_rows(plan_) == 0` (raw SOL plans only). This makes the observed short-context behaviour
   explicit with no perf change: `pos 0..511` SOL short kernel (256 WGs), `pos >= 512/513` baseline `csa_attn`
   split-KV (`wph=4`, 256 WGs).

**Measured result (host-memory MockBackend, real pack metadata, `upload_weights=false`):**

| Config | Launches | Rank 0 weights | Values | Arena used (r0) | Arena 30.5 GiB free (r0) | Rank 1 free | Rank 2 free |
|---|---:|---:|---:|---:|---:|---:|---:|
| ctx=512, raw promoted | 383 | 27.9990 GiB | 0.0003 GiB | 28.0070 GiB | 2552.8 MiB | 2868.1 MiB | 2552.9 MiB |
| **ctx=1,048,576, raw promoted** | 383 | 27.9990 GiB | 0.0003 GiB | **29.9641 GiB** | **548.8 MiB** | 864.1 MiB | 548.9 MiB |
| ctx=1,048,576, default verify=6 + cascade | 599 | 27.9990 GiB | 0.0041 GiB | 30.2296 GiB | 276.9 MiB | 593.1 MiB | 277.0 MiB |
| ctx=1,048,576, **unpatched** | 383 | — | — | — | **FAILED** | — | — |

With the 22 MiB shared-score patch included, 1M leaves **548.8 MiB free on the worst rank** (r0/r2) in the
30.5 GiB arena. No weights or hot-tier offsets change. Short-context (`--ctx 512`) setup used is unchanged except
for the reduced score scratch; the dispatch graph/kernel selections at `pos < 128` (where the 104.99 tok/s Raw M=1
spine was certified) are identical.

---

## 1. VRAM Budget at `--ctx 1048576` (exact per-rank accounting)

Measured total weights = **83.689 GiB** over 3 ranks (matches the attribution ledger `83.69 GiB`):
- rank 0: **27.9990 GiB**
- rank 1: **27.6911 GiB** (0.308 GiB lighter: 16-head shard vs 24 on r0/r2)
- rank 2: **27.9989 GiB**

Arena = 30.5 GiB/card. Rank 0/2 headroom after weights + values: `30.5 - 27.9990 - 0.0003 = 2.5007 GiB`
= **2560.7 MiB**. At ctx = 1,048,576 the engine uses **29.9641 GiB**, leaving **548.8 MiB free**.

### 1.1 State allocated by the DS41 raw plan (ctx = 1,048,576)

`context_capacity() = opt_.ctx = 1,048,576`; `csa_rows(r) = ceil(ctx / r)`.
Source/consumer mapping from the lowered plan: `kv_source = [2, 8, 14, 20]`, `index_source = [2, 8, 14, 20, 24, 28, 32, 36]`;
layers 2..19 have ratio 2, layers 20..39 have ratio 1 (layer 20 is the ratio-1 KV+index source).

| Buffer | Formula (per rank) | Size at 1M | Exact code site (`core/vm_engine.cpp`) |
|---|---|---:|---|
| `ikey` layer 2,8,14 | `524,288 × idx_dim(128) × 4 B` each (`512 B/row`) | 3 × 256.0 MiB = 750.0 MiB | `kTagCsaIndexTail` has_pool: `csa_rows(ratio)*ikey_stride` |
| `cmp` layer 2,8,14 | `524,288 × 288 B` each | 3 × 144.0 MiB = 432.0 MiB | same (`cmp_stride = 288`) |
| `ikey` layer 20 (ratio 1) | `1,048,576 × 512 B` | 512.0 MiB | same, `ratio = 1` |
| `cmp` layer 20 (ratio 1) | `1,048,576 × 288 B` | 288.0 MiB | same (exact fit: 301,989,888 B) |
| **`ikey` + `cmp` subtotal** | | **2,000.0 MiB (1.9531 GiB)** | |
| `win` window ring | 40 layers × `128 × 528 B` | 2.578 MiB (ctx-independent) | `csa_alloc(128*528)` per layer |
| candidate mask | `ceil(ctx/1)` rounded to 256 B | 1.000 MiB | `csa_cmask_va` (shared) |
| `sel` | 8 index-source layers × 2 KiB | 16 KiB | `cs.sel` (512×4 B) |
| `pool` | 3 ratio-2 source layers × 8 KiB | 24 KiB | `csa_alloc(ratio*2*dim*4)` |
| index score scratch | **4.0 MiB shared (was 26.0 MiB)** | 4.0 MiB | kTagCsaScoreSelect; see §1.2 |
| `iqf` scratch | 8 × `32×128×4 B` | 128 KiB | `cs.iqf` |
| SPLIT-KV workspace | `vjmla_abi::kSplitWsBytes` | 954,368 B (0.910 MiB) | `s.csa_splitkv_ws` |
| SOL CSA planes | `vjsol::kCsaBytes` (`kSplitWsBytes + 4096`) | 958,464 B (0.914 MiB) | `sol_csa_va` (safe for baseline split workspace) |
| RoPE tables | 2 classes × 32 f32 inv_freq | **256 B total** | `csa_rope_table` |
| value arena | measured at ctx=1M | 0.0003 GiB (0.31 MiB) | `s.values_bytes` |
| fixed kernel args/state (page table etc.) | measured from used − weights − values − CSA items | ~a few MiB | (total measured state = 1.9648 GiB = 2012.0 MiB) |

Check: `2000 + 2.578 + 1.0 + 0.016 + 0.024 + 4.0 + 0.128 + 0.910 + 0.914 = 2009.57 MiB ≈ 1.9625 GiB`
versus measured `used − weights − values = 29.9641 − 27.9990 − 0.0003 = 1.9648 GiB` (2012 MiB); the ~2.4 MiB
difference is the rounded print of the 4-decimal GiB fields. **Actual state is ~1.965 GiB/card ≈ 5.90 GiB across
the 3 cards**, not ~0.87 GiB/card. The prompt's 0.87 GiB estimate omitted the ratio-1 layer 20 cache (800 MiB)
and/or extra source layers; the ratio-1 source alone is 40% of the budget. Even so, it fits with **548.8 MiB**
to spare on the worst rank.

### 1.2 Buffers that scale linearly with `ctx` unnecessarily

- **Universal-VM MLA/GQA caches (45.0 GiB at 1M) — fixed.** `setup_replica`'s `state_buf("latent_cache",
  ctx*D.kv_lora*2)` + `rot_key_cache(ctx*D.qk_rope*2)` per layer was allocated for all 40 layers regardless of
  plan. On a fully standalone DS41 plan, `LatentAttention`/`PagedKvStore`/`FlashDecodeGqa` never appear
  (`legacy ops: 0`), so this was pure waste and the #1 1M blocker (`no room for the state of layer 2`).
  The same gating covers `k_cache`/`v_cache` for GQA/SWA layers. Guarded by a plan-derived predicate, so Ling
  hybrid/VM plans and DFly2 are unaffected.
- **Index score scratch — fixed (22 MiB/rank saved).** `kTagCsaScoreSelect` allocated `4*n_max` per index-source
  layer: layers 2/8/14 (ratio 2) 2 MiB each + layers 20/24/28/32/36 (ratio 1) 4 MiB each = **26 MiB**. The fused
  raw kernel writes and fully consumes `score[]` inside one dispatch (never live across launches), so one shared
  max-size scratch (**4.0 MiB**) is sufficient; measured free improved from 526.8 MiB → **548.8 MiB**.
- **RoPE table — already minimal.** `csa_rope_table` uploads only `ds41::inv_freq()`: 32 fp32 per class = **128 B**.
  There is no `[ctx][dim]` cos/sin table anywhere in the DS41 path (the universal-VM `blueprint::rope_inv_freq`
  sites are also inv_freq vectors only). Angles are computed live as `float(pos) * inv_freq[i]`, so there is
  **no table truncation at pos = 1,048,575**.
- **Window ring — already bounded.** `win` = 128 slots × 528 B = 67,584 B per layer regardless of ctx
  (128-token SWA ring). `sel` = 2 KiB, `pool` = 8 KiB, candidate mask = 1 B per compressed row (1 MiB at ratio 1).
- **Necessary linear buffers.** `ikey` (512 B/compressed row) and `cmp` (288 B/compressed row) are the actual
  KV/index caches for the 4 source layers; they must scale with ctx. Layer 20 (ratio 1) dominating at 800 MiB is
  inherent to the checkpoint's `compress_ratios[20] = 1`.

### 1.3 Default `serve` verify stack at 1M

With `VEGAJET_DS41_VERIFY=6` + `VEGAJET_SPEC_CASCADE=1` (the default `vegajet serve` stack, 599 launches), the
patched engine also creates at ctx = 1,048,576: used 30.2296 GiB, **free 276.9 MiB** on r0/r2 (values 4.1 MiB,
state ~2.227 GiB). It fits inside 30.5 GiB, but with only 277 MiB margin. `niah_eval.py` defaults
`VEGAJET_DS41_VERIFY=0`, `VEGAJET_SPEC_CASCADE=0` to certify the lossless Raw M=1 spine; verify M>1 long-context
correctness is outside this audit's kernel list (recommend a separate live verify-at-1M pass before enabling the
default verify stack at 1M in production).

---

## 2. int32 / size_t Overflow Audit (`pos = 1,048,575`, `cv = 1,048,576`)

Key maxima at ctx = 1,048,576: `pos_max = 1,048,575`; `cv_max = (pos+1)/ratio` = 1,048,576 (ratio 1) / 524,288 (ratio 2);
`idx_max = cv_max − 1` = 1,048,575; `n_max = csa_rows(ratio)` = 1,048,576 / 524,288.

| File / expression | Type at evaluation | Max value at 1M | Overflow threshold | Verdict |
|---|---|---:|---:|---|
| `vm_engine.cpp` `csa_rows()` | `uint64_t` | 1,048,576 | 2^64 | safe |
| `vm_engine.cpp` `csa_alloc(bytes)`, `score_need = n_max*4`, `ikey_bytes = n_max*dim*4`, cmask `(n+255)&~255` | `uint64_t` | 4,194,304 / 536,870,912 / 1,048,576 | 2^64 | safe |
| `vm_engine.cpp` `patch_positions` kind 3: `pp.base + uint64_t(pos/div)*pp.stride` | `uint64_t` | `1,048,575 × 512 = 536,870,400` (ikey) / `×288 = 301,989,600` (cmp) | 2^64 | safe |
| `vm_engine.cpp` kind 0/1/2/4: `pos`, `(pos+1)/ratio`, `pos+1-ratio`, `pos+draft_offset` | `uint32_t` | 1,048,576 | 2^32 | safe (`pos+1` cannot wrap at ctx ≤ 2^32−1) |
| `vm_engine.cpp` `apply_pos_patches` (M>1 verify copy), `rebase_tok_state` | `uint64_t`/`uint32_t` | same | 2^64 / 2^32 | safe |
| `vm_engine.cpp` `csa_rope_table` upload | `f.size()*4` = 128 B | 128 | — | safe (no ctx table) |
| `vm_ds41_dispatch.cpp` `pack_csa_attn` (`m.pos`, `m.pad=ratio`, checks `ratio<=16`, `n_sel<=512`, qh/oq bytes) | `uint32_t` / `uint64_t` | fields ≤ 1,048,576; byte checks `uint64_t` | — | safe |
| `vm_ds41_dispatch.cpp` `pack_idx_score` grid `n_max * 256` | `uint32_t` (`fin`) | 1,048,576 × 256 = 268,435,456 | 2^32 (at ctx ~16.7M) | safe at 1M; legacy non-fused path launches 1M WGs (perf note) |
| `vm_ds41_dispatch.cpp` `pack_raw_idx_score_select` / `pack_idx_tail_fused`: `n` patch `(pos+1)/sr`, strides 512/288, base pointers uint64 | `uint32_t` + `uint64_t` | 1,048,576 / strides | — | safe (kind-3 row pointers patched host-side in 64-bit) |
| `vj_ds41_sol_csa.hip`: `unsigned(idx) * a.cmp_stride` | **uint32_t multiply** | max `511×288 = 147,168` under fixed cut (without cut: `1,048,575×288 = 301,989,600`) | 2^32 at idx 14,918,929 | safe at 1M (7% of 2^32); cut fix caps idx ≤ 511 anyway |
| `vj_ds41_sol_csa.hip`: window slot `(pos+1+t)&127`, `slot*528`, `head*256+tid`, `float(a.pos)*tab[pair]` | uint32 / float | ≤ 67,056 / ≤ 16,384 / 1,048,575 | 2^32 / 2^24 (float exact) | safe |
| `vj_ds41_csa.hip` `csa_resolve_row` / `csa_attn_body`: `(size_t)(uint32_t)idx * (size_t)a.cmp_stride` | `size_t` (64-bit) | 301,989,600 | 2^64 | safe |
| `vj_ds41_csa.hip` `cmp_visible = (a.pos + 1u) / a.pad` | `uint32_t` | 1,048,576 | 2^32 | safe |
| `vj_ds41_csa.hip` `block_key_from_scores`: `lo = b*bs`, `hi = lo+bs` | `uint32_t` | lo ≤ 1,048,568; hi ≤ 1,048,576 | 2^32 | safe |
| `vj_ds41_csa.hip` `idx_select_fast`: `nb = (n+bs-1)/bs` (131,072), `atomicAdd` hist counts (≤n), `ballot` mask `1ull<<lane` (lane≤63), shifts only up to 24 (`pass==3` short-circuits the 32-bit shift) | uint32/uint64 | ≤1,048,576 | 2^32 / shift<64 | safe |
| `vj_ds41_csa.hip` `sel_s[j]` LDS staging: `j < cmp_n ≤ 512` | uint32 | 512 ints = 2 KiB inside 512-float window | exact fit | safe |
| `vj_ds41_csa_attn_ultra.hiph` (source of `vj_ds41_csa_fast.hsaco`; there is **no** `vj_ds41_csa_fast.hip`): `uint32_t(idx) * size_t(a.cmp_stride)` → promoted 64-bit; window `slot * size_t(win_stride)` | `size_t` | ≤ 301,989,600 (short kernel only pos ≤ 512 → idx ≤ 511) | 2^64 | safe |
| `vj_ds41_raw_idx_score_select.hip`: `size_t(h)*dim`, `size_t(t)*dim`, `score[t]`/`sel[j]` indices, `cand_mask + lo` (lo = b*8), 8-byte mask store at 8-aligned lo, `__ballot` 64-bit | `size_t` / `uint32_t` | t ≤ 1,048,575; lo ≤ 1,048,568; hist counts ≤ 1,048,576; `int32_t` sel values ≤ 1,048,575 < 2^31 | 2^32 / 2^31 | safe; parallel note: single 256-thread WG scans `n` rows × 32 heads × 128 dims (layer 20 at 1M reads 512 MiB `ikey` per token) — O(ctx) decode cost, future multi-WG opportunity, not touched by this patch |
| `vj_ds41_rope_ring_device.hpp`: `tab[(d+j-448)>>1]` (≤31), `float(pos)*tab`, ring `ring_dst + uint64_t(start_pos & 127)*528`, side pair `size_t(pair_index>>5)*dim` | uint32 / float / `size_t` | 67,056 / ≤ 512×64 | — | safe |
| `vj_ds41_sol_chain.hip`: `float(pos)*freq`, ring store `uint64_t(start_pos&127)*528`, trunk SRD offsets `16*i` / `2*i` / `soff+(b<<1)` with `i = row*40+…`, `tb_store_f32(y, row)` | uint32 offsets into MUBUF SRD (size field `0x7fffffff`), float for angle | max trunk code offset ≈ 7.86 MB (rows=12288); scale plane 983,040 B; qh row ≤ 12,288 | 2^31 (2 GiB SRD) | safe (≈270× headroom) |
| `vj_mla_flash_prefill.hip`: `m*q_st + h*2048 + lane*32` (`q_st = heads*512*4 = 131,072`, M≤4096), `list_off = m*n_cmp*4` (≤8,386,560), `m*64*4`, `m*oq_st`/`m*os_st` (≤134 MB / 4.2 MB), `static_cast<uint32_t>(id)*288` via `load_cmp8` (id ≤ 1,048,575 → **301,989,600**), `span_off = tile*span*4` | `uint32_t` MUBUF byte offsets into `Buf` (`0x7fffffff` descriptor, `raw_buffer_load_*` 32-bit offset) | max **536,870,880 B** (q) / **301,989,600 B** (cmp) | 32-bit offset 2^31 (SRD size 2 GiB), wrap at 2^32 would need id 14,918,929 / M chunk ~4× larger | safe at 1M (4.0× / 7.1× headroom to the 2 GiB MUBUF descriptor ceiling); `id` is trusted from the sorted selection list (no explicit `id < n_max` check in this kernel, same as pre-existing baseline) |
| `vj_ds41_tail_fused.hip` / `vj_ds41_kv_comp_fused.hip` (opt-in tail fuse path, not in default raw plan): `size_t(t)*idx_dim`, `size_t(r)*dim`, host-patched row pointers `base + uint64_t(pos/ratio)*stride`; score/select loops `t < a.n` with `n ≤ 1,048,576`; `float(pos)*tab` | `size_t`/`uint64_t`/`uint32_t` | ≤ 536,870,400 pointer bytes; n ≤ 1,048,576; hist ≤ n | 2^64/2^32 | safe |

**Checklist of the specific cases in the task:** `unsigned(idx)*a.cmp_stride` = max `301,989,600 < 2^32` (and after
our cut fix the short kernel only runs with idx ≤ 511); `ikey` `1,048,575×512 = 536,870,400 < 2^32`; no `pos*stride`
in bytes is evaluated as signed `int32_t` anywhere (host kind-3 patches are `uint64_t`; kernels use `uint32_t` byte
offsets only inside ≤ 537 MB MUBUF ranges or `size_t` pointers); all `sel`/indices are `int32_t` with values
≤ 1,048,575 < 2^31. **No int32/uint32 overflow at 128K–1M found in the audited files.**

---

## 3. YaRN RoPE Scaling & CSA2 Handoffs

### 3.1 Parameters match `$MNT/e/models-test/deepseek-v4.1-flash-1214/config.json`

| Config key (text_config) | Value | Code mapping |
|---|---|---|
| `rope_theta` (sliding, ratio 0) | `10000` | `ds41::ds41_sliding_rope(64)`: base 10000, `original_seq_len = 0` (no YaRN) |
| `compress_rope_theta` | `160000` | `ds41::ds41_compressed_rope(64)`: base 160000 |
| `rope_scaling.rope_type` | `yarn` | YaRN ramp in `ds41::inv_freq()` (`core/vj_rope_complex_yarn.hpp`) |
| `factor` | `16` | `p.factor = 16.0f` |
| `beta_fast` / `beta_slow` | `32` / `1` | `p.beta_fast = 32`, `p.beta_slow = 1` |
| `original_max_position_embeddings` | `65536` | `p.original_seq_len = 65536` |
| `max_position_embeddings` | `1048576` | engine `--ctx 1048576`, no lower clamp in DS41 lowering |
| `sliding_window` | `128` | window ring `128 × 528 B` |
| `compress_ratios` | 0,0 / 2×18 / 1×20 / 0,0,0 | layers 0–1 ratio 0; 2–19 ratio 2; 20–39 ratio 1; 40–42 MTP ratio 0 |
| `kv_source_layer_ids` / `index_source_layer_ids` | `[2,8,14,20]` / `[2,8,14,20,24,28,32,36]` | `base_src = last_le(...)` per layer |
| `candidate_source_layer_id`, `candidate_topk_blocks`, `candidate_block_size` | `20`, `2048`, `8` | layers ≥20 build at 20, use mask at 21–39 |
| `index_n_heads`, `index_head_dim`, `index_topk` | `32`, `128`, `512` | `sel` = top-min(512, n) ascending, `-1` padded |

`csa_rope_table` uploads `ds41::inv_freq()` as **32 fp32 = 128 B** per class (sliding / compressed), two buffers
total = 256 B. No `[max_pos][dim]` cos/sin table exists, so there is **no 1M table truncation or precision loss from
table indexing**; the kernel computes `sincosf(float(pos) * inv_freq[pair])` with `pos` a `uint32_t`.

YaRN formula check (`core/vj_rope_complex_yarn.hpp`, dim=64, base=160000, orig=65536, factor=16, βf=32, βs=1):
- `corrected_dim(rot) = dim * ln(orig / (rot*2π)) / (2 * ln(base))` → `cd(32) = 15.4533`, `cd(1) = 24.7084`;
  `low = floor(cd(32)) = 15`, `high = ceil(cd(1)) = 25`. Matches DeepSeek V3/V4 `precompute_freqs_cis` / HF
  `DeepseekV3YarnRotaryEmbedding` exact formula.
- `ramp_i = clamp((i - 15) / (25 - 15), 0, 1)`, `smooth_i = 1 - ramp_i`,
  `freq_i = base^(-2i/dim) / factor * (1 - smooth_i) + base^(-2i/dim) * smooth_i`, in float32 same operation order
  as torch. Example: `freq[0]=1.0` (ramp 0), `freq[10]=0.0236435` (unchanged, ramp 0), `freq[31]=5.68053e-7`
  (fully interpolated; base value 9.08885e-6 / 16). Min/max inv_freq = `5.68e-7 .. 1.0`.
- Angle at `pos = 1,048,575`: `float(pos)` is exact (`< 2^24` integer range); `angle = float(pos) * inv_freq ≤
  1,048,575 rad`. The fp32 product rounding is identical to the reference `torch.outer(arange(max_pos), freqs)`
  (int64 positions promote to fp32 before the multiply); checkpoint positional encoding is defined by that fp32
  table, so matching it is the required "zero context rot" behaviour. No integer position wraparound exists in the
  frequency multiply (it is float).
- The code-path `a.pos > 512` / `kCsaFastSinglePosCut = 513` guards are **not** part of YaRN; they only bound
  the short-context `sol_csa`/`csa_fast` kernels (see §0 item 2 and the cut fix). At 1M the baseline
  `vj_ds41_csa_attn` has no position cap and handles `pos` up to `context_capacity - 1 = 1,048,575`.

### 3.2 CSA2 / compressed-index handoffs up to 524,288 (ratio 2) and 1,048,576 (ratio 1) rows

- Source/consumer pairing is exact: layers 2–7 read `kv_src=2`, `sel_src=2`; 8–13 → 8; 14–19 → 14; **20–39 read
  `kv_src=20` (ratio 1) with `sel_src` = 20, 24, 28, 32, 36** (each index source builds its selection and later
  layers reuse it). `ratio_of(kv_src) == L.ratio` is enforced by lowering (`csa_ok`), so `src_ratio` is 2 for
  layers 2–19 and 1 for layers 20–39 (0 for window-only layers 0–1).
- `csa_attn` computes `cmp_visible = (pos + 1) / pad` (`pad = ratio` from `in.ratio = ratio ? src_ratio : 0`):
  at `pos = 1,048,575` → **1,048,576** (ratio 1) / **524,288** (ratio 2), `uint32_t` safe.
  `cmp_n = min(n_sel=512, cmp_visible)` so the selection always carries 512 ascending int32 row ids < cmp_visible.
- Top-512 selection over up to 524,288 / 1,048,576 rows (`vj_ds41_raw_idx_score_select` and baseline
  `idx_select_fast`): 4-pass 8-bit radix threshold scan, hist counts and totals ≤ 1,048,576 (`uint32` safe);
  `list_cnt` capped at 512 when writing `sel`; `sel` padded `-1`; ascending order preserved via stable
  tie-break (`tie_seen + before < rem`, 64-bit ballot masks). Candidate mask (two-level selection for layers
  ≥ 20): `nb = ceil(n/8)` up to 131,072 blocks, `kb = min(topk_blocks=2048, nb)`; layer 20 (`flags=1`) builds
  mask, layers 21–39 (`flags=2`) read it; last block pinned `+inf` key `0xff800000`; all counts ≤ 131,072.
- Block/top-512 handoff at `n = 1,048,576` is exact: `score[]` holds exactly `n_max` floats (4,194,304 B, shared
  scratch sized `max over src_ratio` = 4 MiB), `cand_mask` is exactly `1,048,576` bytes (rounded 256 B), `sel` is
  512 i32 (2 KiB). No off-by-one write at `pos = ctx − 1`: `n = (pos+1)/ratio == n_max = ceil(ctx/ratio)` exactly for
  both ratios at ctx = 1,048,576.

---

## 4. `ctx_1m_fixes.patch` Summary (applies cleanly to repo snapshot)

Base: `/srv/dev-bulk/vj-ds41-swarm/repo` working tree snapshot at 2026-12-18 ~17:52 (HEAD `df41fc7` plus
concurrent W71 working-tree edits already present at that time; no other files touched). `git apply --check` passes.
Both modified TUs compiled cleanly with the repo's ninja flags/includes.

| File / hunk | Change | Gating / regression impact |
|---|---|---|
| `core/vm_engine.cpp` E1–E3 | Plan-derived `vm_mixer_state[layer]`; skip universal-VM `k_cache/v_cache/latent_cache/rot_key_cache` for layers with no VM mixer op or Ling straight-MLA kernel; keep allocation when DFly2 (`dfly2::env_dir()`) is active. | Only allocations; no kernel/dispatch change. Raw `--ctx 512` plan still uses same 28.007 GiB / 2552.8 MiB free. Enables 1M (`no room for state of layer 2` fixed; 45 GiB removed). Ling hybrid/VM layers and DFly2 unchanged. |
| `core/vm_engine.cpp` E4–E5 | Sizing-only (`!opt_.upload_weights`) fixes: allow exact two-plane dense weight inference without the verify-row gate; allow padded FP32 router bias bytes and BF16 router images during sizing. | Runtime (`upload_weights=true`) behaviour is bit-identical. Lets the offline `test_ds41_40l_vram_fit`/`vram_audit` harness bind the promoted raw plan and prove the 1M budget offline. |
| `core/vm_engine.cpp` E6 | Shared rank-local `csa_score_va` sized for the widest `kTagCsaScoreSelect` consumer (`max src_ratio`), replacing 8 per-layer scratch allocations. | Saves 22 MiB/rank at 1M (26 → 4 MiB); score is written+consumed within one dispatch. No perf regression; measured free 526.8 → 548.8 MiB. |
| `core/vm_engine.cpp` E7 + `core/vm_ds41_dispatch.hpp` H1 + `core/vm_ds41_dispatch.cpp` D1 | Add `vmds41::csa_fast_single_pos_cut(ratio)` (`ratio 0 → 513`, `ratio 1 → 512`, `ratio ≥ 2 → 513`); use it in `pack_csa_attn`'s `fast` test and in setup's `last_grid.cut`. When SOL rewrites `csa_fast`, set the cut to the SOL capability cut and recompute `grid_hi = csa_attn_grid_x(wph, cut, lheads)` (independent of split-KV grid shrink). | Fixes pos=512 ratio-1 failure (cv=513 > 512) and makes SOL span 0..511 (ratio 1) / 0..512 (ratio 0,2) explicitly with the same kernels/grids the raw spine was already executing at short pos. Verified cuts: 512 × 20 layers + 513 × 20 layers for split-KV on and off. No change at pos < 128. |
| `core/vm_engine.cpp` E8 | Raw replay `slice.context` adds high-bit bands for `pos >= 128`, `>= 512`, `>= 513` while preserving low-3-bit fuse semantics and bit-8 skip-idx; gate `skip_short_idx` on `ds41_verify_rows(plan_) == 0` (raw SOL plans). | Eliminates stale prebuilt-spec kernel/grid reuse across grid cuts; verify plans no longer skip `raw_idx_score_select` while `csa_fast` (which reads `sel`) is active. Raw spine verify=0 path unchanged at pos<512; two extra spec rebuilds per sequence at pos 128/512/513 (negligible). |

Not changed (audited safe at 1M; documented in §2): all kernel address arithmetic in
`vj_ds41_sol_csa.hip`, `vj_ds41_csa.hip`, `vj_ds41_csa_attn_ultra.hiph` (`vj_ds41_csa_fast.hsaco`),
`vj_ds41_raw_idx_score_select.hip`, `vj_ds41_rope_ring_device.hpp`, `vj_ds41_sol_chain.hip`,
`vj_mla_flash_prefill.hip`, `vj_ds41_tail_fused.hip`, `vj_ds41_kv_comp_fused.hip`, and the host 64-bit
kind-3 row-pointer patches.

---

## 5. `niah_eval.py` — Live 32K / 128K / 512K / 1M NIAH Harness

**Self-test (verified offline in this audit):**
```
python3 niah_eval.py --dry-run --ctxs 32K,128K,512K,1M --depths 0.5 --max-tokens 16
[niah] tokenizer: tokenizer.json byte-BPE ($MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d/tokenizer.json)
[dry-run] ctx=  32768 ... est_prompt_tokens=  32333 reps=124  body=0.07MiB key=375079
[dry-run] ctx= 131072 ... est_prompt_tokens= 130355 reps=501  body=0.29MiB key=347645
[dry-run] ctx= 524288 ... est_prompt_tokens= 521395 reps=2005 body=1.15MiB key=850687
[dry-run] ctx=1048576 ... est_prompt_tokens=1043215 reps=4012 body=2.30MiB key=143600
```
The script loads `tokenizer.json` (byte-level BPE) when present, sizes the haystack in tokens (1 BOS included) to
`target_frac * (ctx - max_tokens - 16)` (default `0.995`), places a unique 6-digit "special magic number" needle at
each requested depth fraction, and asks the question at the end. It keeps the JSON request body under
`--max-body-mib 7.5` (server default limit is 8 MiB; a 1M-token prompt is ~2.3 MiB here) and, if the server returns
HTTP 400 `context`, shrinks the haystack 1% and retries (a 400 is rejected before prefill, so retry is free).

**Live run (all four sizes through one `--ctx 1048576` server):**
```
python3 niah_eval.py --ctxs 32768,131072,524288,1048576 --depths 0.1,0.5,0.9 \
    --out-dir /srv/dev-bulk/vj-ds41-swarm/w73_pi_1m_context_audit/niah_results
```
- Launches `gpuq run --cards 0,1,2 --max-sec ... -- vegajet serve <pack> --tp 3 --ctx 1048576 --hsaco-dir ...`
  with `HOME=$HOME`, `VJ_ALLOW_GPU=1`, `VEGAJET_VRAM_ARENA_GIB=30.5`, and defaults
  `VEGAJET_DS41_VERIFY=0`, `VEGAJET_SPEC_CASCADE=0` (override with `--env KEY=VALUE`).
- Waits for `/health` (default 900 s), uses a 4 s cooldown between requests (card-48 `VrMem1` policy), has no
  request timeout by default (`--request-timeout 0`) because a 1M serial prefill is long, and writes
  `results.json` after every trial.
- Attach to an already-running server with `--base-url http://127.0.0.1:18080`; skip `gpuq` with `--no-gpuq`.
- **Expected timing caveat:** the promoted lossless Raw M=1 spine has `VJ_DS41_FAST_PREFILL=0` (quarantined in
  `BEST_DS41_ENV.sh`), so prompt tokens are processed by the serial M=1 step at ~9.5–10 ms/token on this rig:
  ~5.5 min for 32K, ~22 min for 128K, ~90 min for 512K, ~3 h for 1M **per prompt**. Use `--depths`/`--trials`
  accordingly, or opt into `--env VJ_DS41_FAST_PREFILL=1` once the W71 prefill parity work is promoted (the script
  passes env through unchanged). Long-context decode also pays an O(ctx) index score scan per index layer
  (`raw_idx_score_select` single WG: layer 20 scans 512 MiB `ikey` + layers 2/8/14 128 MiB each per token), so
  decode tok/s at 1M is not the 104.99 short-context figure — that metric is certified at short context and unchanged.
- Recall criterion: exact 6-digit key present in `choices[0].text` (also reports `first_number_match`); exit code
  0 iff all trials pass. On a miss the script prints the raw reply prefix, city, depth, trial and actual
  `prompt_tokens`, and continues.

---

## 6. Verification Evidence & Residual Notes

- **Arena proof (patched library, real pack metadata, host MockBackend):**
  - ctx=512 raw: CREATED, rank0 used 28.0070/30.5 GiB (free 2552.8 MiB), cuts 512×20 + 513×20.
  - ctx=1,048,576 raw: CREATED, rank0/2 used 29.9641/29.9640 GiB (free **548.8/548.9 MiB**), rank1 free 864.1 MiB.
  - ctx=1,048,576 verify=6+cascade: CREATED, used 30.2296 GiB, free 276.9 MiB (r0).
  - ctx=1,048,576 unpatched: FAILED with `replica 0: rank 0: no room for the state of layer 2`.
  - The 1M allocation was checked in a 30.5 GiB arena (the production `VEGAJET_VRAM_ARENA_GIB`), not just a roomy arena.
- **Patch/build verification:** patch generated against the current repo snapshot; `git apply --check` PASS; both
  modified TUs compiled with the repo's current headers/flags (`-O3 -DNDEBUG -std=c++17`). The measurement harness was
  linked against a private archive replacing only those two object files; the repo tree was never modified.
- **Residual risks / follow-ups (not blocking 1M raw recall):**
  1. Default `serve` (`VEGAJET_DS41_VERIFY=6` + cascade) fits at 1M with only **277 MiB** free; verify M>1 kernels
     at `pos > 512` were not in this audit's kernel list. Use `VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0` for 1M
     NIAH certification, and run a separate live verify-at-1M parity pass before promoting 1M defaults.
  2. Long-context raw decode is O(ctx) per index layer in the fused single-WG score kernel (and baseline wph=4
     `csa_attn` at 640 active rows); context-independent 104.99 tok/s is preserved, but 1M decode throughput and
     ~3 h serial 1M prefill are performance items for a future wave (multi-WG index scoring / fast-prefill promotion).
  3. `VJ_DS41_RAW_CSA_WOA_FUSE=1` (non-default) with the ratio-aware cut: context low bits still express fuse-only
     bands (1/2/3), and the high cut bits now force a spec rebuild at 512 so ratio-1 layers fall back to baseline
     while ratio-2 layers fuse; this path was static-audited, not live-tested in this offline audit.
  4. `MUBUF 2 GiB` descriptor/offset ceiling (`Buf`, `tb_make_srd`, `0x7fffffff` size field) is the next hard wall
     above ~4M context for flash-prefill M chunks / ~7.4M compressed rows; ctx = 1,048,576 has 4–7× headroom.
  5. Kernel `vj_ds41_sol_csa.hip` uses a `uint32_t` `idx * cmp_stride` product (safe at 1M, 7% of 2^32, and with
     the ratio-1 cut it only runs at idx ≤ 511). No widening was applied to avoid touching the gfx906 code object
     for no runtime gain; any future ctx > ~14.9M extension must widen that product to `size_t`.
  6. Repo concurrency: `core/vm_engine.cpp` was being edited by another worker during this audit (latest base
     snapshot used at ~17:52). The patch is context-based and `git apply --check` passed on that snapshot; if later
     commits touch the same regions, re-run `work/apply_patch.py <repo> <out>` and regenerate, or `git apply --3way`.
