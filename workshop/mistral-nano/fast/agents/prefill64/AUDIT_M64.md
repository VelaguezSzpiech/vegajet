# Static Safety Audit: `nano-fast` Physical 64-Row Prefill (`M=64`) vs Default 32 (`M=32`)

- **Scope & constraints**: Strictly offline static audit (`VJ_ALLOW_GPU=0`, no compiles, no GPU/gpuq, no source edits). Source tree `P=/srv/dev/projects/m5n-fast`, evidence build `B=/srv/dev-bulk/builds/m5n/fast`, release `R=/srv/dev-bulk/builds/m5n/release`.
- **Target build configuration** (`B/build` and `B/bench-j2.sources`):
  `JOBS=2 M5N_PACKED=1 M5N_FUSED_ROWS=1 M5N_MATCH_N32BANK=1 M5N_STACKED_SELECT=1 M5N_PACKED_SCORE=1 M5N_FULL_CHUNK=1 M5N_INT8_ROWS=0`, built via `P/tools/m5n/build_engine.sh` with `-DM5N_LONG_SWARM -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_FAST_ARENA -DM5N_WAVE_SPLIT -DM5N_FUSED_ROWS -DM5N_STACKED_SELECT -DM5N_PACKED_SCORE -DM5N_SCORE_COARSE=2 -DM5N_SCORE_FINE=1 -DM5N_FULL_CHUNK`.
- **Overall Verdict**: **UNSUPPORTED AND UNSAFE** on current `nano-fast` host code, kernel ABIs/HIP sources, and `.co` objects. Raising chunk/prefill to physical `M=64` hits **7 actual hard blockers** (memory corruption/OOB, hard `die()`, compile `static_assert`, VRAM/ABI saturation) plus **14 prefill/shared kernels (and 5 related `.co` kernels) violating the `<= 40` VGPR gate** (`41..48` VGPRs) alongside a `vj_strict_gate.py` build-loop gap.

---

## 1. Blocker Triage: Actual Hard Blockers vs Gate / Policy / Occupancy Limits

### A. Actual Hard Blockers (Unsafe / OOB / Crash / Compile Break)

1. **[HARD BLOCKER / P0 Peer BAR0 OOB & Cross-Bank Flag Aliasing] `vj_m5n_ar_rsag_writemix_q8` indexes `ar_flags` (`kPArMaxTiles = 32`) by token `t = 0..63`**
   - **Evidence**:
     - `P/ops/kernels/m5n/vj_m5n_ar_prefill_abi.hpp:13-17`: `kPArRanks = 3u, kPArBanks = 4u, kPArMaxTiles = 32u`.
     - `P/tools/m5n/vj_m5n_engine.cpp:934`: `s.ar_flags` allocated for `kPArBanks * kPArRanks * kPArMaxTiles * 64u = 4 * 3 * 32 * 64 = 24,576 B` (384 tile slots of 64 B / 16 u32 each).
     - `P/ops/kernels/m5n/vj_m5n_ar_prefill.hip:53-55`: `flag_ptr(base, bank, sender, tile)` computes `base + ((size_t(bank) * kPArRanks + sender) * kPArMaxTiles + tile) * 16u`.
     - `P/ops/kernels/m5n/vj_m5n_ar_prefill.hip:482`: comment assumes `Per-token flag slot t (< 32 <= kPArMaxTiles)`.
     - `P/ops/kernels/m5n/vj_m5n_ar_prefill.hip:506, 515, 526, 527, 554, 555`: kernel passes token index `t` (`0..ka.M-1`) directly as `tile` to `flag_ptr(...)`.
   - **Failure at `M=64`**:
     - For `t >= 32`, `flag_ptr(base, bank, sender, t)` steps into subsequent `(bank, sender)` flag rows (corrupting synchronization flags for other banks/senders) and for `bank == 3, sender/owner == 2` overflows past the end of peer `s.ar_flags` (`24,576 B`) in uncached peer BAR0/VRAM!
   - **Contrast (`vj_m5n_moe_prefill.hip`)**:
     - `ar_push_tile_256` (`P/ops/kernels/m5n/vj_m5n_moe_prefill.hip:415`) loops `for (uint32_t t = c; t < M && t < kPArMaxTiles; t += npush)` and `t` stays `< 32` (wait: for `M > 32`, `npush = min(M, 8) = 8`, `vj_m5n_engine.cpp:2952`: `mix_push_tiles = std::min<uint32_t>(M, 8u)`, `lat_push_tiles = std::min<uint32_t>(M, vm::kPArMaxTiles)` at `vj_m5n_engine.cpp:2953`).
     - `vj_m5n_moe_reduce_push_f16` (`P/ops/kernels/m5n/vj_m5n_moe_prefill.hip:641-648`) strides `t = c; t < ka.M; t += 32`, fences, and publishes flag slot `c < 32`. Both MoE push kernels bound flags to `< 32`; **only `vj_m5n_ar_rsag_writemix_q8` overflows**.

2. **[HARD BLOCKER / P0 Host Stack & Kernarg OOB] `EmbedBatchKA::toks[kMaxPrefillChunk]` is sized for `60`, not `64`**
   - **Evidence**:
     - `P/ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp:51-58`: `inline constexpr uint32_t kMaxPrefillChunk = 60;` and `uint32_t toks[kMaxPrefillChunk];`.
     - `P/tools/m5n/vj_m5n_engine.cpp:3309-3315` (plus line 2515-2523 in `forward`): writes `eb.toks[t] = uint32_t(toks[t])` for `t = 0..M-1`.
     - `P/ops/kernels/m5n/vj_m5n_prefill_glue.hip:15`: reads `const uint32_t tok = a.toks[t];` for `t = blockIdx.y` (`0..M-1`).
   - **Failure at `M=64`**:
     - Host `eb.toks[60..63]` writes 16 bytes out-of-bounds past `eb.toks` onto the stack/following struct fields (`s`, `M`, `dim`), and on device `a.toks[60..63]` reads 16 bytes beyond the `EmbedBatchKA` kernarg segment (`ka = 272 B` in `co_metadata_m64.log`) into implicit kernarg/unmapped memory.

3. **[HARD BLOCKER / Runtime `die()` + Matched Build Split] `gemm_q8` aborts on `w.packed && mt > 1`, and `M5N_MATCH_N32BANK=1` drops `_l2` / `n32` parity**
   - **Evidence**:
     - `P/tools/m5n/vj_m5n_engine.cpp:1469-1472`: `mt = (M + 31u) / 32u; l2w = mt > 1u; if (w.packed && mt > 1) die("strip GEMM requires at most 32 rows");`.
     - At `M = 33..64`, `mt = 2`, so **every** trunk projection in a `M5N_PACKED=1` build (`B/build`) immediately hits `die("strip GEMM requires at most 32 rows")`.
     - Even for unpacked weights (`w.packed == false`), `P/tools/m5n/build_engine.sh:34-44` with `M5N_PACKED=1 M5N_MATCH_N32BANK=1` builds `vj_m5n_gemm_q8.co` from historical commit `f2bb092f0e195276e95dd8d73ca9286b3e029054` (which compiles `_l2` kernels without the `n32` `0x80000000u` layout handling in `vj_m5n_gemm_q8.hip`), while `long20_pr32.co` and `long20_prwide.co` are built with `-DM5N_N32_ONLY` and **omit `_l2` variants** (`co_metadata_m64.log:4-11`: `pr32` only exports the 4 base `32x32` kernels, `prwide` only exports `wide`/`wide_sk`).

4. **[HARD BLOCKER / Compile `static_assert` + Hard CLI Gates] `kMaxChunk = 32` is enforced across engine, prompt cache, and benchmarks**
   - **Compile break if only `kMaxChunk` is raised**:
     - `P/tools/m5n/m5n_prompt_cache.hpp:18`: `inline constexpr uint32_t kCacheChunk = 32;`
     - `P/tools/m5n/m5n_cache_engine.inc:5`: `static_assert(vm::kCacheChunk == kMaxChunk && vm::kCacheChunk % 8 == 0);`
   - **Runtime `die()` gates**:
     - `P/tools/m5n/vj_m5n_engine.cpp:410`: `constexpr uint32_t kMaxChunk = 32;  // hard limit: a 64-row test preceded memory errors on a card (owner has not cleared more)`
     - `P/tools/m5n/vj_m5n_engine.cpp:4324`: `if (c < 1 || c > int(kMaxChunk)) die("[quote removed]");`
     - `P/tools/m5n/vj_m5n_engine.cpp:4332`: `--serve` dies if `chunk != int(kMaxChunk)`.
     - `P/tools/m5n/vj_m5n_engine.cpp:4377`: `#ifdef M5N_FAST_ARENA` dies unless `lanes == 4 && serve && spec == "mtp" && chunk == 32 && cache_mb && !M5N_PRIVATE`.
     - `P/tools/m5n/vj_m5n_engine.cpp:4381`: non-`M5N_FAST_ARENA` `kResident` dies unless `chunk == 32`.
     - Hardcoded `32` chunk arguments bypassing CLI `--chunk`: `P/tools/m5n/vj_m5n_engine.cpp:4627, 4724, 4772, 4883, 4984`, `P/tools/m5n/m5n_fast_checkpoint.inc:78`, `P/tools/m5n/m5n_fast_bench.inc:166`, `P/tools/m5n/m5n_fast_offline.inc:24, 90`.
   - **Silent cache bypass**:
     - `P/tools/m5n/vj_m5n_engine.cpp:3651-3652`: `keep = ... && chunk == vm::kCacheChunk && ...` and `local = ... && chunk == vm::kCacheChunk` silently disable prompt cache saving & resident prefix restore whenever `chunk != 32` while `kCacheChunk == 32`.

5. **[HARD BLOCKER / `die()` on multi-row logits] `record_argmax` and decode/fast buffers cap rows at `30`**
   - **Evidence**:
     - `P/ops/kernels/m5n/vj_m5n_lanes_abi.hpp:18`: `kLaneMaxRows = 30`.
     - `P/tools/m5n/vj_m5n_engine.cpp:1237`: `fast_rows() = lanes > 1 ? vm::kLaneMaxRows : vm::kFastMaxM` (`30` when `lanes > 1`).
     - `P/tools/m5n/vj_m5n_engine.cpp:2409`: `if (rows > vm::kLaneMaxRows) die("argmax: too many rows");`
     - `P/tools/m5n/vj_m5n_engine.cpp:946-948, 958, 995, 1001`: `hq/h2q/scq/headq`, `fxq`, `fxd`, `logits`, `top`, `result` are all sized by `fast_rows()` / `vm::kLaneMaxRows` (`30`).
   - **Effect**: Standard `prefill()` passes `logits_from = rows - 1` (`1` row) so it does not trigger `rows > 30`, **unless** a caller requests multi-row logits across a 64-row forward (`rows - logits_from > 30`), which triggers `die("argmax: too many rows")`. Also under `#ifdef M5N_TAGS` (`abl == 11`), `vj_m5n_engine.cpp:1683-1689` allocates `saved` at fixed `131,072 B`, whereas `64` rows need `64 * 3072 * 9 / 8 = 221,184 B` (an OOB copy in debug tag mode if run at 64 rows).

6. **[HARD BLOCKER / AR Capacity Envelope] `kPArCapElems = 230,400` (`60 * 3840`) gives zero headroom for combined `64 * 3840`**
   - **Evidence**:
     - `P/ops/kernels/m5n/vj_m5n_ar_prefill_abi.hpp:13-17`: `kPArCapElems = 230400u; /* 60 * 3840 */`, `kPArCapU4 = 28800u` (`230,400 / 8`), giving `4 * 3 * 28,800 * 16 = 5,529,600 B` per rank (`vj_m5n_engine.cpp:933`).
   - **Effect at `M=64`**:
     - `u_mix`: `64 * 3072 = 196,608` FP16 elements <= `230,400` (fits).
     - `u_lat`: `64 * 768 = 49,152` FP16 elements <= `230,400` (fits).
     - Combined `[3072 + 768]` in a single phase: `64 * 3840 = 245,760` > `230,400` (overflows by `15,360` elements = `30,720 B` per sender!). Today prefill splits `u_mix` and `u_lat` into separate banks/sequences, so split-phase stays inside `kPArCapElems`, whereas a combined exchange would overflow.

7. **[VRAM / Allocation Budget Delta] `+173.789 MiB` per rank (`173.791 MiB -> 347.579 MiB`)**
   - **Evidence**: Raising `cap = 32 -> 64` doubles nearly all `C`-scaled scratch (dominated by `s.score` at `ctx_rows = 1,048,576` + `16,896` under `M5N_RADIX`: `130.062 MiB -> 260.125 MiB` per rank), reducing `30.2 GiB` MI50 headroom (especially `--prompt-cache` budget in `m5n_cache_engine.inc:26-41`, which caps pages/slots using `avail - 1 GiB`).

### B. Gate / Policy / Occupancy Blockers (`<= 40` VGPR & Zero Spills Verification)

- **Zero spills**: Across all 21 audited prefill/shared `.co` modules in `B/bench-j2` and 19 present in `B/arena-q8` (`co_metadata_m64.log`), **every kernel** has `priv=0 vspill=0 sspill=0 wf=64` (and `m5n_hsa.hpp:352` rejects `k.priv != 0` at load).
- **`<= 40` VGPR gate failures**: Running `vj_strict_gate.py --max-vgpr 40 --skip-manifest` (`strict_gate_m64_audit.log:411-691`) shows:
  - **14 prefill-path kernels fail `<= 40` VGPR (`44..48` VGPRs)**:
    - `long20_pr32.co`: `vj_m5n_gemm_q8_32x32`, `_crelu2_q8`, `_splitq8`, `_sk` = **48 VGPR** (`sgpr=50..55`, `lds=5120`)
    - `long20_prwide.co`: `vj_m5n_gemm_q8_wide`, `_sk` = **48 VGPR** (`sgpr=58..64`, `lds=5632`)
    - `long20_vj_m5n_gemm_q8_wide.co`: `vj_m5n_router_gemm_wide` = **45 VGPR** (`sgpr=28`, `lds=6912`)
    - `long20_vj_m5n_ar_prefill.co`: `vj_m5n_ar_recv_writemix_q8` = **45 VGPR** (`sgpr=36`, `lds=132`), `vj_m5n_ar_rsag_writemix_q8` = **47 VGPR** (`sgpr=100`, `lds=30772`)
    - `long20_vj_m5n_xpup.co`: `vj_m5n_moe_up_p01_push` = **47 VGPR** (`sgpr=75`, `lds=5440`), `vj_m5n_moe_up_b2` = **47 VGPR** (`sgpr=66`, `lds=8176`)
    - `long20_vj_m5n_xpdn.co`: `vj_m5n_moe_down_p01` = **47 VGPR** (`sgpr=75`, `lds=8624`), `vj_m5n_moe_down_b2` = **44 VGPR** (`sgpr=51`, `lds=13024`)
    - (Fallback/non-xpup/non-pr32 equivalents also fail: `long20_vj_m5n_gemm_q8.co` 8 kernels = **47 VGPR**; `long20_vj_m5n_moe_prefill.co` `up_{p01_push,b2,b0,b1}` & `down_{p01,b2,b1}` = **46..47 VGPR**.)
  - **Shared / selector kernels >40 VGPR**: `vj_m5n_stacked_select` (**42**), `vj_m5n_packed_score` fine (**48**), `vj_m5n_full_chunk` (**41**), `vj_m5n_ar_mix` (**48**), `vj_m5n_write_mix` (**47**).
- **Build-script gate gap**: `P/tools/m5n/build_engine.sh:42-61` does not run `vj_strict_gate.py` on its first module loop and passes `--max-vgpr 48` on loops 2 and 3.
- **ISA audit (`vj_strict_gate.py --audit`) & poll check**:
  - `poll_check.py` on `B/bench-j2/long20_*.co` passed (`19 polls, 0 bad`, `poll_check_m64.log`).
  - `vj_strict_gate.py --audit` reports `TERMINAL_DRAIN` and/or `low_x4_per_wait` flags on most prefill kernels (even `M=32` baseline, `strict_gate_m64_audit.log:1-409`), with `HAZ = 0` across all audited `.co` files.

---

## 2. Complete Scratch Allocation & Indexing Stride Table (`C=32` vs `C=64`)

All allocations in `P/tools/m5n/vj_m5n_engine.cpp:912-1003` and `P/tools/m5n/m5n_spec_engine.inc:11-17` with `D=3072`, `kDenseHidden=12288`, `kLatentDim=768`, `kMaxHs=1408`, `kExpertCount=512`, `kTopK=10`, `kMaxAttnHeads=6`, `kAttnMaxChunk=16`, `kHeadDim=256`, `kIdxDim=128`, `kIdxHeads=4`, `kAttnTopk=2048`, `kGdpRecElems=720`, `kXSlots=16`, `kPItemTok=8`, `kItemTok=4`, `kChunk=4`, `--fast` `ctx_rows = vm::arena::limit = 1,048,576` (`M5N_FAST_ARENA`), `M5N_RADIX` pad `16,896`:

| Buffer(s) | Source `file:line` | Formula (bytes / rank) | `C=32` (B) | `C=64` (B) | Delta (B) | Indexing stride / cap |
|---|---|---|---|---|---|---|
| `S` | `vj_m5n_engine.cpp:913` | `C * 3 * D * 4` | 1,179,648 | 2,359,296 | +1,179,648 | row stride `3*D` (`9216` f32) |
| `xq` | `vj_m5n_engine.cpp:915` | `16 * C * 12288` | 6,291,456 | 12,582,912 | +6,291,456 | slot stride `C*12288` |
| `xs` | `vj_m5n_engine.cpp:916` | `16 * C * 384 * 4` | 786,432 | 1,572,864 | +786,432 | slot stride `C*384` |
| `phq,pscq,ph2q,xnq` (x4) | `vj_m5n_engine.cpp:917,919,921,927` | `4 * C * D` | 393,216 | 786,432 | +393,216 | `D` (`3072` B/row) |
| `phs,pscs,ph2s,xns` (x4) | `vj_m5n_engine.cpp:918,920,922,928` | `4 * C * (D/32) * 4` | 49,152 | 98,304 | +49,152 | `96` f32/row |
| `hidq` | `vj_m5n_engine.cpp:923` | `C * 12288` | 393,216 | 786,432 | +393,216 | `x_ld`/`y_ld` (`<=4352` MoE, `12288` dense) |
| `hids` | `vj_m5n_engine.cpp:924` | `C * 384 * 4` | 49,152 | 98,304 | +49,152 | `y_ld/32` |
| `mixq` | `vj_m5n_engine.cpp:925` | `C * 4096` | 131,072 | 262,144 | +131,072 | `nh*64` GDP / `nh*256` attn |
| `mixs` | `vj_m5n_engine.cpp:926` | `C * 128 * 4` | 16,384 | 32,768 | +16,384 | `(nh*64)/32` / `(nh*256)/32` |
| `qkvik_out` | `vj_m5n_engine.cpp:929` | `C * (6*256 + 640) * 4` | 278,528 | 557,056 | +278,528 | `nh*256 + 640` (`<=2176`) f32 |
| `gdp_ab` | `vj_m5n_engine.cpp:930` | `C * 8 * 4 * 4` | 4,096 | 8,192 | +4,096 | `nh*4` |
| `lg_part` | `vj_m5n_engine.cpp:931` | `4 * C * 512 * 4` | 262,144 | 524,288 | +262,144 | split-K=4 partial |
| `sk_part` | `vj_m5n_engine.cpp:932` | `C * 12288 * 4` | 1,572,864 | 3,145,728 | +1,572,864 | `sk * N <= 12288` (`choose_sk`) |
| `pitems` | `vj_m5n_engine.cpp:937` | `pitem_cap(C) * 48` | 15,360 (`320`) | 28,416 (`592`) | +13,056 | `prefill_item_capacity(C)` |
| `pmh` | `vj_m5n_engine.cpp:939` | `10 * C * 1408` | 450,560 | 901,120 | +450,560 | `slot_base * hs` |
| `phsc` | `vj_m5n_engine.cpp:940` | `10 * C * 44 * 4` | 56,320 | 112,640 | +56,320 | `slot_base * (hs/32)` |
| `pmpart` | `vj_m5n_engine.cpp:941` | `10 * C * 768 * 4` | 983,040 | 1,966,080 | +983,040 | `nchunk = 1`, `slot * 768` |
| `h,h2,sc,part,latup,xn` (x6) | `vj_m5n_engine.cpp:943-945,953-954,964` | `6 * C * D * 4` | 2,359,296 | 4,718,592 | +2,359,296 | `D` f32/row |
| `proj` | `vj_m5n_engine.cpp:949` | `C * 8 * 768 * 4` | 786,432 | 1,572,864 | +786,432 | `nh * 768` f32/row |
| `mixv` | `vj_m5n_engine.cpp:950` | `C * 8 * 64 * 4` | 65,536 | 131,072 | +65,536 | `nh * 64` f32/row |
| `rec` | `vj_m5n_engine.cpp:951` | `C * 8 * 720 * 4` | 737,280 | 1,474,560 | +737,280 | `((t*nh+h)*720)` |
| `u` | `vj_m5n_engine.cpp:952` | `C * (3072+768) * 4` | 491,520 | 983,040 | +491,520 | `u_mix[M*D]` then `u_lat[M*768]` |
| `latn` | `vj_m5n_engine.cpp:955` | `C * 768 * 4` | 98,304 | 196,608 | +98,304 | `768` f32/row |
| `hid,hid2` (x2) | `vj_m5n_engine.cpp:956-957` | `2 * C * 12288 * 4` | 3,145,728 | 6,291,456 | +3,145,728 | `12288` f32/row |
| `q_att,o_att` (x2) | `vj_m5n_engine.cpp:959,978` | `2 * C * 4096 * 4` | 1,048,576 | 2,097,152 | +1,048,576 | `nh * 256` f32/row |
| `kf,vf` (x2) | `vj_m5n_engine.cpp:960-961` | `2 * C * 256 * 4` | 65,536 | 131,072 | +65,536 | `256` f32/row |
| `ikf,ikn` (x2) | `vj_m5n_engine.cpp:962-963` | `2 * C * 128 * 4` | 32,768 | 65,536 | +32,768 | `128` f32/row |
| `iqf` | `vj_m5n_engine.cpp:965` | `C * 4 * 128 * 4` | 65,536 | 131,072 | +65,536 | `512` f32/row |
| `wp,iw` (x2) | `vj_m5n_engine.cpp:966-967` | `2 * C * 4 * 4` | 1,024 | 2,048 | +1,024 | `4` f32/row |
| `score` (`M5N_RADIX`) | `vj_m5n_engine.cpp:969` | `C * (1048576+16896) * 4` | 136,380,416 | 272,760,832 | +136,380,416 | `ctx_rows` (+16896 radix) |
| `sel` | `vj_m5n_engine.cpp:973` | `C * 2048 * 4` | 262,144 | 524,288 | +262,144 | `topk` (`2048`) u32/row |
| `apart` | `vj_m5n_engine.cpp:974` | `C * 16 * 6 * 256 * 4` | 3,145,728 | 6,291,456 | +3,145,728 | `nchunk * nh * 256` |
| `astat` | `vj_m5n_engine.cpp:975` | `C * 16 * 6 * 2 * 4` | 24,576 | 49,152 | +24,576 | `nchunk * nh * 2` |
| `qrow` | `vj_m5n_engine.cpp:976` | `C * 6 * 264` | 50,688 | 101,376 | +50,688 | `nh * 264` |
| `iqrow` | `vj_m5n_engine.cpp:977` | `C * 4 * 132` | 16,896 | 33,792 | +16,896 | `4 * 132` |
| `lg` | `vj_m5n_engine.cpp:979` | `C * 512 * 4` | 65,536 | 131,072 | +65,536 | `512` f32/row |
| `z,zq,zs` | `vj_m5n_engine.cpp:980-982` | `C*(768*4 + 768 + 24*4)` | 125,952 | 251,904 | +125,952 | `768` / `24` |
| `rw` | `vj_m5n_engine.cpp:983` | `C * 10 * 4` | 1,280 | 2,560 | +1,280 | `10` f32/row |
| `ids,tokref` (x2) | `vj_m5n_engine.cpp:984,990` | `2 * C * 40` | 2,560 | 5,120 | +2,560 | `10` i32/u32 per row |
| `items` | `vj_m5n_engine.cpp:989` | `item_cap(C) * 32` | 10,240 (`320`) | 20,480 (`640`) | +10,240 | `item_capacity(C)` |
| `mh` | `vj_m5n_engine.cpp:992` | `item_cap(C) * 4 * 1408` | 1,802,240 | 3,604,480 | +1,802,240 | legacy/fallback MoE |
| `hsc` | `vj_m5n_engine.cpp:993` | `item_cap(C) * 4 * 44 * 4` | 225,280 | 450,560 | +225,280 | legacy/fallback MoE |
| `mpart` | `vj_m5n_engine.cpp:994` | `item_cap(C)*4*4*768*4` | 15,728,640 | 31,457,280 | +15,728,640 | legacy/fallback MoE |
| `hb[0..2]` (`use_mtp`) | `vj_m5n_engine.cpp:1006` | `3 * C * D * 4` | 1,179,648 | 2,359,296 | +1,179,648 | `D` f32/row |
| `mtp_inq,ins,in,x` (`use_mtp`) | `m5n_spec_engine.inc:13-17` | `C * (6144+768+24576+12288)` | 1,400,832 | 2,801,664 | +1,400,832 | `2*D` / `D` |
| **Total `C`-scaled / rank** | — | — | **182,232,832 B (173.791 MiB)** | **364,463,360 B (347.579 MiB)** | **+182,230,528 B (+173.789 MiB)** | — |

Fixed non-`C`-scaled allocations on the prefill path (`s.ar_inbox = 5,529,600 B`, `s.ar_flags = 24,576 B`, `s.pmeta = 32 B`, `s.nitems = 4 B`, `s.routed = 64 B`, `s.status = 64 B`, `s.mtp_last_h = 12,288 B`) and decode/`fast_rows()`-capped allocations (`hq/h2q/scq/headq`, `fxq`, `fxd`, `logits`, `top`, `result`, `cells`, `inbox`, `flags`) do not scale with `C`, which is why `record_argmax` dies above `30` rows (`vj_m5n_engine.cpp:2409`) and `ar_flags` overflows at `t >= 32`.

---

## 3. HSA Mapping / Copy Boundaries, Prompt / Decode Tables & Arena Layout

- **HSA / Shared Arena VMM Boundaries (`P/tools/m5n/m5n_hsa.hpp`)**:
  - `shared_arena` (`m5n_hsa.hpp:293-325`): `limit = 1,048,576`, `tail = 1024`, `prefix = 1,047,552 * row`. Notice `1,047,552 = 16,368 * 64`, so `1,047,552 % 64 == 0` — aligned 64-row chunks never straddle the physical VMM handle split **at multiples of 64**.
  - **Mid-chunk boundary hazard**: If a prompt resumes from a 32-aligned checkpoint at `1,047,520` (`32` rows short of `1,047,552`) and dispatches `M = 64` rows (`1,047,520..1,047,583`), KV/ikey appends would straddle `1,047,552` across non-contiguous VMM backing handles (`s.q.alloc` vs `System::copy` which splits at `sys->mappings` boundaries in `m5n_hsa.hpp:137-155`). Device kernels assume contiguous virtual addresses (`b.kv + pos * mk::kKvRow`), so resident VMM virtual-address continuity holds only if the VA reservation itself is contiguous.
  - `m5n_hsa.hpp:352`: `if (k.priv) die(name + " needs scratch memory");` enforces zero private scratch on all loaded `.co` kernels.
- **Prompt / Decode Tables & Checkpoints**:
  - `P/tools/m5n/m5n_arena.hpp:8`: `slots = 4, stride = 524,288, limit = 1,048,576, rows = 2,097,152`.
  - `P/tools/m5n/m5n_prompt_cache.hpp:18` & `m5n_cache_engine.inc:5, 11-16`: `kCacheChunk = 32`; GDP ring checkpoints assume checkpoints exist only at multiples of 32 where ring slot 0 holds the state and slots 4..7 hold conv history; `s.cache_table` is sized `(kCtxCap / 32) * 8`.
  - `P/tools/m5n/vj_m5n_engine.cpp:4516-4517`: `e.cap` is set to `max(kMtpDepth + 1, chunk)` (and `max(cap, 30)` if `lanes > 1`).
  - `P/tools/m5n/m5n_spec_engine.inc:149-151` (`record_mtp_append_gpu`): with `M5N_PACKED`, `ring = 2048` (`live_bytes = 2048 * 400 = 819,200 B`), `pitch = 4096` (`vj_m5n_engine.cpp:321, 1154`). Wraps `base % ring + rows > ring` back to slot 0 via `draft_copy`. Works cleanly for `rows <= 64` since `mp.toks` in `MtpPrepQ8KA` has size `64` (`vj_m5n_attn_prefill_abi.hpp:17`), though `s.hb` (`cap * D`) and `s.mtp_inq/ins/in/x` require `cap >= 64`.

---

## 4. Launch Shapes, Alignment / Remainder (`M = 5..64`), Static Dimensions

Tracing `forward()` (`vj_m5n_engine.cpp:3300-3355`) and `run_block_prefill()` (`vj_m5n_engine.cpp:2772-3025`) at `M = 5..64`:

| Stage / Kernel | Grid `(gx, gy, gz)` | Block | `M=64` Alignment / Remainder / Bound Notes |
|---|---|---|---|
| `embed_batch` (`3319`) | `(D/256=12, M, 1)` | `256` | **FAIL at M=61..64**: `EmbedBatchKA::toks[60]` OOB |
| `write_mix_q8` (`2727`) | `(M, 1, 1)` | `1024` | `dim=3072` exact |
| `gemm_q8` (`1468-1501`) | `((M+31)/32, (N+31)/32, sk)` | `128` | **FAIL at M>=33 with packed**: `die()` on `w.packed && mt > 1`. `choose_sk` uses `mt=2`, checks `mt*nt*sk <= 384`, `sk*N <= 12288`. Tail `M=5..64` handled by `M`-bounds checks in `32x32` kernels (`M%32 != 0` remainder) |
| `sk_reduce_*` (`1500`) | `((N+127)/128, M, 1)` | `128` | Exact row/col guards |
| `gdp_gates_v2` (`2797`) | `(nh=8, 4, (M+1)/2)` | `64` | Processes 2 tokens/z-tile; remainder safe (`t < M`) |
| `gdp_prep_fast` (`2798`) | `(nh=8, M, 1)` | `256` | Exact |
| `gdp_recur16` (`2799`) | `(nh=8, 16, 1)` | `64` | Single-recurrence pass over `M`; `s.rec` sized for `C * 8 * 720` (sufficient at `C=64`) |
| `gdp_finish_q8` (`2800`) | `(nh=8, M, 1)` | `64` | Exact |
| `sattn_prep_qkvik` (`2811`) | `(2*nh+5, M, 1)` | `64` | Writes `qrow`, `kv`, `ikey` for `pos..pos+M-1` |
| `layernorm_q8` (`2823`) | `(M, 1, 1)` | `1024` | Exact |
| `fmv` (`idx_proj`, `2825`) | `(1, M, 1)` | `256` | `rows = 4` |
| `idx_prep_q` (`2827`) | `(M, 1, 1)` | `256` | Writes `iqrow`, `iw` (`[M][4]`) |
| `idx_score_batch` (`2841`) | `((pos+M+63)/64, 1, 1)` | `256` | Loops over `M` queries against `s.score` (`C * (ctx_rows+16896)`) |
| `radix_slab` / `radix_merge` (`2848-2850`) | `(M, 64)` / `(M, 1)` | — | Requires `ctx_rows <= 262,144` (inactive in `M5N_FAST_ARENA` where `ctx_rows=1,048,576`) |
| `idx_select` (`2854`) | `(M, 1, 1)` | `256` | Writes `sel` (`[M][2048]`) |
| `attn_chunk_fast` (`2861`) | `(M, nchunk, 1)` | `384` | `chunk_keys = 128` (`<=1024`) or `256` (`>1024`), `nchunk <= 16` (`kAttnMaxChunk`) |
| `attn_merge_q8` (`2865`) | `(nh, M, 1)` | `256` | Outputs `mixq/mixs` (`nh*256 <= 1536`) |
| `ar_rsag_writemix_q8` (`2744, 2766`) | `(ntiles, 1, 1)` (`ntiles=min(8, M&~1)`) | `384` | **FAIL at M>=33**: loops tokens `t` and indexes `ar_flags` (`kPArMaxTiles=32`) by `t` -> peer OOB/corruption |
| `router_gemm_{bf16,f32,wide}` (`2959`) | `((M+31)/32, 512/16=32, 4)` | `128` | `mt=2` for `M=33..64`; `lg_part` sized `4*C*512` (sufficient at `C=64`) |
| `router_sk4` (`2962`) | `(M, 1, 1)` | `64` | Exact |
| `router_plan_fast` (`2972`) | `(1, 1, 1)` | `256` | `vj_m5n_moe_prefill_abi.hpp:25`: `prefill_item_capacity(64) = min(640, 512 + 80) = 592` (`PlanArgs` contract allows `M <= 512`) |
| `moe_up_p01_push` (`2978`) | `(300, 1, 1)` | `256` | Persistent 300 WGs; pushes `mix_push_tiles = min(M, 8) = 8` via bounded `<32` flags |
| `moe_up_b2` (`2979`) | `(300, 1, 1)` | `256` | Persistent 300 WGs |
| `moe_down_p01` / `moe_down_b2` (`2981-2982`) | `(300, 1, 1)` | `256` | Persistent 300 WGs |
| `moe_reduce_push_f16` (`2987`) | `(lat_push_tiles=min(M,32), 1, 1)` | `256` | Strides `t += 32`; flag slot `c < 32` |
| `ar_recv_writemix_q8` (`2999`) | `(M, 1, 1)` | `1024` | Reads `mix_push_tiles` (`<=8`) flags |
| `ar_recv_latnorm_q8` (`3016`) | `(M, 1, 1)` | `256` | Reads `lat_push_tiles` (`<=32`) flags |
| `mtp_prep_q8` / `mtp_norm_q8` (`m5n_spec_engine.inc:133,137`) | `(rows, 1, 1)` | `1024` | `MtpPrepQ8KA::toks[64]` fits `M=64` (fails if `>64`) |
| `sattn_prep_kvik` (`m5n_spec_engine.inc:147`) | `(5, rows, 1)` | `64` | Wraps `ring=2048` via `draft_copy` (`live_bytes = 2048*400`) |

---

## 5. Kernels & Compiler Metadata Needed to Certify M64 (`<= 40` VGPR, Zero Spills)

Per `co_metadata_m64.log` and `strict_gate_m64_audit.log` (`llvm-readelf --notes` and `vj_strict_gate.py --max-vgpr 40 --skip-manifest` against `B/bench-j2` and `B/arena-q8`):

- **Already compliant (`<= 40` VGPR, `priv=0, vspill=0, sspill=0, wf=64`)**:
  - `long20_vj_m5n_gemm_q8.co`: `vj_m5n_sk_reduce_fp32`(4), `vj_m5n_sk_reduce_crelu2_q8`(13), `vj_m5n_sk_reduce_splitq8`(12), `vj_m5n_router_gemm_bf16_sk4`(33), `vj_m5n_router_gemm_f32_sk4`(35)
  - `long20_vj_m5n_ar_prefill.co`: `vj_m5n_ar_push_f16`(22), `vj_m5n_ar_recv_latnorm_q8`(14), `vj_m5n_ar_rsag_f16`(31)
  - `long20_vj_m5n_attn_prefill.co`: `vj_m5n_idx_score_batch`(34), `vj_m5n_attn_chunk_fast`(39), `vj_m5n_attn_merge_q8`(12), `vj_m5n_mtp_prep_q8`(40), `vj_m5n_mtp_norm_q8`(32), `vj_m5n_sattn_prep_kvik`(19)
  - `long20_vj_m5n_gdp_prefill.co`: `vj_m5n_gdp_gates_batch`(31), `vj_m5n_gdp_prep_fast`(14), `vj_m5n_gdp_recur8`(29), `vj_m5n_gdp_gates_v2`(40), `vj_m5n_gdp_recur7`(33), `vj_m5n_gdp_recur16`(40), `vj_m5n_gdp_finish_q8`(11)
  - `long20_vj_m5n_moe_prefill.co`: `vj_m5n_router_plan_fast`(25), `vj_m5n_moe_down_b0`(39), `vj_m5n_moe_reduce_push_f16`(31)
  - `long20_vj_m5n_prefill_glue.co`: `vj_m5n_embed_batch`(11), `vj_m5n_write_mix_q8`(40)
  - `long20_vj_m5n_prefill_attn_moe.co`: `vj_m5n_layernorm_q8`(27), `vj_m5n_sattn_prep_qkvik`(17), `vj_m5n_idx_prep_q`(14), `vj_m5n_router_topk_sk4`(40)
  - `long20_vj_m5n_glue.co`: `vj_m5n_embed`(10), `vj_m5n_argmax_part`(19), `vj_m5n_argmax_final`(7), `vj_m5n_allreduce`(18), `vj_m5n_act`(7), `vj_m5n_fmv`(32), `vj_m5n_fmv_bf16`(40)
  - `long20_vj_m5n_cache.co`: `vj_m5n_state_copy`(5), `vj_m5n_page_copy`(5)
  - `long20_vj_m5n_long_select.co` (`bench-j2`): `vj_m5n_long_select`(26)
  - `long20_vj_m5n_packed_score_coarse.co`: `vj_m5n_packed_score`(35)
  - `long20_vj_m5n_parallel_select.co` (`bench-j2`): `vj_m5n_vote_blocks`(6), `vj_m5n_merge_blocks`(21), `vj_m5n_write_blocks`(12)

- **Blocked on `<= 40` VGPR (`> 40` VGPRs, `priv=0, vspill=0, sspill=0, wf=64` today)**:
  - **Prefill path**:
    - `long20_pr32.co`: `vj_m5n_gemm_q8_32x32`(48), `vj_m5n_gemm_q8_32x32_crelu2_q8`(48), `vj_m5n_gemm_q8_32x32_splitq8`(48), `vj_m5n_gemm_q8_32x32_sk`(48) — also missing `_l2` variants needed when `mt > 1`
    - `long20_prwide.co`: `vj_m5n_gemm_q8_wide`(48), `vj_m5n_gemm_q8_wide_sk`(48) — also missing `_l2` variants
    - `long20_vj_m5n_gemm_q8_wide.co`: `vj_m5n_router_gemm_wide`(45) (and unpacked `wide`=48, `wide_sk`=48)
    - `long20_vj_m5n_ar_prefill.co`: `vj_m5n_ar_recv_writemix_q8`(45), `vj_m5n_ar_rsag_writemix_q8`(47, `sgpr=100`, `lds=30772`)
    - `long20_vj_m5n_xpup.co`: `vj_m5n_moe_up_p01_push`(47), `vj_m5n_moe_up_b2`(47) (and `moe_prefill.co` `up_{p01_push,b2,b0,b1}` 46..47)
    - `long20_vj_m5n_xpdn.co`: `vj_m5n_moe_down_p01`(47), `vj_m5n_moe_down_b2`(44) (and `moe_prefill.co` `down_{p01,b2,b1}` 46..47)
  - **Shared / selector kernels**: `vj_m5n_stacked_select`(42), `vj_m5n_packed_score` fine(48), `vj_m5n_full_chunk`(41), `vj_m5n_ar_mix`(48), `vj_m5n_write_mix`(47).

- **Required Compiler & Gate Metadata to Certify M64**:
  1. Target ISA: `gfx906`, `.wavefront_size == 64` (zero `wave32`), `priv == 0`, `vspill == 0`, `sspill == 0`, `FLAT == 0`, `BFE64 == 0`, `uses_dynamic_stack == false`.
  2. Strict gate: run `vj_strict_gate.py --max-vgpr 40 --require-abi-set` on **all** `.co` loops in `build_engine.sh` (including loop 1, and replacing `--max-vgpr 48` on loops 2–3), plus `poll_check.py` (0 bad polls).
  3. LDS & WG size: `.group_segment_fixed_size <= 65536` and `<= 32768` per WG for >=2 concurrent WGs/CU (`vj_m5n_ar_rsag_writemix_q8` is already at `30,772 B` LDS and `sgpr = 100`!).
  4. ABI size parity: `EmbedBatchKA::toks` expanded from `60` to `>= 64` (`kernarg_segment_size` updated consistently between host header and `.co` note), and `vj_m5n_ar_rsag_writemix_q8` flag indexing changed from `t` (`0..63`) to `< 32` bounded tile flags (`t % kPArMaxTiles` with barrier or `<= 32` tile flags like `moe_reduce_push_f16`).
  5. Packed strip `mt = 2` support: `pr32` / `prwide` packed strip GEMM kernels must handle `M > 32` (`mt > 1`, `l2w = true`, or explicit multi-`mt` strip dispatch) and drop the `w.packed && mt > 1` hard `die()` only after ABI/flag/VGPR gates pass.
