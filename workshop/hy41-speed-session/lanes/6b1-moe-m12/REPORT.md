# 6B-1 — unified HY4.1 expert list and multi-slot sizing

**Offline PASS** on `source` base `c524f84cc255758d512e73af5fff943b0951bbae`. Only the two kernel files and `tests/test_hy41_rows_list_m12.cpp` are added in `6b1-moe-m12.patch`. The repo already tracks its own `REPORT.md`; this report, calculators and binaries live in the lane. No GPU/runtime tests or throughput claims. M>4 engine wiring is a proposal, not enabled by this patch.

## Kernel and proof

`vj_hy41_rows_list_m12(RowsList12KA)` takes 32 argument bytes, grid **1×1×1**, block **192×1×1**. A 512-ID LDS map atomically ORs row bits, detecting duplicates from the returned old mask. Eight ID tiles ballot the 12 populations. Wave zero scans 96 (descending population, ascending tile) counts; lower matching lanes give the rank within a bin. The map then holds ranks; input lanes scatter 4-bit slots into LDS. Six uniform barriers; no inter-group protocol. LDS = 2,048 map + 1,536 slots + 388 histogram + 4 flag.

`DownList12` = 60 + 192×20 = **3,900 B**. Bucket `p` is the exclusive end of the ≥p prefix (`[1]=D`, `[0]=0` reserved). Only mask bits establish slot presence. Unused slots and tail entries are zero. Valid shapes: 1–12 rows, 16–512 available experts. The 4-argument reference returns false on error (status bit 0 to the caller); the kernel ORs 1 into sticky step status. A bad ID or duplicate replaces **every** row by 0–15. Impossible shapes produce an empty list and error without reading IDs. `256` is invalid for a 256-expert test, but legal in the actual 512-expert model.

| gfx906 ELF | VGPR | SGPR | LDS B | `.text` B | private B | VGPR / SGPR spills |
|---|---:|---:|---:|---:|---:|---:|
| `build/vj_hy41_rows_list_m12.hsaco` | 28 | 54 | 3,976 | 4,392 | 0 | 0 / 0 |

`bash verify.sh` builds with `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20`, extracts the gfx906 ELF from the ROCm 6.4.1 bundle, checks `llvm-objdump -h -d` and `llvm-readelf -n` (`build/disasm.txt`, `build/metadata.txt`). `HY41_EMU` and UBSan each passed **4,900/4,900** (4,108 invalid), bytewise on poisoned output plus canaries, status, prefix/order and route inversion. All M=1…12, D=192 distinct, D=16/P=12 identical, all population classes, shuffled and Zipf/correlated routes (mean D=113.34/154.50 at M=8/12), every input lane corrupted individually. Unchanged old list: **1,440/1,440**. `git diff --check` and `git apply --cached --check` passed.

## Per-rank VRAM: replicated private serving

**Exact arena projections for the stated layout**, not total device free memory. `bash audit.sh` uses `audit.cpp`, the arm in `phase1-1229/v3/passive/build/engines/hy41/arm.txt` from `multi-opt/bench_driver.py`, the phase 0B packed weight counts, and this checkout's `RowAlloc`, `alloc_step`, `alloc_fused`, `far::alloc`, `NativeState` and extracted `Prompt::plan(31,…,128,…)`. `build/audit.txt` contains Q5 and Q8, both draft residencies, both deltas and every adjacent failure. All six 0B baseline maxima and six +128 rejections reproduced exactly. Rank 0 binds throughout. Search: every 128 tokens from 2,176 through 1,048,576, including the 246 MiB F32 router discontinuity after 262,144. Context includes output.

`tools/hy41_engine.cpp:313,459–512,821–901` and `core/hy41_rows_step.hpp:33–58`: charge each 16-byte-padded row stride × M, then round the allocation to 256 B. Shared state stays at **C copies, not M**. These deltas are bytes per card relative to M=4 **at the same context T**:

| Charge | 4→8 | 4→12 |
|---|---:|---:|
| Step non-cache including original inputs | 2,599,680 | 5,199,360 |
| Fused | 11,011,584 | 22,023,168 |
| `@card` inputs | 150,528 | 301,056 |
| Beside + lin | 9,034,240 | 18,068,480 |
| Engram2/3 (including four `get` matrices) | 7,095,808 | 14,191,616 |
| Head thresholds | 10,240 | 20,480 |
| **Near subtotal** | **29,902,080** | **59,804,160** |
| Far excluding scan tmp (six regions per row, not heuristic seven) | 56,998,400 | 113,996,800 |
| **Row-set delta incl. scan** | **86,900,480 + 4S** | **173,800,960 + 8S** |
| Proposed native expert scratch delta, separately | 1,711,616 | 4,206,336 |

`S = 4 * attn::scan_tmp(key_row((T-1)/4)+1)` bytes (integer division). Add the near subtotal and expert delta to `kRoomDecode[1]` in the wide path; the existing far-minus-near counter with M then charges the remainder. Preserve the `raw_taken` +526,080 B correction and exact post-load comparison. Merely changing `row_sets` misses the near growth. Extra pinned host inputs are **not VRAM**. Reuse the 4,108,288 B peer inbox outside the slab by completing each tile's exchanges with unique tags and cross-rank retirement before reuse. No extra peer BOs, duplicate draft model or new KV scratch assumed.

Native layout costed here: replace the old buffers with mutually exclusive max-sized storage; `N=16M`. Charge each separately aligned: list 4,096 instead of 768; X `2048N`, boost `4N`, down part `max(kDrPart,24×N×2×256)` (existing capacity covers M=8), unchanged done, GU part `6×N×1024×4`, GU sync `round_up(68N,4096)` for 8+1+8 counters/words. Original sum 3,287,808 B. Resize sync offsets, descriptors and validators accordingly. This is a concrete RT-only widening, not a requirement to triple every legacy allocation.

Arena 32,266,780,672 B; minimum free **314,572,800 B**. Q5 KV, one shared Q8 DFly when on. `Rows only` assumes tiled legacy experts. `Native` includes the proposed scratch above. Δrows at the native maximum; last two columns are free bytes on R0 at native maximum and at the next 128-token boundary.

| C / K / M | DFly | Old max | Rows only | Native max/slot | Δrows B | Free B | +128 free B |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 / 3 / 8 | on | 491392 | 483328 | **483200** | 89,287,424 | 314,661,632 | 313,254,656 |
| 3 / 3 / 12 | on | 309120 | 298368 | **298112** | 177,591,808 | 314,981,120 | 312,870,656 |
| 4 / 2 / 12 | off | 242816 | 234752 | **234496** | 177,247,744 | 316,967,424 | 314,190,336 |
| 2 / 3 / 8 | off | 564736 | 556544 | 556416 | 89,484,032 | 314,734,080 | 313,320,960 |
| 3 / 3 / 12 | off | 358016 | 347136 | 346880 | 177,837,568 | 315,769,344 | 313,658,880 |
| 4 / 2 / 12 | on* | 206208 | 198144 | 197888 | 177,051,136 | 316,815,104 | 314,001,152 |

\* Hypothetical: `hy41_engine.cpp:322` forces C=4 draft-free. Its default K=2 needs multi-token copy proposals; DFly there requires a residency policy change. Headroom beyond the floor can be as little as 88,832 B in the main profiles: reprice any extra allocation before admission.

## Kernel inventory and wiring order

`arm.txt` contains switches, not a kernel manifest. Below is the complete **61-symbol** multi-row decode expansion in `p4-spec/mri_raw.csv` (5,301 rows), checked against `core/hy41_rows_step.hpp:597–716`. Omit `vj_hy41_`; `k#` means all of `k2,k3,k4`. Do not infer the executed path from code-prefetch lists. Leave scalar tails, prefill and DFly on their existing paths.

| Class | Exact names | Treatment |
|---|---|---|
| Local tiles | `rk_copy`, `rk_begin`, `rk_site`, `rk_hc_site`, `rk_act`, `rk_pick`, `rk_screen_k#`, `rkt_argmax`, `rkt_engram_rows`, `site_engram_rows_x` | Rebase buffers/thresholds, results and sync; keep Engram send + consume together. |
| Projection tiles | `rmi_in4_k#`, `rmi_val_k#`, `far_query` | Repack tile-local arguments, strides and grids. |
| Private KV tiles | `rmqi_k#`, `rmpi_win_k#`, `rmpi_sp_k#`, `far_store_indep`, `far_pack_indep`, `stripe_scan_indep`, `far_merge_indep`, `far_gather_indep` | Independent slots only within a mutable grid; order writes by depth. Keep scan→merge and mailbox lifetimes together. |
| Tile first; native reuse candidates | `rows_q8s4_k#`, `rows_q8s8_k#`, `rows_q8s16_k#`, `rows_q8s8s_k#`, `rows_lane8_k#`, `site4_rows64_relay`, `split_first2_walk2`, `split_first2_walk4` | Wider projection/FFN products can reuse weights; wider sites reduce launches but need new line/cell layout. `walk4` covers 3/4. |
| Change producer | `split_pick2_list` | Its last wave builds the **old** list. For M>4 use `split_pick2_rows` per tile, barrier after all picks, one `rows_list_m12` per MoE layer/rank with dense 64 B ID stride. |
| Native unified consumers | `gu_s64_rows_{16,18,21,22,22_18,23}_o`, `down_rt_{18,21,23}` | Need new ABI readers, 12 classes, `16*r+slot[r]` without `&63`, widened task/part and completion logic. Preserve reduction order; split high-P work into bounded register tiles. Old consumers cannot read this list. |

1. Keep `kSiteRowsMax`, `kRmRows` and `far::kRowsMax` at 4. Separate physical slot, transient row and tile index. For a single slot's consecutive positions use **2×4, 3×4 or 4×3** respectively: `rmq_k#`, `rmc_{win,sp}_k#` when the shared-cache fit checks hold, `rmp_k#` only for qualifying private gathered sparse regions. These are **not** arbitrary independent-slot kernels. For private batching use the observed `rmqi/rmpi` path by depth; current `indep_attn::positions` only authorizes specific base+one aliases. Never cross slots in a consecutive tile. For C=4, 3×4 works for row-local math or depth-major independent grids, not consecutive attention.
2. Expand `SpecRows`, owner/commit and results, `hy41_engine_rows.inc` lists/ages/MRI and `SlotListCache` keys (current 32-bit packing is insufficient), `DraftCard::hidden/region[4]` and `SlotDfly::offer` beyond `d[0]`. Bind persistent state by slot, scratch by transient row. Check budgets, EOS, cancellation, position and pool boundaries per depth. Order same-slot raw/store and packed-pool RMW; validate causal tails and roll back rejected cache writes before reuse. Commit only the matching prefix plus target correction/bonus. Fall back to shorter verified tiles at unsafe boundaries.
3. Add a wide host planner above `rows_merge`, exact span and reverse-launch checks, fresh tags and matching peer order. Don't widen `kSiteRowsMax` in place: `2*kSiteRowsMax <= kRows` is already tight. Register the new module, gate manifest, code pack and dispatch guards only at integration. Validate tokens, cache replay/rejection, arena commitments and paired hardware timings separately; the speed targets are unverified.
