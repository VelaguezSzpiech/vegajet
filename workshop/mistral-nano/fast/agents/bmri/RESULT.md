# Wave1 Fast M1/4/8/12 Rank-0 `collapse` & `expert_up` Trace Audit

## 1. Deliverables & Reproducible Extraction
- Extraction script: `/srv/dev-bulk/builds/m5n/fast/agents/bmri/extract_collapse_audit.py`
- Extracted data: `/srv/dev-bulk/builds/m5n/fast/agents/bmri/collapse_audit_data.json`
- Extraction log: `/srv/dev-bulk/builds/m5n/fast/agents/bmri/collapse_audit_report.txt`
- Verified via:
  ```bash
  bash /srv/dev-bulk/builds/m5n/fast/verified-build bmri_extract \
    python3 -B /srv/dev-bulk/builds/m5n/fast/agents/bmri/extract_collapse_audit.py
  ```
  (`1737/1737` `PROTECTED.sha256` passed, exit code `0`, 300/300 `shape` lines verified per width, `FAST_VARIANT fixed fast` -> `FAST_ARM tags fixed 8192`, `rank == 0`).
- Note on `B/wave-1/`: `MRI.md` is present (`8192 fast` table); `Grouped.md` is not present.

---

## 2. Why `collapse` Reports `+expert_up+` and Tens of MB

1. **Trace boundary rule (`tools/m5n/m5n_hsa.hpp`):**
   - `Queue::dispatch(...)` inserts a hardware timestamp stamp (`mark()`) and pushes a new label ONLY when `barrier || labels.empty()`.
   - Any subsequent dispatch with `barrier == false` runs inside the **same barrier group**, does **not** emit a stamp/label, and appends its kernarg words to `mri_args.back()` (under the opening label).
   - `Queue::charge_mri(distinct)` erases each `mri_matrices` pointer on its first match and charges `expert_up` as `distinct[layer] * b.stride`, where on rank 0 `b.hs = 1376`, `b.stride = 561,408` B (~0.56 MB per distinct expert).

2. **Root cause in `mixer_and_routed_fast` (`tools/m5n/vj_m5n_engine.cpp`):**
   - On the **20 GDP+MoE (`G+E`) layers** (`4,5,8,9,10,13,14,15,18,19,20,23,24,25,28,29,30,33,34,37`):
     1. `launch(s, o)` runs on `b.o` (`3072x512`, `kSegHNorm`): `norm64` (`barrier=true`, consumes `+o+` = `1,671,168` B) -> `tile2d` (`barrier=true` at M4/8/12) -> **`collapse`** (`barrier=true`, `SPLIT_K=4` at M4/8/12; at M1, `solo_down` with `barrier=true`).
     2. Immediately afterward, `mixer_and_routed_fast` calls `stage2(up_wgs, !kCompact)`. Since `kCompact == true` (`!kCompact == false`) and `s2.prep_wgs == 0` (GDP has no `idx_prep`), `stage2` dispatches `s.xup[M > 17]` (`vj_m5n_compact_up`, `UpArgs{b.w1, b.stride, ...}`) with **`barrier = false`**.
     3. Consequently, `vj_m5n_compact_up` executes concurrently in the barrier group opened by `collapse` (M4/8/12) or `solo_down` (M1), attributing `+expert_up+` and `distinct[layer] * 561,408` B (~13.7–52.3 MB/layer; 112.3–696.1 MB across 20 layers) to `collapse` (M4/8/12) or `solo_down` (M1).
   - In `B/wave-1/MRI.md`, entries are aggregated by kernel symbol (`collapse`), pulling all 20 `G+E` `expert_up` executions into `collapse`. (`tools/m5n/fast_mri.py` / `wave-1/mri.log` instead routes `+expert_up+` lines to `expert_up`, still conflating the 20 `o_gdp` reductions with `expert_up`.)

3. **Two additional trace boundary overlaps found in the same audit:**
   - **`A+E` `open_qkvik_lat` (`8` layers: `3,7,12,17,22,27,32,36`, M4/8/12):** Immediately after `launch(s, t0)` ends with `collapse` (`2944x3072`, `SPLIT_K=8`), `mixer_and_routed_fast` dispatches `s.k.fmv` (`b.idx_proj`, `4x3072`) with **`barrier = false`**. Because `b.idx_proj` is not registered in `mri_matrices`, `collapse` keeps `names = -` and `0` B, while its measured time rises from `~4.86–6.41 us/call` (`open_qkvo`) to `10.03–10.53 us/call` (`+~4.1–5.2 us/call` from `fmv`).
   - **MoE `ffn_up_moe` (`28` layers: `A+E` and `G+E`):** In `exchange_overlapped_fast`, `b.up` (`1376x3072`, `g.rows != 4096`) dispatches `tile2d` (M4/8/12) or `solo8` (M1) with `barrier = !(up && g.rows != 4096) = false` inside `vj_m5n_up_lat_fast_m4`, followed by `collapse` (`barrier=true` at M4/8/12) and `ep` (`barrier=true`).

---

## 3. Separation: Reducible Projection Work vs Bundled Parallel Execution (Rank 0, 8192 `fixed fast`)

To isolate actual `collapse` work on the 20 `G+E` `o_gdp` calls, we use the measured standalone `o_gdp` `collapse` mean from the 12 non-MoE GDP layers (`4 G+D + 8 G+.`), which run the identical `3072x512`, `SPLIT_K=4` `collapse` grid `(12, M)` alone (`3.85 us` M4, `4.00 us` M8, `3.89 us` M12). For `A+E` `open_qkvik_lat`, `open_qkvo` (`SPLIT_K=8`) gives an upper-reference bound (`4.86 us` M4, `5.17 us` M8, `6.41 us` M12).

| Metric (rank 0 raw ms, 12-step mean) | M1 | M4 | M8 | M12 |
| --- | --- | --- | --- | --- |
| `MRI.md` `collapse` (3-rank max, scaled) | 0.0049 | 1.0364 | 1.3356 | 1.7198 |
| Raw rank0 `collapse` sum (calls) | 0.0055 (1) | 1.1511 (133) | 1.4645 (133) | 1.8437 (153) |
| Pure `collapse -` (excl. 8 `A+E` open) | 0.0055 (1) | 0.4140 (105) | 0.4212 (105) | 0.5697 (125) |
| Bundled 20 `G+E` `collapse +expert_up+` | *(solo_down: 0.4175)* | 0.6569 (20) | 0.9619 (20) | 1.1897 (20) |
| — `b.w1` weight traffic (`+expert_up+`) | *(112.28 MB)* | 334.88 MB | 549.29 MB | 696.10 MB |
| — Mean distinct experts/layer (`G+E` / `A+E`) | 10.00 / 10.00 | 29.82 / 29.98 | 48.92 / 49.61 | 62.00 / 62.62 |
| — Separated `G+E` `o_gdp` `collapse` (20 calls) | 0.0000 | **0.0770** | **0.0800** | **0.0778** |
| — Est. bundled `expert_up` (`G+E`, 20 layers) | *(0.2614)* | **0.5799** | **0.8819** | **1.1118** |
| Bundled 8 `A+E` `open_qkvik_lat` (`+fmv`) | 0.0000 | 0.0802 (8) | 0.0814 (8) | 0.0843 (8) |
| — Est. pure `A+E` open `collapse` / `fmv` | 0.0000 | 0.0389 / 0.0414 | 0.0414 / 0.0400 | 0.0513 / 0.0330 |
| **Actual `collapse` total (excl. `expert_up` & `fmv`)** | **0.0055** | **0.5299** | **0.5426** | **0.6988** |
| — Including `fmv` on `A+E` open | 0.0055 | 0.5712 | 0.5826 | 0.7318 |
| — At `MRI.md` scale factor (`0.900x`/`0.912x`/`0.933x`) | 0.0049 | ~0.477 | ~0.495 | ~0.652 |
| Cross-check: `A+E` `stage2_lanes_large +expert_up+` (8) | 0.1506 (18.8 us/L) | 0.2790 (34.9 us/L) | 0.4021 (50.3 us/L) | 0.4923 (61.5 us/L) |

### Totals by Split (`SPLIT_K`, actual `collapse` rank0 ms excl. `fmv`)
- **M1:** `SPLIT_K=4`: 1 call (`0.0055 ms`); `SPLIT_K=8`: 0 calls.
- **M4:** `SPLIT_K=4`: 73 calls (`0.2860 ms`); `SPLIT_K=8`: 60 calls (`0.2439 ms` excl. `fmv`, `0.2852 ms` incl. `fmv`).
- **M8:** `SPLIT_K=4`: 73 calls (`0.2925 ms`); `SPLIT_K=8`: 60 calls (`0.2501 ms` excl. `fmv`, `0.2901 ms` incl. `fmv`).
- **M12:** `SPLIT_K=4`: 93 calls (`0.4184 ms`); `SPLIT_K=8`: 60 calls (`0.2805 ms` excl. `fmv`, `0.3135 ms` incl. `fmv`). *(G+E `open_qkvo_lat` switches from `once_strip4` at M4/8 to `tile2d`+`collapse` `SPLIT_K=4` at M12.)*

### Totals by Operation & Shape (rank 0, M4 / M8 / M12; M1 has only `vocab` = 1 call, `0.0055 ms`)

| Operation | Shape (rank0) | Split | Calls | M4 ms (part rd / out wr) | M8 ms (part rd / out wr) | M12 ms (part rd / out wr) |
| --- | --- | --- | --- | --- | --- | --- |
| `o_gdp` (`G+D`, `G+.`, `G+E`*) | `3072x512` | 4 | 32 | 0.1232 (6.29 / 1.57 MB) | 0.1280 (12.58 / 3.15 MB) | 0.1245 (18.87 / 4.72 MB) |
| `o_attn` (`A+E`) | `3072x1536` | 4 | 8 | 0.0286 (1.57 / 0.39 MB) | 0.0296 (3.15 / 0.79 MB) | 0.0321 (4.72 / 1.18 MB) |
| `ffn_down_dense` (`G+D`) | `3072x4096` | 4 | 4 | 0.0143 (0.79 / 0.20 MB) | 0.0141 (1.57 / 0.39 MB) | 0.0155 (2.36 / 0.59 MB) |
| `ffn_down_moe` (`G+E`, `A+E`) | `3072x1632` | 4 | 28 | 0.1087 (5.51 / 1.38 MB) | 0.1017 (11.01 / 2.75 MB) | 0.1055 (16.52 / 4.13 MB) |
| `ffn_up_dense` (`G+D`) | `4096x3072` | 8 | 4 | 0.0150 (2.10 / 0.26 MB) | 0.0172 (4.19 / 0.52 MB) | 0.0197 (6.29 / 0.79 MB) |
| `ffn_up_moe` (`G+E`, `A+E`) | `1376x3072` | 8 | 28 | 0.1019 (4.93 / 0.62 MB) | 0.1011 (9.86 / 1.23 MB) | 0.1032 (14.79 / 1.85 MB) |
| `open_qkvo` (`G+D`, `G+.`) | `6144x3072` | 8 | 12 | 0.0583 (9.44 / 1.18 MB) | 0.0621 (18.87 / 2.36 MB) | 0.0769 (28.31 / 3.54 MB) |
| `open_qkvo_lat` (`G+E`, M12) | `6912x3072` | 4 | 0 / 0 / 20 | — | — | 0.1049 (26.54 / 6.64 MB) |
| `open_qkvik_lat` (`A+E`, excl. `fmv`*) | `2944x3072` | 8 | 8 | 0.0389 (3.01 / 0.38 MB) | 0.0414 (6.03 / 0.75 MB) | 0.0513 (9.04 / 1.13 MB) |
| `idx_q` (`A+E`) | `512x3072` | 8 | 8 | 0.0297 (0.52 / 0.07 MB) | 0.0284 (1.05 / 0.13 MB) | 0.0294 (1.57 / 0.20 MB) |
| `vocab` (layer 40) | `87392x3072` | 4 | 1 | 0.0111 (5.59 / 1.40 MB) | 0.0192 (11.19 / 2.80 MB) | 0.0359 (16.78 / 4.19 MB) |

*\*Note: 20 of 32 `o_gdp` calls run overlapped with `expert_up`; 8 `open_qkvik_lat` calls run overlapped with `fmv(idx_proj)` (incl. `fmv`: `0.0802 / 0.0814 / 0.0843 ms`).*

---

## 4. True Opportunity Bounds: Fusing `collapse` or Moving to Consumer

Measured rank-0 ceilings (`MRI.md`-scaled estimates are ~0.90–0.93× of these):

1. **Total non-overlapped critical-path `collapse` ceiling (excludes `20 G+E o_gdp` hidden behind `expert_up` and `8 A+E open_qkvik_lat` hidden beside `fmv`):**
   - **M1:** `0.0055 ms` (`vocab` only)
   - **M4:** `0.4140 ms` (vs `0.5299 ms` all `collapse`, `1.1511 ms` raw misattributed)
   - **M8:** `0.4212 ms` (vs `0.5426 ms` all `collapse`, `1.4645 ms` raw misattributed)
   - **M12:** `0.5697 ms` (vs `0.6988 ms` all `collapse`, `1.8437 ms` raw misattributed)

2. **By consumer / fusion target (rank 0 ms):**
   - **Fuse `ep` into `collapse` for `ffn_up_dense` + `ffn_up_moe` (32 calls, `SPLIT_K=8`):**
     `collapse` and `ep` (`vj_m5n_reg.hip`) already share the identical `(ceil(rows/256), M)` grid, 256-thread block, and 1-to-1 element mapping (as `merge64` in `vj_m5n_wave_split.hip` already does). Fusing eliminates 32 back-to-back barrier launches + `s.hid2` FP32 round-trip (`~1.04 MB * M`), bounded above by **`ep` (`0.139–0.145 ms`)** or `collapse_up` (**`0.117–0.123 ms`**) — i.e., **~0.12–0.14 ms** critical-path opportunity across M4/M8/M12.
   - **Move `collapse` to `ar_mix`/`row_mix`/`compact_down` for `o` + `down` (`SPLIT_K=4`, 3072 cols):**
     These consumers already launch `M` WGs of 1024 threads reading 3 elements/thread (`x[e*1024 + tid]`). Reading `4` FP32 partials (`48 KB/row` = `192–576 KB/layer`, L2-resident) eliminates the `collapse` barrier and intermediate `s.u`/`s.part` store+load.
     - Critical-path (52 non-overlapped calls: `12 G+D/G+. o_gdp + 8 A+E o_attn + 32 ffn_down`): **`0.198 ms` (M4), `0.193 ms` (M8), `0.200 ms` (M12)**.
     - Overlapped `20 G+E o_gdp` (`0.077–0.080 ms` standalone) already runs concurrently with `expert_up` (`440–1760` WGs vs `48–144` `collapse` WGs; `G+E` `collapse+expert_up` totals `32.8/48.1/59.5 us/layer` vs `A+E` `stage2+expert_up` `34.9/50.3/61.5 us/layer`), so moving it to `compact_down` yields near-zero to partial gain (`0` to `~0.08 ms`).
   - **Fuse `open` / `idx_q` in producer (LDS like `once_strip4`) or move to `stage1`/`idx_prep`:**
     - Critical-path (`12 open_qkvo + 8 idx_q`, plus `20 open_qkvo_lat` at M12): **`0.088 ms` (M4), `0.090 ms` (M8), `0.211 ms` (M12)**.
     - Including overlapped `8 A+E open_qkvik_lat` (`0.039–0.051 ms` beside `fmv`): `0.127 ms` (M4), `0.132 ms` (M8), `0.263 ms` (M12). Note `stage1` consumes multiple non-uniform buffers (`proj`, `z`, `q_att`, `kv`, `ikf`), making consumer-side `SPLIT_K=8` reduction expensive in `stage1` vs producer LDS reduction (`once_strip4`).
   - **Move `vocab` (`layer 40`, `SPLIT_K=4`) to `argmax_part`:**
     Bounded by **`0.0055 ms` (M1), `0.0111 ms` (M4), `0.0192 ms` (M8), `0.0359 ms` (M12)**.
