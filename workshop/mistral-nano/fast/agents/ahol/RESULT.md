# Static Analysis: Nano gfx906 Packed Paths, Materialized Hooks (`s.h2`, `s.hid2`), and Head Q8 `scale0` Skipping

Read-only offline analysis (`VJ_ALLOW_GPU=0`, no build, no GPU).
Sources audited: `P=/srv/dev/projects/m5n-fast` (note: live edits to `tools/m5n/vj_m5n_engine.cpp` [5636 lines], `tools/m5n/m5n_concise.hpp`, `tools/m5n/m5n_concise.inc`, and `ops/kernels/m5n/vj_m5n_concise_abi.hpp` occurred at 02:58–03:01; line numbers below match the final read state).

## 1. Build Configurations Audited

From `P/tools/m5n/build_engine.sh`:
- **path-b Q8 (default)**: `M5N_PACKED=1 M5N_FUSED_ROWS=1 M5N_MATCH_N32BANK=1 M5N_STACKED_SELECT=1 M5N_PACKED_SCORE=1 M5N_FULL_CHUNK=1` (`M5N_INT8_ROWS=0`, `M5N_TURBO_MAX=0`).
  - Defines `M5N_PACKED`, `M5N_WAVE_SPLIT`, `M5N_TEN`, `M5N_WIDE30`, `M5N_FUSED_ROWS`. Does **not** define `M5N_ONCE`, `M5N_INT8_ROWS`, `M5N_TURBO_MAX`, `M5N_FAST_BENCH`.
  - `kCompact = true` (`vj_m5n_engine.cpp:302`), `use_int8 = false`, `low_options = 3523` (`1|2|64|128|256|1024|2048`, `vj_m5n_engine.cpp:643`).
- **path-c Turbo-Max**: same plus `M5N_INT8_ROWS=1 M5N_TURBO_MAX=80|100` (`build_engine.sh:22-30,129-134,184`).
  - `kCompact = true`, `use_int8 = true`, `low_options = 3523`.
- **Layer geometry** (`P/core/m5n_model.hpp:31-38`):
  - `kMixers[32..39]` = `G, G, G, A, G, G, G, G`.
  - `kFfns[32..39]` = `E, E, E, ., E, E, D, D`.
  - L32,33,34,36,37 are MoE (`'E'`, `b.up.rows = 1376` TP0/1, `1344` TP2; `b.down_lat.cols = lat_stride(tp) = b.up.rows + 256` = `1632` TP0/1, `1600` TP2).
  - L35 has no FFN (`'.'`; `if (ffn)` skipped at `vj_m5n_engine.cpp:3390`).
  - L38,39 are dense (`'D'`, `b.up.rows = 4096`, `b.down.cols = 4096`).
  - In `load_block` (`vj_m5n_engine.cpp:1182-1189,1296-1311`), `proj = kCompact && i != kMtpBlock` is `true` for all trunk blocks 0..39, so `b.up.packed == true`, `b.down.packed == true`, and `b.down_lat.packed == true`.

## 2. Verdict: Are `s.h2` and `s.hid2` Real Materialized FP32 Arrays?

**YES** on both path-b Q8 and path-c Turbo-Max for every `M = 1..30` dispatch variant at the `residual_ffn` hook point (`vj_m5n_engine.cpp:3428-3430`, after FFN up+down and before `exchange_mix` X2):

- **`s.h2`**: real materialized `[M][3072]` row-major FP32 array (`stride = 3072`, allocated `C * D` at `vj_m5n_engine.cpp:1033`) on L32,33,34,36,37 (MoE) and L38,39 (dense).
- **`s.hid2`**: real materialized FP32 array on L32,33,34,36,37 (MoE), allocated `C * 12288` (`vj_m5n_engine.cpp:1046`), with **row stride `lat_stride(tp) = b.up.rows + 256`** (`1632` on TP0/1, `1600` on TP2 — **not** `b.up.rows` and **not** `12288`):
  - Columns `[0 .. b.up.rows - 1]`: post-`crelu2` shared-expert hidden FP32 output.
  - Columns `[b.up.rows .. b.up.rows + 255]`: RMSNormed routed latent FP32 output.
  - `down_lat` (`vj_m5n_engine.cpp:3402`) reads `s.fxq`/`s.fxd` and writes `s.part`; it never mutates `s.hid2`.
- L38,39 (dense) also materialize `s.hid2` (`rows = 4096, y_stride = 4096`), though `m5n_concise.hpp:64` sets `hcols = 0` for `j = 6, 7` (unused).

## 3. Complete Dispatch Trace (`M = 1..30`)

`row_exchange(block)` (`vj_m5n_engine.cpp:543-549`, `ops/kernels/m5n/vj_m5n_row_codec.hpp:11-13`):
- **path-b Q8** (`use_int8=false`): `false` for `M = 1..8`, `true` (FP16 row protocol) for `M = 9..30`.
- **path-c Turbo-Max** (`use_int8=true`): `true` (INT8 row protocol) for `M = 1..30`.

### 3A. Writers of `s.h2` (`[M][3072]` FP32)

| Layers | Profile | `M` | Kernel dispatched | `s.h2` write site |
|---|---|---|---|---|
| L32,33,34,36,37 (MoE, `over=true`) | path-b Q8 | `1..3, 7, 8` | `s.fuse8[0]` (`vj_m5n_down4`, `mix_row`) | `vj_m5n_compact.hip:196` → `vj_m5n_mix.hiph:70` |
| L32,33,34,36,37 (MoE) | path-b Q8 | `4..6` | `s.low_down` (`lowdown4`, `low_options & 64`) | `vj_m5n_low_down.hip:100,103` → `vj_m5n_mix.hiph:70` |
| L32,33,34,36,37 (MoE) | path-b Q8 | `9..17` / `18..30` | `s.row_down[0/1]` (`vj_m5n_rowdown4/8`) | `vj_m5n_compact.hip:100` → `vj_m5n_mix.hiph:70` |
| L32,33,34,36,37 (MoE) | path-c Turbo-Max | `1..17` / `18..30` | `s.row_down[0/1]` (`vj_m5n_i8down4/8`) | `vj_m5n_compact.hip:98` → `vj_m5n_row_i8_mix.hiph:45-47` |
| L38,39 (dense, `over=false`) | path-b Q8 | `1..8` | `s.k.ar_mix_fast` (`mix_row`) | `vj_m5n_overlap_m.hip:14-16` → `vj_m5n_mix.hiph:70` |
| L38,39 (dense) | path-b Q8 | `9..30` | `s.row_mix` (`vj_m5n_row_mix`) | `vj_m5n_row_mix.hip:37` → `vj_m5n_mix.hiph:70` |
| L38,39 (dense) | path-c Turbo-Max | `1..30` | `s.row_mix` (`vj_m5n_row_mix_i8`) | `vj_m5n_row_mix.hip:35` → `vj_m5n_row_i8_mix.hiph:45-47` |
| Fallback `!fast_m()` (`M=1`, `lanes==1` or `M5N_REPLAY=1` or `!(low_options&256)`) | both | `1` | `s.k.ar_mix` (if `merged()`) or `write_mix` | `vj_m5n_ar_mix.hip:21` → `vj_m5n_mix.hiph:70` |

### 3B. Writers of `s.hid2` latent cols `[b.up.rows .. b.up.rows+255]` (`L32,33,34,36,37`, `y_stride = w`)

Because `b.up.packed == true`, `exchange_overlapped_fast` always takes `if (M > 4 || b.up.packed)` (`vj_m5n_engine.cpp:2391-2405`) for all `M = 1..30`:
- path-b Q8, `M = 2..12` (`low_options & 2048`, `lane_step`): `s.latent_row` (`vj_m5n_latent_row.hip:184`: `k->norm.out[size_t(t) * up.y_stride + tid] = mine`).
- path-b Q8, `M = 1, 13..30`: `s.k.up_lat_fast[1]` (`vj_m5n_overlap_m_body.hiph:61`: `k->norm.out[size_t(t) * up.y_stride + tid] = mine`).
- path-c Turbo-Max, `M = 1..30`: `s.latent_i8` (`vj_m5n_latent_i8.hip:46`: `k->norm.out[size_t(t) * up.y_stride + tid] = mine`).
- Fallback `!fast_m()`, `M = 1`: `s.k.ar_mix` (`vj_m5n_ar_mix.hip:37`).

### 3C. Writers of `s.hid2` shared-up cols `[0 .. b.up.rows-1]` via `launch(s, FastSet)` (`vj_m5n_engine.cpp:1861-2009`)

Both path-b Q8 and path-c Turbo-Max take the exact same `if (t.packed)` path (`nseg=1`, `gate_wgs=router_wgs=0`, `cols=3072`, `xd=nullptr`, `flags = kSegCrelu2|kSegQ8Out`, `y_stride = y_q_cols = w`):

| Layers (`rows`) | `M` | Dispatched kernel sequence (`bar`) | Final FP32 `s.hid2` write site |
|---|---|---|---|
| MoE (`1376`/`1344`) | `1` (`lane_step`, `low_options&1024`) | `s.solo8` (`false`) → `s.ep` (`true`) | `vj_m5n_solo.hip:72` → `vj_m5n_reg.hip:69-71` |
| MoE (`1376`/`1344`) | `1` (`!lane_step` or `!(low_options&1024)`) | `s.sp[7]` (`b7`, `false`) → `s.red[7]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| MoE (`1376`/`1344`) | `2..7` | `s.sp[7]` (`b7`, `false`) → `s.collapse_ep` (`true`) | `vj_m5n_collapse_ep.hip:20` |
| MoE (`1376`/`1344`) | `8..12` (incl. **M=10**) | `s.sp[67]` (`a23`, `R=5,S=8`, `false`) → `s.collapse_ep` (`true`) | `vj_m5n_collapse_ep.hip:20` |
| MoE (`1376`/`1344`) | `13..15` | `s.sp[67]` (`a23`, `false`) → `s.red[67]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| MoE (`1376`/`1344`) | `16` | `s.sp[55]` (`a11`, `R=4,S=8`, `false`) → `s.red[55]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| MoE (`1376`/`1344`) | `17..21` (incl. **M=20**) | `s.sp[67]` (`a23`, `false`) → `s.red[67]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| MoE (`1376`/`1344`) | `22..26` | `s.sp[78]` (`a34`, `R=6,S=8`, `false`) → `s.red[78]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| MoE (`1376`/`1344`) | `27..30` (incl. **M=30**) | `s.sp[67]` (`a23`, `false`) → `s.red[67]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| MoE fallback `!fast_m()` | `1` | `s.short_set` (`kGemvCrelu2`, `true`) | `vj_m5n_short.hip:16-17` |
| Dense L38,39 (`4096`) | `1` (`lane_step`, `low_options&1024`) | `s.solo8` (`true`) → `s.ep` (`true`) | `vj_m5n_solo.hip:72` → `vj_m5n_reg.hip:69-71` |
| Dense L38,39 (`4096`) | `2..7` | `s.wide8[m]` (`true`) → `s.ep` (`true`) | `vj_m5n_wide8.hip:137` → `vj_m5n_reg.hip:69-71` |
| Dense L38,39 (`4096`) | `8..10` (incl. **M=10**) | `s.sp[67]` (`a23`, `true`) → `s.collapse_ep` (`true`) | `vj_m5n_collapse_ep.hip:20` |
| Dense L38,39 (`4096`) | `11..12` | `s.sp[55]` (`a11`, `true`) → `s.collapse_ep` (`true`) | `vj_m5n_collapse_ep.hip:20` |
| Dense L38,39 (`4096`) | `13..14, 28..30` (incl. **M=30**) | `s.sp[55]` (`a11`, `true`) → `s.red[55]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| Dense L38,39 (`4096`) | `15..16, 20` (incl. **M=20**) | `s.sp[67]` (`a23`, `true`) → `s.red[67]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |
| Dense L38,39 (`4096`) | `17..19, 21..27` | `s.sp[78]` (`a34`, `true`) → `s.red[78]` (`true`) → `s.ep` (`true`) | `vj_m5n_strip.hip:218` → `vj_m5n_reg.hip:69-71` |

**Unreachable branches for packed FFN (`t.packed == true`)** — `if (t.packed)` returns at `vj_m5n_engine.cpp:1927,1941,1951,1971,1983,2005,2009`:
- `M5N_ONCE` (`vj_m5n_engine.cpp:1834`): not defined in `build_engine.sh`.
- `s.fold_down[m]` (`1945`), `s.open_strip[m]` (`1974`): `!up` only.
- `s.grid[0..3]` (`2012-2034`), `s.direct[m]` (`2038-2056`), **`s.split[0..3]` for `M=10/20/30` (`2058-2085`)**, **`s.pure5` for `M=10` (`2086-2090`)**, `s.k.gemv_fast` (`2093-2112`), `s.k.gemv_split` (`2106`): all unreachable when `t.packed == true`. *(Note: even on the dead unpacked `s.split[0..1]` path, `merge64` at `vj_m5n_wave_split.hip:167-171` writes post-`crelu2` FP32 to `g.y`.)*

## 4. `scale == 0` Rows Skipping Head Q8 Writes When `s.hb[cur]` Is Used

In `record_argmax` (`vj_m5n_engine.cpp:3517-3561`):
- `fast = !draft && fast_m() && (rows > 1 || (lane_step && canonical_row()))` (`vj_m5n_engine.cpp:3523`).
- `head_in(s)` returns `use_mtp ? s.hb[cur] : s.h` (`vj_m5n_engine.cpp:2140`).
- `q8_of(head_in(s))` returns `s.headq` when `fast && use_mtp` (`vj_m5n_engine.cpp:1677`) and `s.hq` when `!use_mtp` (`1678`).
- **Proof that `s.headq` (or `s.hq`) is already populated for all rows `0..M-1` when `fast == true` on `record_rows`**:
  - L39 calls `exchange_mix(39, &Rank::part, ..., open_args(..., 40))` (`vj_m5n_engine.cpp:3431-3436`).
  - `open_args` at `i == nblocks` passes `read_of(head, s.head_norm, head_in(s))` to `mix_args` (`vj_m5n_engine.cpp:2143`), which sets `read[0].q = q8_of(head_in(s))` (`s.headq` when `use_mtp`).
  - Both `write_mix_wg<true>` (`ops/kernels/m5n/vj_m5n_mix.hiph:70-72`) and `row8::write` (`ops/kernels/m5n/vj_m5n_row_i8_mix.hiph:45-49`) unconditionally write **both** FP32 `s.hb[cur]` and Q8 `s.headq` (stride `kQ8RowBytes = 3456` bytes/row) for every row `0..M-1`.
  - `residual` dispatches `low_a` with `bar=true` and `low_head` with `bar=true` (`m5n_concise.inc:30-32`), leaving FP32 `s.hb[cur]` untouched for MTP.
- **Verdict**: On the `fast == true` decode path (`record_rows` with `M >= 2`, or `M == 1 && canonical_row()`), skipping `scale[t] == 0` rows in `low_head` when writing `s.headq` (or `s.hq`) **IS safe**.

## 5. Hazards & Actionable Corrections

1. **Compile error — missing `State::enabled` field** (`tools/m5n/vj_m5n_engine.cpp:3778,3806` vs `tools/m5n/m5n_concise.hpp:91-131`):
   - `step_rows` reads `thoughts.enabled`, which does not exist in `vegajet::m5n::concise::State`.
   - **Action**: Add `bool enabled = false;` to `State` (set in `start`/`scan`/`reset`, or derive from `chats`).

2. **Type-punned `LowB::out` stride hazard in `low_head`** (`tools/m5n/vj_m5n_engine.cpp:3537`, `tools/m5n/m5n_concise.inc:28`, `ops/kernels/m5n/vj_m5n_concise_abi.hpp:4`):
   - `s.headq` / `s.hq` is `uint8_t*` with row stride **`kQ8Row = kQ8RowBytes = 3456` bytes** (`3072` int8 codes + `96 * 4` fp32 scales, `vj_m5n_engine.cpp:425`, `vj_m5n_mix.hiph:24`), cast to `float*` into `LowB::out`.
   - **Action**: `low_head` must reinterpret `b.out` as `uint8_t*` with byte stride `3456` and write `_Float16`-rounded `float` scale `dd = amax / 127.0f` at offset `3072 + 4 * block` to match `store_q8` (`vj_m5n_mix.hiph:16-19`).

3. **`low_b` must NOT skip `scale[t] == 0` rows when `out != base` (non-`fast` head path)** (`tools/m5n/vj_m5n_engine.cpp:3537-3539`, `tools/m5n/m5n_concise.inc:34`):
   - When `fast == false` (`M == 1` with `lanes == 1`, `M5N_REPLAY=1`, or `!(low_options & 256)`), `dst` is `s.concise.head` (separate buffer != `x`), dispatched via `low_b`. Skipping `scale == 0` rows leaves stale/uninitialized floats in `s.concise.head`.
   - **Action**: In `low_b`, only skip `scale[t] == 0` when `b.out == b.base` (as in `residual_ffn` on `s.part`); otherwise copy `b.base[t]` to `b.out[t]`.

4. **`thoughts.active` guard outside `step_rows`** (`tools/m5n/vj_m5n_engine.cpp:3533-3534,3664,3787`):
   - Prefill (`forward()`) leaves `s.headq` unwritten (`read_q8(..., nullptr, nullptr)` at `vj_m5n_engine.cpp:3011,3041`). `step_rows` clears `thoughts.active = false` at `3787`, but an exception or direct `record_rows` call could leak `thoughts.active = true` into `forward()`.
   - **Action**: Ensure `thoughts.active` is cleared via RAII/scope guard around `record_rows` or explicitly forced `false` at entry to `forward()`.

5. **Missing kernel artifacts referenced by live WIP** (`tools/m5n/vj_m5n_engine.cpp:692-694`, `tools/m5n/m5n_concise.inc:30,34`):
   - `concise.co` (`vj_m5n_low_a`, `vj_m5n_low_b`, `vj_m5n_low_head`) and constants `low_a_block`, `low_a_lds`, `low_b_groups`, `low_b_block` do not exist yet in `P/ops/kernels/m5n/` or `P/tools/m5n/build_engine.sh`.
   - **Action**: Add the kernel source, compile/gate it in `build_engine.sh`, and define those launch constants before building with `-DM5N_CONCISE`.

6. **Keep `bar=true` around `s.hid2` / `s.part` hooks** (`tools/m5n/vj_m5n_engine.cpp:1938,1997,2004,2007-2008,3402,3430`, `tools/m5n/m5n_concise.inc:30,34`):
   - On MoE layers, `s.solo8` / `s.sp[7/55/67/78]` launch with `bar=false` to overlap `latent` (safe: disjoint columns `[0..b.up.rows-1]` vs `[b.up.rows..b.up.rows+255]` in `s.hid2` and `s.fxq`/`s.fxd`), and `s.collapse_ep`/`s.red[v]`/`s.ep` restore `bar=true`.
   - **Action**: Preserve `bar=true` on `low_a`, `low_b`, `low_head`, and `exchange_mix` (already true in current `m5n_concise.inc:30,34` and `vj_m5n_engine.cpp:2209`). On path-c Turbo-Max, ensure `low_b` outputs remain finite inside the FP16 domain (`<= 65504`), because `row8::peak` (`ops/kernels/m5n/vj_m5n_row_codec.hpp:19-22`) converts larger magnitudes to `inf` and poisons `s.status`.

## 6. Verification

- Static read-only trace only; no compile, no GPU, no edits outside `/srv/dev-bulk/builds/m5n/fast/agents/ahol`.
- Deliverable: `/srv/dev-bulk/builds/m5n/fast/agents/ahol/RESULT.md`.
- Files inspected: `P/tools/m5n/vj_m5n_engine.cpp`, `P/tools/m5n/build_engine.sh`, `P/tools/m5n/m5n_concise.hpp`, `P/tools/m5n/m5n_concise.inc`, `P/core/m5n_model.hpp`, `P/ops/kernels/m5n/vj_m5n_concise_abi.hpp`, `P/ops/kernels/m5n/vj_m5n_row_codec.hpp`, `P/ops/kernels/m5n/vj_m5n_mix.hiph`, `P/ops/kernels/m5n/vj_m5n_row_mix.hip`, `P/ops/kernels/m5n/vj_m5n_row_mix.hiph`, `P/ops/kernels/m5n/vj_m5n_row_i8.hiph`, `P/ops/kernels/m5n/vj_m5n_row_i8_mix.hiph`, `P/ops/kernels/m5n/vj_m5n_overlap_m.hip`, `P/ops/kernels/m5n/vj_m5n_overlap_m_body.hiph`, `P/ops/kernels/m5n/vj_m5n_ar_mix.hip`, `P/ops/kernels/m5n/vj_m5n_compact.hip`, `P/ops/kernels/m5n/vj_m5n_low_down.hip`, `P/ops/kernels/m5n/vj_m5n_latent_row.hip`, `P/ops/kernels/m5n/vj_m5n_latent_i8.hip`, `P/ops/kernels/m5n/vj_m5n_solo.hip`, `P/ops/kernels/m5n/vj_m5n_wide8.hip`, `P/ops/kernels/m5n/vj_m5n_strip.hip`, `P/ops/kernels/m5n/vj_m5n_collapse_ep.hip`, `P/ops/kernels/m5n/vj_m5n_reg.hip`, `P/ops/kernels/m5n/vj_m5n_wave_split.hip`, `P/ops/kernels/m5n/vj_m5n_short.hip`, `P/ops/kernels/m5n/vj_m5n_open_strip.hip`, `P/ops/kernels/m5n/vj_m5n_fold_down.hip`, `P/ops/kernels/m5n/vj_m5n_grid.hip`, `P/ops/kernels/m5n/vj_m5n_gemv_m_body.hiph`, `P/ops/kernels/m5n/vj_m5n_gemv_m_abi.hpp`.
