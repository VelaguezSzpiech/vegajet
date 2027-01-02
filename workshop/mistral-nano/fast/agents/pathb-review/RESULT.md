# Independent Audit: Path B (`m5n/fast` unstaged diff vs `9e386d40`)

## Scope and Constraints
- Strictly offline CPU-only audit (`VJ_ALLOW_GPU=0`); no recompiles, no GPU/gpuq, no patches, no edits outside `/srv/dev-bulk/builds/m5n/fast/agents/pathb-review`.
- Read-only sources: `P=/srv/dev/projects/m5n-fast` (`m5n/fast` HEAD `9e386d40`), `B=/srv/dev-bulk/builds/m5n/fast`, `R=/srv/dev-bulk/builds/m5n/release`.
- Modified files in `git diff 9e386d40`:
  - [test_m5n_heat.cpp](file:///srv/dev/projects/m5n-fast/tests/test_m5n_heat.cpp)
  - [build_engine.sh](file:///srv/dev/projects/m5n-fast/tools/m5n/build_engine.sh)
  - [compact_abi.txt](file:///srv/dev/projects/m5n-fast/tools/m5n/compact_abi.txt)
  - [early-vrmem](file:///srv/dev/projects/m5n-fast/tools/m5n/fast_ops/early-vrmem)
  - [m5n_heat.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_heat.hpp)
  - [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp)
- New HIP kernels reviewed:
  - [vj_m5n_collapse_ep.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_collapse_ep.hip)
  - [vj_m5n_fold_down.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_fold_down.hip)
  - [vj_m5n_wide8.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_wide8.hip)
- Supporting files inspected:
  - [vj_m5n_packed_score.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_packed_score.hip)
  - [vj_m5n_lanes_abi.hpp](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_lanes_abi.hpp)
  - [vj_m5n_lanes_rows.hiph](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_lanes_rows.hiph)
  - [vj_m5n_gemv_m_body.hiph](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_gemv_m_body.hiph)
  - [vj_m5n_gemv_m_abi.hpp](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_gemv_m_abi.hpp)
  - [vj_m5n_glue_abi.hpp](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_glue_abi.hpp)
  - [vj_m5n_gdp_stage.hiph](file:///srv/dev/projects/m5n-fast/ops/kernels/vj_m5n_gdp_stage.hiph)
  - [vj_m5n_strip.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_strip.hip)
  - [vj_m5n_reg.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_reg.hip)
  - [m5n_arena.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_arena.hpp)
  - [teacher_gate.py](file:///srv/dev/projects/m5n-fast/tools/m5n/teacher_gate.py)
  - [check.py](file:///srv/dev-bulk/builds/m5n/fast/path-b/check.py) and [pre-canonical.py](file:///srv/dev-bulk/builds/m5n/fast/path-b/pre-canonical.py)
  - [wave.json](file:///srv/dev-bulk/builds/m5n/fast/path-b/wave.json), [selection.json](file:///srv/dev-bulk/builds/m5n/fast/path-b/selection.json), [canonical.log](file:///srv/dev-bulk/builds/m5n/fast/path-b/canonical.log), [live-parity.log](file:///srv/dev-bulk/builds/m5n/fast/path-b/live-parity.log)

## Findings Summary
- **P0 defects**: 0
- **P1 defects**: 0
- **P2 / non-blocking observations**: 3 (listed below)

## Area-by-Area Audit

### 1. Packed `coarse_score` long query grouping
- **Checked**: [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L1371-L1420), [vj_m5n_packed_score.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_packed_score.hip#L26-L107), [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L3590-L3604), [m5n_arena.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_arena.hpp#L33-L44).
- `regroup` is guarded by `(low_options & 1) && packable && !packed && M >= 4 && M <= 12` under `#if defined(M5N_FAST_ARENA) && M5N_SCORE_COARSE == 2`.
- Contiguity and bounds are checked before writing `groups.run[]`: `(span.run[i] & 255) != consumed || !n || n > M - consumed`, `groups.runs == vm::kLaneRuns` (10), and `regroup &= consumed == M`.
- Split chunk sizes are `std::min(n, 3u)`, matching `score_rows<1|2|3>` in `vj_m5n_packed_score.hip:99-105`. For `M <= 12` with at least one run `>= 4`, max output runs is `12 - 4 + 2 = 10 == vm::kLaneRuns`.
- Consecutive same-lane / `pos == prev.pos + 1` invariants within each run are enforced by `lane_table()` (`vj_m5n_engine.cpp:3590-3604`) and the `vm::arena::split` slice builder (`vj_m5n_engine.cpp:2560-2571`).
- For `fine == 1` under `regroup`, dispatching `packed_score[0]` (`SCORE_SPLIT=2, SCORE_KEYS=64`, block `128`, grid `(M, cols/64, 1)`) executes `score_rows<1>` cleanly because `a.pos != 0` bypasses `rows.run`. `cols` is always a multiple of 128 (`coarse`) or 16384 (`fine`, since `budget` is 2048/8192/16384).
- `s.score` / `block_ids` offsets match: `ids = (const unsigned*)(a.score + rows.m * 131072)` matches `block_ids = reinterpret_cast<uint32_t*>(s.score + M * 131072)` and `s.score` allocation `C * (ctx_rows + 16896)` floats (`vj_m5n_engine.cpp:991`).
- `__umul24` bounds in `vj_m5n_packed_score.hip:41`:
  - Normal `M5N_FAST_ARENA`: `lane_stride() == 524288`, max `r.lane * rows.lane_rows + pos = 2 * 524288 + 1048575 = 2097151 < 2^24`; `* 68 = 142606268 < 2^32`.
  - `shared_view`: `lane_stride() == 1048576`, max `3 * 1048576 + 1048575 = 4194303 < 2^24`; `* 68 = 285212604 < 2^32`.
- Result: No P0/P1 defects.

### 2. Shape selection (`fold_down`, `wide8`, `collapse_ep`)
- **Checked**: [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L342), [L684-L688](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L684-L688), [L1846-L1935](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L1846-L1935), [build_engine.sh](file:///srv/dev/projects/m5n-fast/tools/m5n/build_engine.sh#L171-L179), [compact_abi.txt](file:///srv/dev/projects/m5n-fast/tools/m5n/compact_abi.txt#L18-L20).
- `low_options` default changed `3522 -> 3523` (enables bit 1).
- Array bounds match loaders and dispatch guards:
  - `wide8[13]`: loaded and accessed for `m` in `2..12`.
  - `fold_down[10]`: loaded and accessed for `m` in `{2, 3, 4, 9}`.
  - `collapse_ep`: single kernel, `a.nseg == 1`, `g.rows` in `{4096, 1344, 1376}` (all multiples of 32), `up && splits == 8 && m in [2, 12]`.
- `fold_down` dispatch (`vj_m5n_engine.cpp:1871-1875`): requires `splits==4 && ((m>=2 && m<=4) || m==9) && a.nseg==1 && !a.gate_wgs && !a.router_wgs && !up && g.rows==3072 && g.y_stride==3072 && g.cols==512 && g.xd`. Launches `grid=96, block=256, lds=1024*((m+1)/2)`. Matches `96 * 32 == 3072`.
- `wide8` dispatch (`vj_m5n_engine.cpp:1879-1897`):
  - `gdp`: `a.gate_wgs && !a.router_wgs && !(a.gdp.nh%2)`. Since `a.gate_wgs = a.gdp.nh * ((m+3)/4)`, `a.gate_wgs` is positive and even, so `a.gate_wgs /= 2` is exact and both halves of the 512-thread group execute equal-length `t` loops (matching `__syncthreads()` inside `gate_logits_stage`).
  - `route`: `a.router_wgs && !a.gate_wgs && m<=10 && a.router.rows==512`. `t0.a.router_wgs` is set solely at line 2397 to `(kExpertCount+3)/4 = 128`, multiplied by `(m+7)/8` at line 1847 (`128` for `m=2..8`, `256` for `m=9..10`), then halved to `64` (`m=2..8`) or `128` (`m=9..10`). Inside `once_strip8`, `first = (b>>6)*8` covers rows `0..511` for tokens `0..7` (`b=0..63`) and `8..m-1` (`b=64..127`).
  - `mlp`: `!a.gate_wgs && !a.router_wgs && m<=7 && up && g.rows==4096`. Launches `s.ep` with `(g.rows+255)/256, m` after `wide8[m]`.
  - All segments verified `seg.cols==3072 && !seg.xd && seg.rows && !(seg.rows%64)`. Dynamic LDS `std::max(8192u, 2048u*m)` covers both `router8` (`8 * 64 * sizeof(float4) = 8192` bytes) and `seg` (`m * 512 * 4 = 2048 * m` bytes).
- `collapse_ep` dispatch (`vj_m5n_engine.cpp:1924-1931`): `finish = t.a` preserves original `y_q_cols` (`4096`, `1600`, or `1632`, all multiples of 32) and `y_xd`, passes partial buffer `s.tmp` via `finish.seg[1].y` (safe since `kFastSetMaxSegs == 5` and `a.nseg == 1`). Reduction tree `(v[0]+v[4]+v[2]+v[6]) + (v[1]+v[5]+v[3]+v[7])` matches `collapse` with `SPLIT_K=8` in [vj_m5n_strip.hip](file:///srv/dev/projects/m5n-fast/ops/kernels/m5n/vj_m5n_strip.hip#L204-L219).
- ABI map entries (`once_strip8=640`, `fold_down=640`, `collapse_ep=640`) match `GemvSetFastKA` (`640` bytes).
- Result: No P0/P1 defects.

### 3. Lane and coefficient bounds
- **`vj_m5n_fold_down.hip`**:
  - `k = 512, nb = 16, chunk = 4`; wave `w` processes `u = w*4 .. (w+1)*4 - 1`.
  - `qs` SRD size `3072 * 512`, `ds` SRD size `3072 * 32 = 98304`; max scale offset `3040*32 + 64*15 + 62 = 98302 < 98304`.
  - K-major 32-row block layout matches `tile2d` (`vj_m5n_strip.hip:135-145`): `lane=0..31` loads `lo`, `lane=32..63` loads `hi`, `__shfl_xor(pack, 32)` swaps halves.
  - Row index `r = (2*j+1<M) ? 2*j+hi : 2*j` stays in `[0, M-1]`. For odd `M` (`3, 9`), the duplicated `hi=1` lane is stored to `L[j*256+tid]` and ignored during reduction (`r = 2*(j+w)+hi < M`).
  - Reduction reads `L + (j+w)*256 + lane` with offsets `{0, 64, 128, 192}`; max index for `M=9` (`R=5, LDS=5120B=1280 floats`) is `4*256 + 31 + 192 = 1247 < 1280`. For `M=2, 4` (`hi=1`), max offset is `63 + 192 = 255 < 256` per `R` plane.
- **`vj_m5n_wide8.hip`**:
  - `gate` branch: `ab = L + side*32u`, `gs = ab + 4` (`L[0..19]` for `side=0`, `L[32..51]` for `side=1`); disjoint and well within `8192` bytes. `tv = tid & 255u` writes `gate.rec[(t*gate.nh+h)*4u+tv]` for `tv < 4`, matching `gate_rows_wg` (`vj_m5n_gdp_stage.hiph:142`).
  - `router8`: `sw` size `512 * 3072 * 2 = 3145728`; max offset `(511*3072 + 2*1024 + 3*256)*2 + 504 = 3145720 < 3145728`. `X` load `i < (m << 6)` with `m <= 8` fits `8192` bytes. Pointer advances `r.x += first*3072u`, `r.y += first*512u` use `const float*` / `float*` units matching `FmvKA`. Output guarded by `in && lane < m`.
  - `seg` branch: `K=3072`, inline-scale row stride `3456 = 3072 + 96*4` (16-byte aligned). Weight SRD offsets match `tile2d` inline path (`vj_m5n_strip.hip:64-73`). Loop `u = w*12 .. (w+1)*12 - 1` covers all 96 Q8 blocks; for `M <= 8`, step 2 divides 12 evenly.
- **`vj_m5n_collapse_ep.hip`**:
  - `n = blockIdx.x*256 + threadIdx.x`, guarded by `if (n >= g.rows) return;`. Since `g.rows` is 4096, 1344, or 1376 (all multiples of 32), every warp half in `store_q8_lane` executes with all 32 lanes active (no partial Q8 block).
  - SRD size `32u * stride` (`stride = g.rows * a->m`) covers 8 FP32 partial planes (`8 * 4 * stride`).
- Result: No P0/P1 defects.

### 4. Multi-session draft reuse
- **Checked**: [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L451-L465), [L921-L928](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L921-L928), [L1298-L1303](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L1298-L1303), [L2353-L2362](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L2353-L2362), [L2539-L2606](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L2539-L2606), [L3826-L3828](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L3826-L3828).
- The Path B diff against `9e386d40` does not modify `reuse_previous`, `prior_indices`, `prior_rows`, `draft_copy`, `s.mtp`, or `s.sel`.
- None of the three new kernels (`fold_down`, `wide8`, `collapse_ep`) hold or reuse cross-call/cross-session state.
- `coarse_scan` (and its `regroup` branch) is never entered on the draft block (`select = !draft && !gdp && n > topk` at line 2355).
- Result: No P0/P1 defects.

### 5. Thermal policy
- **Checked**: [m5n_heat.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_heat.hpp#L101-L115), [test_m5n_heat.cpp](file:///srv/dev/projects/m5n-fast/tests/test_m5n_heat.cpp#L51-L58), [early-vrmem](file:///srv/dev/projects/m5n-fast/tools/m5n/fast_ops/early-vrmem#L1-L16), `/etc/workstation/llm-thermal.conf`.
- `m5n_heat.hpp:112-113` tightens VrMem1 soft pause from `>= 124` to `>= 122` and resume from `<= 120` to `<= 116`; unreadable/stale/non-positive readings still set `hot_ = true`. Junction (`88`/`78`) and HBM (`71`/`64`) policy checks are unchanged and match `/etc/workstation/llm-thermal.conf`.
- `test_m5n_heat.cpp:53-57` updates unit assertions to match `122` pause, `117` hysteresis, `116` resume, stale-read hot, and fresh `116` resume.
- `early-vrmem:6` tightens the hard range check from `0 < val < 128` to `0 < val < 126`.
- Result: No P0/P1 defects.

### 6. `B/path-b/check.py` identity comparison
- **Checked**: [check.py](file:///srv/dev-bulk/builds/m5n/fast/path-b/check.py#L85-L134), [pre-canonical.py](file:///srv/dev-bulk/builds/m5n/fast/path-b/pre-canonical.py#L121-L130), [teacher_gate.py](file:///srv/dev/projects/m5n-fast/tools/m5n/teacher_gate.py#L14-L27).
- Diff vs `pre-canonical.py` changes raw file-hash equality to canonical `(lane, step)`-ordered `uint32` bitwise equality using `trace(ref, 4)` and `trace(new, 4)`.
- `teacher_gate.trace(path, 4)` enforces exact file size `640 * (8 + 4 * 262144)` bytes, `lanes in [0, 3]`, `steps in [0, 159]`, and `np.array_equal(np.sort(160 * lanes + steps), np.arange(640))`. Therefore `order = keys.argsort()` and `idx = keys.argsort()` form a unique bijection onto canonical position `0..639`, and `zip(order, idx)` compares identical `(lane, step)` rows.
- `np.isfinite(scores[i]).all() and np.array_equal(scores[i].view(np.uint32), other[j].view(np.uint32))` guarantees exact FP32 bit equality (including `-0.0` vs `+0.0`) and finiteness of both `scores[i]` and `other[j]`.
- Result: No P0/P1 defects.

## P2 / Non-Blocking Observations
1. **Minor threshold inconsistency (`early-vrmem:11` vs `m5n_heat.hpp:113`)**: `early-vrmem` allows starting at `v <= 118`, which sits inside `HeatGuard`'s `117..121` hysteresis band (resume is `<= 116`). Both remain below the `122` pause and `126` range limit.
2. **Weak phrase check in `selection.json` for `fold2..9` (`check.py:94-98`, `selection.json`)**: `selection.json` checks substring `"M=2 N=256 K=512 R="` / `"M=2 N=3072 K=512 R="` without requiring `"exact"`, though the underlying logs (`fold/ledger/*.log`, `results/pbfold*.log`) contain `CPU/stock/fold+guards exact`.
3. **Untracked self-referential symlink in `P`**: `/srv/dev/projects/m5n-fast/ops/ops -> /srv/dev/projects/m5n-fast/ops` (Dec 28, pre-existing outside the `9e386d40` diff).

## Verification Performed (read-only / CPU-only)
- `git -C /srv/dev/projects/m5n-fast status --short --branch` and `git diff -U5 9e386d40`
- Full read of `vj_m5n_collapse_ep.hip`, `vj_m5n_fold_down.hip`, `vj_m5n_wide8.hip`, `vj_m5n_packed_score.hip`, `m5n_heat.hpp`, `test_m5n_heat.cpp`, `early-vrmem`, `teacher_gate.py`, `B/path-b/check.py`, `B/path-b/pre-canonical.py`, `m5n_arena.hpp`, and relevant sections of `vj_m5n_engine.cpp`, `vj_m5n_strip.hip`, `vj_m5n_reg.hip`, `vj_m5n_gdp_stage.hiph`, `vj_m5n_gemv_m_body.hiph`.
- Checked existing evidence logs (no recompiles or GPU runs): `path-b/heat-test.log` (`m5n heat: PASS`), `path-b/score/cpufull.log` (`CPU_SMOKE PASS`), `path-b/score/packed-strict.log` (`PASS(<=40 6-wave)`), `path-b/score/iron.log` (`1 of 1`), `path-b/canonical.log` (`640 of 640` ordered logits byte equal across widths 1, 4, 8, 12, i8-m8), `path-b/fold/ledger/*.log`, `path-b/results/{pbfold,wnatB,cepNative}*.log` (0 `FAIL`/`ERROR` matches).
- No performance claims are made.

VERDICT: PASS
