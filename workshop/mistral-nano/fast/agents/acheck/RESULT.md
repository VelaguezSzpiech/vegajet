# Track 3 Concise Static Audit (`acheck`)

**Mode:** Read-only offline static analysis (`VJ_ALLOW_GPU=0`, no builds, no GPU).  
**Scope:** Uncommitted Track 3 changes in `/srv/dev/projects/m5n-fast` (`git diff`, `ops/kernels/m5n/vj_m5n_concise*`, `tools/m5n/m5n_concise*`, `tests/test_m5n_concise.cpp`) plus evidence in `/srv/dev-bulk/builds/m5n/fast/path-a/bench/`.  
**Verdict:** **CONDITIONAL PASS** — **0 P0, 4 P1, 4 P2.** No P0 correctness, rollback, masking, ABI, raw/draft parity, or profile-bleed blockers found in the kernels or engine decode path. Fix or avoid the P1 benchmark/lifecycle items before relying on `ANSWER` TTA, `shared_view` `answer`, offline cohorts >10 requests, or `--serve` lease refusals.

## Findings

### P0
None.

### P1
1. **`ANSWER` timing silently drops decode tokens when no raw key matches** — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4427-L4439), [m5n_fast_bench.inc](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_bench.inc#L212-L218)  
   `observe(i, out[t])` is gated by `if (!in && (e.check_raw || e.save_raw))`. If an `m > 0` arm runs without a prior matching `m == 0` arm in `greedy`, both flags are `false`, so `observe` only sees `first` from `prefill`; any request starting with `<think>` (`34`) prints `ANSWER i 0.000000`.  
   *Fix:* Call `observe` whenever `!in` (or unconditionally under `M5N_FAST_BENCH && M5N_CONCISE`), independent of `check_raw || save_raw`.

2. **Fixed `std::array<..., 10>` indexed by request index `i` can crash offline runs >10 requests** — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4273-L4278), [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4522)  
   `visible_ms.at(i)` and `thought_open.at(i)` are sized to `10` (lane count) but indexed by request index `i` (unbounded for queued offline `--prompts` runs). `fast_bench` uses `c <= 4`, so it is safe there, but `!in` runs with >10 requests throw `std::out_of_range`.  
   *Fix:* Use `std::vector` sized to `reqs.size()` (or index by `lane` and clear on `result`).

3. **Lease refusal (`first == -2`) leaks `thoughts.enabled` bit on an empty lane** — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4367-L4370), [m5n_lane_sched.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_lane_sched.hpp#L156), [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L3809-L3811)  
   `e.thoughts.start(lane, reqs[i].ids.size(), reqs[i].concise)` runs before `e.prefill_lane(...)`. When `prefill_lane` returns `-2` (lease refused), `LanePool::fill()` clears `l = Lane{}` without calling `result()`. The bit stays set in `thoughts.enabled`, disabling `ahead` record-ahead for all other lanes and running `thoughts.scan` until that lane is reused.  
   *Fix:* Call `e.thoughts.start(lane, 0, 0)` when `first == -2` (or move `start` after successful lease acceptance).

4. **`op == "answer"` rejected on 1M `shared_view`** — [m5n_fast_bench.inc](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_bench.inc#L149-L151)  
   The `shared_view` allowlist admits `decode`, `recall`, `verify`, `tags`, `drafttime`, but not `answer`, so 1M shared-view Concise TTA dies with `"unsupported operation for shared view"`.  
   *Fix:* Add `op != "answer"` to the allowlist (if supported for the benchmark matrix).

### P2
1. **`cohort_start` / `--draft-test` hygiene** — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4272), [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4500-L4512)  
   `cohort_start` is captured before the `!kResident` warmup prefill and before the `--draft-test` raw pre-pass; `--draft-test` does not reset `visible_ms`/`thought_open` before the speculative run. Also `visible_ms == 0` is ambiguous between EOS-only, unclosed `<think>`, and P1 #1.

2. **`parse_serve` accepts scientific notation and float-rounded `1.00000001`** — [m5n_serve.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_serve.hpp#L113-L122)  
   Despite the `"decimal JSON"` comment, `"0.5e-2"` passes the prefix check and is accepted by `std::from_chars`; values slightly above `1` that round to `1.0f` also pass `q.concise <= 1`.

3. **Benchmark `greedy` key uses `std::to_string(strength)`** — [m5n_fast_bench.inc](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_bench.inc#L194-L196)  
   Truncates `float` to 6 decimal digits (e.g. `0.0f` and `1e-7f` collide). `verify` `lowrank` ([m5n_fast_bench.inc](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_bench.inc#L307-L309)) also ignores `protected_lanes` (all lanes receive `strength`).

4. **Assistant prefill ending with unclosed `<think>` stays inactive** — [m5n_concise.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_concise.hpp#L102-L110)  
   `State::start` initializes `c.history` to `{0}` unconditionally, so prompt tokens (including an unclosed trailing `34`) never open the Concise state until a generated `34` is fed. Note also local `bool enabled = false;` shadows member `unsigned enabled = 0;` at [m5n_concise.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_concise.hpp#L115).

## Verified Invariants (Clean)
- **Kernel parity & gate:** `B/path-a/bench/neon.hip` is byte-identical to `P/ops/kernels/m5n/vj_m5n_concise.hip` (`diff` rc=0). `neon.gate`, `ship.gate`, and `checkco-neon2.log` report 3/3 strict gate PASS (`VGPR 19/20/24 <= 40`, `0` spills, `0` LDS, `0` FLAT, `0` MUL32, `0` BFE64, `.text` 3616 B, terminal drain OK). Diagnostic audit flags only (`low_a` `x4/wait=2.40`, `low_b` `x4/wait=0.90`).
- **ABI & launch geometry:** `sizeof(LowA) == 48`, `sizeof(LowB) == 160` match `compact_abi.txt` (`vj_m5n_low_a=48`, `vj_m5n_low_b=160`, `vj_m5n_low_head=160`) and `B/path-a/bench/abi`.
  - `low_a`: grid `(rank, M, 1)`, block `256`, dynamic LDS `16` B (`4 * sizeof(float)`), `rank` ∈ `{32, 64}`, `M` ∈ `[1, 30]`, `barrier=true`. Coverage exact for `n` ∈ `{1024, 1344, 1376, 3072}`.
  - `low_b`: grid `(192, M, 1)`, block `64`, LDS `0`, `192 * 16 = 3072`, `barrier=true`. In-place `base == out` safe (each lane reads `base4[lane]` before writing `out4[lane]`). Inactive rows (`scale[t] == 0`) do not write when `base == out`.
  - `low_head`: grid `(48, M, 1)`, block `64`, LDS `0`, `48 * 64 = 3072`, `barrier=true`. Writes inline Q8 (`3456` B/row = `kQ8Row`), matching `store_q8` in `vj_m5n_mix.hiph` and inline-scale `vj_m5n_strip.hip` (`M5N_INLINE_SCALES`). Inactive rows return immediately, preserving original Q8 bytes.
- **Layer map & FP32 producer writes:** `core/m5n_model.hpp` `kFfns[32..39] = "EEE.EEDD"` matches `m5n_concise.hpp` (`j=3` skipped, `j<6` shared MoE, `j=6,7` dense, `j=8` head). `s.hid2` is written in FP32 with stride `b.up.rows + kLatShare` across `latent_i8`, `latent_row`, `collapse_ep`, `ep`, `strip`, `wide8`, `open_strip`, `solo`; `s.h2` is written in FP32 by `write_mix_wg` and `row8::write`. Note: `residual_ffn` relies on `merged()` (true for all `lanes` paths; `record_rows` dies otherwise for `M > 1`).
- **Rollback & replay:** `State::scan` rewinds `c.history.resize(i + 1)` on any position ≤ cursor and throws `std::logic_error` on gap or unsigned underflow (`pos < origin`). `verify_spec` second pass after GDP ring overwrite and `SAME_WIDTH` replay both rewind cleanly; rejected suffix tokens (including `34`, `35`, `2`, or dummy `1`) cannot affect the committed prefix or subsequent steps.
- **Raw/draft parity & no profile bleed:** `record_argmax` reads `head_in(s)` (`s.hb[cur]` / `s.h`) as `a.base` and writes to `xq[k]` (`s.headq`/`s.hq`) when `fast == true` or `s.concise.head` when `fast == false`, leaving `s.hb[cur]` intact for MTP drafting and `append_lanes`. `thoughts.active` is cleared immediately after `record_rows`, `forward()` dies if `thoughts.active` leaks out of decode, `step_rows` drops `recorded` when `gated` is true, and `ahead` record-ahead is suppressed whenever `thoughts.enabled != 0`. `M5N_CONCISE` is compiled out cleanly when `M5N_CONCISE!=1`; unmodified prompt is the only cached prefix.
- **Build wiring:** `build_engine.sh` compiles `long20_concise.co` with `max_vgpr=40` under `M5N_PACKED=1` + `M5N_CONCISE=1`, adds `-DM5N_CONCISE`, and links `-lcrypto` for SHA-256 verification of the pinned safetensors file.

## CPU / Screen Test Gaps
- `tests/test_m5n_concise.cpp` does not cover: EOS (`2`) closing an open `<think>`, `34 -> 35 -> 34` reopening within one step, `35` when already outside thought, `pos < origin` underflow, `rows.size() != tokens.size()`, `rows.size() > 30`, invalid `start()` strengths/lane index, `State::enabled` bitmask lifecycle across mixed lanes, `verify_spec` / `SAME_WIDTH` double-pass rollback, `parse_serve` edge cases (`"0.5e-2"`, float-rounded `"1.00000001"`, underflow subnormal, disabled build rejecting `concise_scale`), `Backend::observe` (`m > 0` without raw key, `reqs.size() > 10`), or engine integration (`thoughts.active` reset, `forward()` leak guard, `ahead` suppression, `low_head` inactive-row preservation).
- `B/path-a/bench/low.cpp`: simulator skips `j=1,2,4,5,7` (only `L32`, `L38`, `head` simulated); never tests `scale = 1.0f`, `M = 1` inactive, all-zero `M = 30`, all-zero `y` (`d == 0` in `low_head`), extreme/subnormal FP32 inputs, or end-to-end `low_head -> vj_m5n_strip` parity.

## Evidence Files Inspected
- `P`: `git diff`, `ops/kernels/m5n/vj_m5n_concise.hip`, `ops/kernels/m5n/vj_m5n_concise_abi.hpp`, `tools/m5n/m5n_concise.hpp`, `tools/m5n/m5n_concise.inc`, `tools/m5n/m5n_fast_bench.inc`, `tools/m5n/m5n_serve.hpp`, `tools/m5n/vj_m5n_engine.cpp`, `tools/m5n/build_engine.sh`, `tools/m5n/compact_abi.txt`, `tests/test_m5n_concise.cpp`, plus read-only checks of `m5n_fast_burst.inc`, `m5n_lane_sched.hpp`, `m5n_wide_sched.hpp`, `m5n_spec_engine.inc`, `m5n_cache_engine.inc`, `m5n_retained.inc`, `m5n_hsa.hpp`, `core/m5n_model.hpp`, `vj_m5n_mix.hiph`, `vj_m5n_strip.hip`, `vj_m5n_latent_i8.hip`, `vj_m5n_latent_row.hip`, `vj_m5n_collapse_ep.hip`, `vj_m5n_reg.hip`, `vj_m5n_row_i8_mix.hiph`.
- `B/path-a/bench/`: `low.cpp`, `neon.hip`, `abi`, `neon.gate`, `ship.gate`, `onewave.log`, `checkco.log`, `checkco-neon2.log`, `low-cpu.log`, `sim-neon-final.log`, `pre-neon.log`, `screen.sha256`.

## Verification
- Static read-only inspection only; no files under `P`, `B`, or `R` were modified, no builds executed, no GPU accessed.
- Output written solely to `/srv/dev-bulk/builds/m5n/fast/agents/acheck/RESULT.md`.
