# w87 — DS4.1 MTP parity (Bug 1) and DEPTH_GOV k=0 (Bug 2)

Offline: CPU, compilers and python only. No `/dev/kfd`, no `gpuq`, and the live repo `/srv/dev-bulk/vj-ds41-swarm/repo` (HEAD `57fc767`) was only read.
Citations are `file:line` in the HEAD copy `src_head/` unless they say `fix/`.

Deliverables in this directory:

| File | Contents |
|---|---|
| `lane.patch` | Bug 2 fix plus CPU tests. Passes `git -C …/repo apply --check` (APPLY_CHECK_OK). |
| `part1_prefix_namespace.patch` | Optional Bug 1 Part 1 hardening. Separate from `lane.patch`; also passes `apply --check`. |
| `fix/` | HEAD plus `lane.patch` (git repo; `git -C fix diff`). |
| `build_fix/` | CPU build of `fix/`. |
| `build_base/` | CPU build of the pristine HEAD (baseline). |
| `tests_base.log`, `tests_fix.log` | ctest output for the baseline and the fix. |

---

## Bug 1 Part 1: why `P_REPEAT_64` went `b90d4da5` → `ad076d4e`, and why turning the 4 flags off "fixed" it

**Root cause: the persistent prefix-cache (12G/NVMe spill) namespace does not include the verify/prefill batch width.**

- `vm_engine.cpp:16076-16106` hashes these into the namespace:
  - plan launches (kernel, layer, tag, attrs);
  - weights;
  - `{context_capacity, ranks, ctx}` (`mix(geo…)`);
  - the Engram tables;
  - `VEGAJET_PREFIX_CACHE_BUILD_TAG`.
- It does **not** hash `batch_M`, `ds41_prefill_max_M` or the prefill mode.
- The prompt prefill chunks with `max_m = batch_M` (`vm_engine.cpp:25976-25995`). So the KV/anchor that a `VERIFY=12` process captures comes from M=12 prefill chunks, and its numerics differ from M=6 chunks.
- `VEGAJET_PREFIX_CACHE_BUILD_TAG = ${VJ_GIT_COMMIT}` (`CMakeLists.txt:1734`) is the commit hash. It ignores a dirty tree, so every uncommitted lane build on `df41fc7` shares one namespace.

Timeline:

1. **w86 full zero-flag run (10:46–10:50Z).** It ran with the old `VERIFY=12` default and `DEPTH_GOV=1`, and missed on P_REPEAT.
   - It captured the 128-token anchor from an M=12 prefill: `a_1d0d…`, `a_49ef…` and `a_a154…` in `$MNT/ai-active/vj-cache/prefix_cert_w86/051cf191895b9a11/`, mtime 11:50 local = 10:50Z.
   - On the repeat request it then hit that anchor (128 tokens).
2. **golden, golden2 and MRI (VERIFY=6).** All three loaded the same namespace `051cf191895b9a11` ("12 records") and restored that M=12 anchor through `prefix_cache_restore_prompt` (`vm_engine.cpp:25938`) and `resume_after_restore`.
   - Result: `ad076d4e`.
   - `ad076d4e` is exactly the P_REPEAT hash of a fresh VERIFY=12 process (fa run 03:05Z, no hit). The handoff's own "M=12 gives b90d4da5→ad076d4e" says the same.
3. **The "4 flags off" run.** `PREFIX_CACHE=0` disables the restore, so prefill is fresh at M=6 → `b90d4da5`.
   - `ENGRAM_WARM`, `AR_OPT` and `MARKOV_CONF` are irrelevant to this hash.
   - laneD (04:20) also gave `b90d4da5` because its restore failed (the 65536 bug) and fell back to a fresh prefill.
4. **The `nvme_restart` test was not a real restart test.** It set `VEGAJET_PREFIX_CACHE_DIR`, but the code reads `VJ_PREFIX_CACHE_DIR` (`vm_engine.cpp:16074`) / `VEGAJET_PREFIX_CACHE_SPILL`. It reloaded 0 records.

**Fix (optional, separate patch):** `part1_prefix_namespace.patch` adds `{batch_M, ds41_prefill_max_M, ds41_prefill}` to the namespace mix after `mix(geo…)`.
- Effect: VERIFY=6 and VERIFY=12 anchors can no longer alias.
- It has not been compile-tested. It changes the namespace hash, so existing spill directories become cold, which is intended.
- Ops action needed whether or not the patch lands: delete `prefix_cert_w86/051cf191895b9a11/` (or the whole cert spill root) before the next golden run.

## Bug 1 Part 2: the `P_RAW`/`P_CODE` shift with all flags off (`bfe0ec3d`→`7b6a17f2`, `43986aab`→`72189488`)

**Not explained by any code delta. The evidence points to a runtime/hardware state change.**

Audit of every line since 04:20:
- Blob proof: HEAD = laneB code + w85 + w86 (`recon/` = HEAD minus w86 minus w85).
- w86 core changes are no-ops for these envs:
  - The `ds41_defaults` "0" defaults for TILE_FUSE, MACRO_FUSED and LAUNCH_COLLAPSE are read as `=="1"` opt-ins, so "0" is the same as unset.
  - The `ds41_fast_prefill_on` alias is a no-op.
  - `vj_prefill_gemm_q8` is used only under FAST_PREFILL.
- w85 StepUploads produce equivalent uploads at M≤6.
- HSACO ISA (`isa/`) is identical except for `prefill_gemm_q8`, which is unused here.

Ruled out:
- `SPEC_PROFILE`: the MRI run failed even with it set.
- Engram reads on ntfs3: `tools/odirect_vs_buffered.py` compared O_DIRECT vs buffered reads in 3000 checks with 0 mismatches.
- Persistent tuning caches: none exist.
- The reboot alone: post-reboot cert `task-2555` (09:52Z) still gave the old TURN_A `5e83ae98`.

What the evidence does show: the split falls between the w85 and w86 runs within one boot, after the 04:53 card crash. Note that `5e83ae98` may only be self-consistent inside one regime.

Recommended live A/B (coordinator, GPU):
1. Build `HEAD - w86` (`git apply -R` of the w86 lane.patch) into a separate GPU build dir.
2. Run laneD's exact env plus PROMPT_A on both binaries back-to-back in the same boot.
3. Collect RAS/ECC counters and sclk/mclk for each card.

If both binaries give the new hashes, the cause is the device, not code.

Side finding: at M=12 the BF16 DSpark seed is 122880 B (> 64 tiles). Before w85 it was truncated, which very likely explains the old M=12 step-0 divergence.

---

## Bug 2: `VJ_DS41_DEPTH_GOV=1` (k=0 raw fallback) shifts parity at M=6

### Root cause

A k=0 cycle runs `step(r, next, pos++, …)` (`vm_engine.cpp:27602`; `fix/` 27679) **on the DSpark+verify TokenPlan**. `step()` → `run_token_program` (`vm_engine.cpp:16610-16617`, DSpark branch at 17166) filters that plan to its **scalar TargetSeed program**. This is a third numeric path:

| Path | When it runs |
|---|---|
| (a) RAW_SOL_V2 / raw_mega / raw_650 / raw_idx_fuse scalar path ("Raw M=1") | Lowered only when `scalar = !t.dspark && !verify` (`vm_lower_ds41.cpp:419-426`), so never inside a DSpark/verify plan. RawReplay is also off for DSpark plans: `raw_ds41 = … && !dspark` (`vm_engine.cpp:16651`). |
| (b) Batched verify kernels | Every k>0 cycle and every DEPTH_GOV=0 cycle, via `step_batch` → `prefill_chunk` (micro/idx_batch/batch_attn), committed by `commit_seed` (`vm_engine.cpp:18209-18212`). |
| (c) The verify plan's scalar TargetSeed `step()` | Under DEPTH_GOV=0, once per request (the last prompt token). Under DEPTH_GOV=1, on **every** k=0 cycle. |

(c) has its own reduction schedule, so its argmax can differ from (b) row 0 on identical state.

Evidence:
- **Live VJ_DS41_VERIFY_SHADOW (task-1829):** same state, token and position gave a different argmax on the two paths.
  - `pos=87 row=0 input=7104 batch=734 scalar=16`
  - P_CODE: `pos=86 row=3 batch=69 scalar=67278`
- **fa run (task-2354, DEPTH_GOV=1):** `verify_n=0`, i.e. pure k=0 with no verify, undo, window or commit interplay. It still diverged (`913c7721`, looping text). The divergence therefore lives in the k=0 kernel path, not in host bookkeeping.
- **Host state audit** (also exercised by the new CPU test) is consistent across modes:
  - `pos`;
  - the KV circular ring (`undo_rows`);
  - Engram history (position-addressed `HashPlanner::plan`);
  - `dspark_window` (`commit_seed` vs `step()`'s seed at 16614-16616);
  - `cascade.commit`.
- DEPTH_GOV=1 also skips P_MIN truncation (`if (!depth_gov_on && dspark_conf.p_min > 0)`, `vm_engine.cpp:26810`). This changes K but not the committed tokens, because verify is lossless.
- The legacy k=0's speed (~16 ms/step, 62–82 tok/s; 93 tok/s with Astra's RawReplay) came precisely from running the non-bit-exact scalar program.

### Fix (`lane.patch`)

A k=0 cycle on a DS41 verify plan now commits **row 0 of an M=2 batched verify**, not a scalar `step()`.

`VmEngine::depth_gov_zero_step` (`fix/core/vm_engine.cpp:18153`) calls `step_batch(r, next, {guess}, pos)`. The one draft slot carries a free guess:
- the probe's top-1 (`dd[0]`), when a forced/explicit probe chose k=0; otherwise
- the suffix-trie continuation (`sc_step.draft.front()`); otherwise
- `root`.

An accepted guess is the target's own argmax, so it is lossless and a free extra token. Row 0 is computed by exactly the kernels, ring undo and `commit_seed` DSpark-window update of every k>0 / DEPTH_GOV=0 cycle. So the transitions verify→verify and verify→proposal are the same ones DEPTH_GOV=0 already exercises.

Changes:

| Where | What |
|---|---|
| `fix/core/vm_engine.cpp:18145` | `depth_gov_verify_row_ok`: eligible iff `ds41_verify && hy4_hybrid && batch_eligible && batch_M>=2 && hybrid_verify_rows∈{0,≥2} && pos+1 < context_capacity` and `VJ_DS41_DEPTH_GOV_RAW_STEP` is unset. |
| `fix/core/vm_engine.cpp:27054-27103` | At `depth_gov_after_verify:`, the k=0 block. It mirrors the DSpark verify commit exactly: dfly2 tap, `pos += 1+acc`, `spec_verified/accepted`, eos/stop, `pc_emit`, `cascade.commit`, sink, max_tokens, `next = bonus`. It also calls `observe_verify(2, ms)` and `observe_cycle(true,0,…)`. |
| `fix/core/spec_cascade.{hpp,cpp}` | `DepthCostConfig::k0_verify_row`. When set, the governor prices C(0) as the online `verify_ms(2)` instead of `raw_ms`: in `cycle_cost_ms(0)`, the `choose_raw` re-probe threshold and the `choose_raw` cost/rate/table. So k=0 is chosen only when p1 < ds/ver(2). |
| Logging | The banner prints `k=0 M=2 verify row <ms>`. A summary line `k0_verify_rows=N guess_accepted=M` prints when rows ran. |
| Escape hatch | `VJ_DS41_DEPTH_GOV_RAW_STEP=1` restores the legacy scalar k=0 (fast, not bit-exact). |

Invariants:
- **DEPTH_GOV=0 is byte-identical.** Every new statement is reachable only when `depth_gov_raw` is true (it is set only when `depth_gov_on`), or behind `depth_gov_cfg.enabled` (`k0_verify_row` stays false). The banner and summary print only when `depth_gov_on`. The governor with `k0_verify_row=false` returns the identical `raw_ms` values.
- **Remaining non-bit-exact corner:** when `pos+1 == context_capacity` (no room for an M=2 row), k=0 falls back to the legacy `step()`. This is at most the final token of a context-filling request.

### Tradeoff (ms/tok) and RawReplay

| k=0 implementation | cost / cycle | tokens / cycle | parity |
|---|---|---|---|
| legacy scalar TargetSeed `step()` | ~10.7–16 ms (62–82 tok/s) | 1 | **not** bit-exact |
| legacy + Astra RawReplay | ~10.7 ms (≈93 tok/s) | 1 | **not** bit-exact (scalar numerics) |
| **fix: M=2 verify row** | ver(2): seed ≈14.6 ms, live est. ~18 ms | 1 + P(guess accepted) | bit-exact with DEPTH_GOV=0 |
| DEPTH_GOV=0 k≥2 verify (reference) | ver(3..6)+ds ≈ 22.5–28 ms | 1 + acc | reference |

- The fix saves the DSpark launch (~2.7–3 ms) and uses the narrowest verify (M=2 instead of M=3..6). The governor now uses the true C(0), so it picks k=0 less often than before; that is the honest cost.
- RawReplay for DSpark target steps **stays disabled**, as in HEAD (`!dspark` at `vm_engine.cpp:16651`). Replaying the raw SOL program inside a verify plan reproduces path (a)/(c), not (b), so it cannot be parity-safe against DEPTH_GOV=0.
- Raw M=1 (VERIFY=0) remains its own numeric regime. It is bit-exact with DEPTH_GOV=0 only on the CPU mock, where scalar and batch arithmetic coincide. On the GPU the k=0 path now matches DEPTH_GOV=0, which is what the parity gate requires.

### Live validation to run (coordinator)

1. Hashes for P_RAW, PROMPT_A and PROMPT_B with `VJ_DS41_DEPTH_GOV=1` vs `=0` (VERIFY=6). Expect them identical.
2. Expect `[vegajet] depth_gov: k0_verify_rows=…` in stderr.
3. Optionally, `VJ_DS41_DEPTH_GOV_RAW_STEP=1` should reproduce `40a3fac8`, confirming the root cause.
4. Compare tok/s against DEPTH_GOV=0.

---

## CPU tests

Build: `cmake -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release` with the ccache launcher, built by `nice -n 15 ninja -j2` in `build_base/` (pristine HEAD) and `build_fix/` (`fix/`).

Targeted ctest set: `-R '^(test_ds41_verify_vs_m1_parity|test_ds41_dspark_.*|test_prefix_cache_12g|test_spec_cascade|test_spec_replay|test_ds41_defaults)$'`, 21 tests. Logs: `tests_base.log`, `tests_fix.log`.

| Test | baseline HEAD | fix |
|---|---|---|
| test_ds41_verify_vs_m1_parity | pass | pass, plus the new DEPTH_GOV k=0 block (below) |
| test_spec_cascade | pass (2693 checks) | pass (2699 checks, +6 `k0_verify_row` governor checks) |
| test_ds41_dspark_{lowering,batch,e2e,ultra_v2_cpu,ultra_v3_cpu,ultra_v2_bind,ultra_v3_bind,markov_conf,shard_v3,shortlist_e2e,dloop_cpu,mri_mock,weight_upload,fast_draft,lean_q2,cascade} (16) | pass | pass |
| test_prefix_cache_12g | pass | pass |
| test_ds41_defaults | pass | pass |
| test_spec_replay | **FAIL (pre-existing)** | **FAIL (same)** |
| **Total** | 20/21 | 20/21 |

`test_spec_replay` fails identically on pristine HEAD: `CHECK FAILED tests/test_spec_replay.cpp:520: vs && std::strcmp(vs, "12") == 0`. The test still expects the old `VJ_DS41_VERIFY` default "12", but the serve default is now 6 (manual 10:50Z change). This is unrelated to this lane and deliberately left unfixed.

New Bug 2 test, in `fix/tests/test_ds41_verify_vs_m1_parity.cpp`. It drives generate()'s commit rule (`pos += 1+acc`, `next = bonus`) over a mixed schedule of verify (K=2..5, with rejections at various draft indices) and k=0 cycles. It runs the schedule in 4 modes from identical state:
- DEPTH_GOV=0 (verify only);
- fixed k=0 (`depth_gov_zero_step`);
- legacy k=0 (scalar `step()`);
- Raw M=1 (a scalar step chain).

Output:

```
DEPTH_GOV k=0: 5 M=2 verify rows, 0 scalar submissions, 14/14 tokens == DEPTH_GOV=0 == Raw M=1; scalar!=batch numerics: legacy k=0 diverges, verify-row k=0 bit-exact
```

What it checks:
- **All 4 modes commit the same 14 tokens.** After every run it also checks the KV ring rows, the Engram history at every committed position, and the DSpark window (`ready(pos)`, `predicted == next`).
- **The fixed k=0 never submits a scalar program.** That is 0 `submit_token` calls, against more than 0 for legacy.
- **The live VERIFY_SHADOW finding is modelled.** The mock's `corrupt_scalar_only` makes scalar argmax ≠ batch argmax. Under it, DEPTH_GOV=0 and the fixed k=0 stay equal to the reference, while legacy k=0 and Raw M=1 diverge. This reproduces Bug 2 and shows the fix removes it.
- **The escape hatch and context-end eligibility work.** `VJ_DS41_DEPTH_GOV_RAW_STEP=1` disables the verify row, and eligibility is false at `context_capacity()-1`.

New governor checks, in `fix/tests/test_spec_cascade.cpp`:
- With `k0_verify_row=false`, C(0) = `raw_ms`, unchanged from HEAD.
- With `k0_verify_row=true`:
  - C(0) = `verify_ms(2)` and follows the online EMA;
  - k=0 is chosen iff p1 < ds/ver(2);
  - `choose_raw()` costs `verify_ms(2)`.

Part 1 patch: `part1_prefix_namespace.patch` applied to a copy of HEAD (`p1chk/`) passes `-fsyntax-only` with the exact `vm_engine.cpp` compile line (rc=0; only the pre-existing `depth_gov_probe_cycle` unused warning). `git apply --check` gives P1_APPLY_CHECK_OK.

`lane.patch`: 6 files, +216/-9. `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check lane.patch` gives LANE_APPLY_CHECK_OK. The repo was left at HEAD `57fc767` with a clean worktree.
