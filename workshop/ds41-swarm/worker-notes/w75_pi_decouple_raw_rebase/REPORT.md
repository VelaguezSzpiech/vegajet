# W75 — Rebase `decouple_prefill_raw` onto the current shared-repo worktree

Strictly offline: CPU, C++ compiler/build tools and Python only. No `/dev/kfd`, no `gpuq`, no GPU
execution, and no direct modification of `/srv/dev-bulk/vj-ds41-swarm/repo`. All edits, builds, logs and
verification were performed in the private copy under
`/srv/dev-bulk/vj-ds41-swarm/w75_pi_decouple_raw_rebase/private_repo/`.

## Deliverables

- `decouple_prefill_raw_rebased.patch` — rebased 11-file patch, SHA-256
  `cf50038b569c254a1e57ee7553e31494da565f094e505ebb617760ef56e72fec`.
- `REPORT.md` — this report.
- Verification logs in this directory (`patch_apply_check.log`, `cmake_configure.log`,
  `build_final.log`, `final_test_ds41_*.log`, `final_raw_sol_plan_383.log`, `patch_stat.log`).

## 1. Baseline and rebase conflict audit

The private baseline was committed from the **current** `/srv/dev-bulk/vj-ds41-swarm/repo` working tree
(`df41fc7` plus all uncommitted/untracked `m256_prefill`, `verify_wins`, `dspark_hybrid_cascade`,
`prefix_cache_12g`, `ctx_1m_fixes`, `mtp_overlay`, and `prefill_true_batched_trunk` changes), so the final
patch is a diff against that exact tree, not against `df41fc7` alone.

The old patch had 8 rejected hunks, all in `core/vm_engine.cpp`, for two reasons:

1. **Already-present current-tree work**: the current tree already contains `ds41_k7_fused_pair`, the
   `k7_wire` flag on `emit_grouped_moe`, the `fuse_q -> k7_down` prefill branch, and the existing K7
   validation. The old patch's equivalent hunks were dropped rather than duplicated; in particular the
   duplicate `ds41_k7_fused_pair` definition inserted after `ar_owners` was removed.
2. **New `prefill_true_batched_trunk` code**: `emit_standalone` now calls `promote(...)` for batched trunk
   components, and the ring/attention interleave wraps its token loop in `if (!promote(...))`. The old
   patch's split-expansion lambdas (`emit_split_component`, `emit_split_q4_batch`) and its
   `only_token == -2` pre-pass conflicted with that block and were merged manually:
   - inserted the two split-emission lambdas before `emit_standalone`;
   - kept `promote(...)` as the first choice for a batched launch when `only_token < 0` (except `-2`);
   - made `emit_standalone(..., -2)` a no-op for launches without a split component, so non-split
     ring/attention launches are never duplicated;
   - inside the `if (!promote(...))` ring/attention fallback, emit split `-2` batch-only parts once
     before the token-major loop (used by `attn_chain`'s batched W4A4 `wq_b` part);
   - retained the old patch's split intercept in `emit_standalone` after `promote`, the skipped WO-B
     producer handling (`consume_standalone=false`), split validation, and the promoted
     `VJ_DS41_FAST_PREFILL` default.

This keeps the two mechanisms complementary on the current tree: with `VJ_DS41_BATCH_TRUNK=1`, `promote`
handles eligible batched trunk projections, while the saved split expansions still cover scalar raw
`sol_dual` / `raw_mega` / `attn_chain` / folded WO-B launches that are M=1-only in the decode plan.

## 2. Resulting behavior

- **Decode plan is unchanged**: `scalar` in `core/vm_lower_ds41.cpp` is independent of `fast_prefill`, and
  the raw scalar `TokenPlan` remains the 383-launch SOL V2 plan with `VJ_DS41_FAST_PREFILL=1`. The M=1
  `step()` / `RawReplay` path is not touched by the split metadata.
- **Prefill expansion**: `prefill_chunk_ds41` expands the scalar fused launches from setup-time captured
  bound operands:
  - `sol_dual`: per-token `vj_ds41_sol_dual[_bf16]` component with its embedded 152 B HcPreV2 args
    re-staged per token (or batched through `promote` when `VJ_DS41_BATCH_TRUNK=1` accepts it);
  - `attn_chain`: batched W4A4 `wq_b` (`emit_split_q4_batch`) once before the token-major ring/attention
    interleave plus per-token `vj_ds41_rope_ring_fused` with `ring` position-patch offset subtraction;
  - `raw_mega` + folded WO-B producer: per-token `vj_ds41_raw_wob` producer and 272 B per-token
    `vj_ds41_sol_mega` receiver with re-staged 64 B router args table and shared BAR0 epoch.
- **Promoted defaults** remain: `VJ_DS41_FAST_PREFILL` is in `apply_ds41_promoted_defaults()` (explicit
  `=0` still wins), with the old patch's small test updates for promoted defaults, raw toggles, and serve
  dry-run reporting.

## 3. Verification (offline, private copy)

| Check | Result | Evidence |
|---|---|---|
| `git apply --check decouple_prefill_raw_rebased.patch` against current `/srv/dev-bulk/vj-ds41-swarm/repo` | **PASS** (rc 0; repo untouched) | `patch_apply_check.log` |
| CPU-only CMake configure in private copy | PASS | `cmake_configure.log` |
| Build `vegajet` + `test_ds41_prefill_trunk` + `test_ds41_prefill_safety` + `test_ds41_defaults` | **PASS** (`[72/72]`) | `build_final.log` |
| `test_ds41_defaults` | **PASS** (`promoted toggles + zero-flag serve defaults PASS`) | `final_test_ds41_defaults.log` |
| `test_ds41_prefill_trunk` | **PASS** (all wide/narrow/missing/chain cases, rc 0) | `final_test_ds41_prefill_trunk.log` |
| `test_ds41_prefill_safety` | **PASS** (synthetic M=16 + tail M=5 numerical parity max diff 0, rc 0) | `final_test_ds41_prefill_safety.log` |
| Current 40L pack plan with `VJ_DS41_FAST_PREFILL=1 VJ_DS41_BATCH_TRUNK=1 VJ_DS41_PREFILL_M=256` | **PASS**: `SOL: 383 launches ... dual=40 pre=0 mega=40 down=40 chain=40`; `SOL V2 offline parity OK` | `final_raw_sol_plan_383.log` |
| 2-layer raw SOL packed-plan prefill probe with `VJ_DS41_FAST_PREFILL=1 VJ_DS41_BATCH_TRUNK=1 VJ_DS41_PREFILL_M=256` | Engine validation accepted the split metadata; `prefill_chunk_ds41` completed 843 packets over 9 submissions with no serial fallback. (The temporary probe's legacy symbol-count assertions expect non-fused `raw_wob`/`sol_mega`; the current repo's promoted `RAW_WOB_MEGA_FUSE` binds `raw_wob_mega`, so those legacy assertions fail after prefill, independently of this patch.) | `run_temp_raw_prefill_m32.log` |

## 4. Caveats

- No GPU execution or tok/s measurement was performed. The 383-launch structural invariant protects the
  scalar Raw M=1 decode plan on CPU/offline verification; live throughput was not re-measured here.
- The old patch's promoted default and test updates are retained; the patch does not modify any current
  feature's live data path.
- `test_ds41_prefill_trunk` and `test_ds41_prefill_safety` default offline invocations ran without optional
  external pack fixtures; pack-backed plan/prefill probes are logged separately above.
