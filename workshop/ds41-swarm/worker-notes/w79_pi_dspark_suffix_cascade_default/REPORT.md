# W79 — DSpark + SuffixTrie Hybrid Cascade (Adaptive SuffixGovernor), Q4 32K Compact-Head Striping Audit, and Promoted Verify Defaults

**Scope / compliance.** Strictly offline: CPU (`g++ 13.3`), CMake/Ninja, Python and shell file inspection only.
No `/dev/kfd` access, no `gpuq`, no GPU lease, and `/srv/dev-bulk/vj-ds41-swarm/repo` was never modified.
All work was staged in `/tmp/w79_repo`; every build/test below is CPU-only (`-DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-ffp-contract=off`).
The staged patch is `dspark_cascade_and_defaults.patch` (11 files, 631 insertions / 44 deletions) and passes
`git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` with **rc=0** against the live shared working tree.

---

## 1. Audit — Q4 32K Compact Head 3-Way Striping (and auto-discovery)

### 1.1 Lowering geometry (`core/vm_lower_ds41.cpp`)

- `VJ_DS41_DSPARK_FAST_DRAFT=1` (promoted default under `VJ_DS41_DSPARK=1`) fixes the draft head shortlist at
  `dmtp::kShortlistRows = 32768`. `balanced_rank_counts(32768, 3)` produces **`{10944, 10944, 10880}`**.
- The lowering annotates the MTP launches with `shortlist_rows=32768`, `shortlist_shard_rows=10944`,
  `shortlist_all_ranks=1`, `shortlist_draft_head_only=1`, and the exact per-rank stripe counts
  `shortlist_rank_rows0/1/2 = 10944/10944/10880`; each rank’s Markov step is emitted as
  `mtp_markov_shortlist_tp` with `shortlist_shard_rows = 10944`. No rank is marked for a 32,768-row solo head.

### 1.2 Engine binding / gather / upload (`core/vm_engine.cpp`)

- `setup_replica` resolves the shortlist once, validates `n_ranks == tp`, `vocab == model.vocab` and
  `dspark::balanced()` (which rejects any imbalanced or Rank-0-only file), then allocates **one
  `RankState::dspark_compact_head` per rank** with:
  - `head.rows = draft_shortlist.rank_rows[t].size()` → **10944 / 10944 / 10880**,
  - `head.row0 = 0`, `head.scale_va = head.va + rows * code_bytes` (per-rank compact code+scale image),
  - `dspark_rowmap_va` = that rank’s local-row → global-ID table.
- During weight upload each rank gathers only its own `rank_rows[t]` slice from the source head planes
  (`dspark::gather_plane`) and uploads its own compact image. There is no 32,768-row copy on rank 0 and no
  Rank-0-solo path in the DSpark compact-head path (the only `solo_head` code in the file is the separate
  `VEGAJET_MTP_SHORTLIST` embedded-MTP path, never selected by `VEGAJET_DSPARK_SHORTLIST`).
- `mtp_head_base` with `draft_only` binds `s.dspark_compact_head` on every rank; Markov steps use the same
  rank-local `dspark_rowmap_va` and `head.rows`. `dspark_domain` is stored on rank 0 solely for rejection
  diagnostics.
- **Production Q4 path:** on real Recipe D packs `output.weight` is a converted `VJ_Q4_DOT8` entry while the VM
  opcode from the Q8 dense template stays `GemvQ8Dp4a`. `dspark_shortlist` sets
  `compact_head.genesis_w4 = 1` for `VJ_Q4_DOT8`; the DSpark binder sets `head_w4=true`, and
  `dsparkbind::pack` selects **`vj_dspark_tile_w4a4_v3` (`W4A4`, `a.ws = compact.scale_va`)** with
  `a.rows = rank stripe` and grid `((rows + 7) / 8) * 256`. The Q8 twin selects `vj_dspark_tile_q8_ffn`
  with the same per-rank rows.
- Added `tests/test_ds41_dspark_e2e.cpp::test_q4_compact_head_binding()` asserts for both Q4 and Q8, on all
  three ranks, that the emitted tile is `vj_dspark_tile_w4a4_v3`/`vj_dspark_tile_q8_ffn` with rows
  **10944 / 10944 / 10880** (never 32768) and the compact per-rank scale plane; existing engine e2e checks now
  also assert `st.dspark_compact_head.rows == shortlist.rank_count[rank]`.

### 1.3 Q4 quantization vs Q8 — synthetic acceptance check

- The existing `test_ds41_dspark_e2e` fixture uses `formats.dense = VJ_Q8_DP4A`; its synthetic logits/token oracle
  passes unchanged and the new direct Q4 binding test confirms the production W4A4 tile/3-way geometry.
- `test_ds41_dspark_ultra_v3_cpu` already proves `vj_dspark_tile_w4a4_v3` is **bit-exact** against the V2 W4A4
  tile arithmetic (`ok tile_w4a4_v3 bit-exact`).
- Offline synthetic quantization comparison (`logs/q4acc.cpp`, `logs/q4acc.log`; `pack_f32_to_vj_q4_dot8` vs
  `pack_f32_to_vj_q8` over 4096-row synthetic heads, 64 queries): Q4-vs-Q8 top-1 agreement on i.i.d. Gaussian
  weights is **81.2% at 64 cols, 62.5% at 128 cols, 79.7% at 256 cols**; on a fixture-like dyadic lattice (512
  rows) it is **71.9% / 85.9%** at 64/128 cols. So a Q8 shortlist head can reduce near-tie draft top-1 misses
  relative to Q4; **draft-only acceptance** is the only thing affected — the 3-GPU target verify head is
  unchanged and remains greedy-lossless, so committed output tokens are identical. On real Recipe D packs the
  compact head gathers the pack’s own `VJ_Q4_DOT8` rows directly (no extra quantization step), and Q4 is 2× smaller
  (31.5 MB vs 59.5 MB per full head image), which is the production trade-off.

### 1.4 Shortlist auto-discovery (`dspark_shortlist.{hpp,cpp}`, `vm_engine.cpp`, `ds41_bringup.cpp`, `ds41_defaults.hpp`)

- New `dspark::resolve_path(pack_dir, allow_auto)` / `armed_path(pack_dir, allow_auto)`:
  - Explicit environment wins (including `0/off/false/no` disabling auto): `VEGAJET_DSPARK_SHORTLIST`,
    `VJ_DS41_DSPARK_SHORTLIST`, `VJ_DS41_SHORTLIST`.
  - When `allow_auto=true` and MTP is armed (`VJ_DS41_DSPARK` or `VJ_DS41_DSPARK_FAST_DRAFT` truthy), unset env
    auto-discovers in order: pack-relative `ds41_fr_spec_32k.bin` (pack dir, `../`, `../source/`), then
    `/srv/dev-bulk/vj-ds41-swarm/lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin`, then the wave1-bundle copy.
  - Raw M=1 never enables auto-discovery (`allow_auto=false`, MTP env off; legacy no-arg `armed_path()` remains
    explicit-env only). `object_if_armed()` likewise remains explicit-only.
- `VmEngine::setup_replica` calls `resolve_path(ex.artifact(), true)` only when DSpark layers exist. Auto
  candidates are opportunistic: an invalid/unreadable auto file or vocab/TP mismatch logs and falls back to the
  full-vocab draft head; explicit env remains fail-closed.
- `ds41_bringup::open_and_plan` and `ds41_find_shortlist` (serve defaults) use the same pack-relative/shared-lane
  candidates, gated on MTP being armed. CLI reference entry updated.

---

## 2. DSpark + SuffixTrie Hybrid Cascade with Adaptive SuffixGovernor

### 2.1 `core/spec_cascade.{hpp,cpp}`

- Added `SuffixGovernorConfig` / `SuffixGovernorDecision` / `AdaptiveSuffixGovernor` and embedded it in
  `ZeroTaxCascade` (`CascadeConfig::governor`; `CascadeStep::governor_enabled/governor_probe/governor_k`;
  `CascadeStats::governor_backoffs/governor_probes`). Defaults: rolling `window=8`, `min_attempts=2`,
  `fail_streak=2`, `min_accept_rate=0.25`, `backoff_cycles=8`, `probe_k=1`.
- Decision behavior:
  - Normal suffix candidate (confidence gate satisfied) → `SUFFIX_ONLY` with `k = max_draft` (`0 ms` neural draft;
    vm_engine skips the DSpark `run_token_program` proposal entirely) — high-confidence code/JSON/agent repetition
    still bypasses the neural drafter cleanly.
  - `observe_cycle(suffix_only, proposed, accepted)` tracks suffix-only cycles only. Two consecutive zero-accept
    suffix-only cycles **or** rolling suffix acceptance `< 0.25` over ≥2 attempts → **backoff**: `decide()` returns
    `governor_enabled=false, k=0` and `peek()/decide()` return `NEURAL_DRAFTER` even if a suffix chain exists, so
    the engine uses the DSpark neural draft.
  - During `backoff_cycles` neural cycles the governor counts the cool-down. After cool-down it arms one pending
    **probe** (`k=1`, consumed only by an actual suffix candidate); an accepted probe re-enables full suffix
    drafting immediately, a failed probe starts a fresh cool-down. `SuffixGovernorConfig::enabled=false` disables
    the guard. Without `observe_cycle` calls the old stateless Zero-Tax behavior is bit-identical (existing direct
    tests unchanged).

### 2.2 Engine wiring (`core/vm_engine.cpp`)

- DSpark branch: after `step_batch`, calls `cascade.observe_cycle(suffix_only, K, acc)` on every verify cycle.
  When the governor backs off, `suffix_only` is false → GPU DSpark proposal runs; `VJ_DS41_DSPARK_SPLICE=1`
  tail-splicing (`cascade.splice_weak_tail`, replacing only low-confidence neural tails with a validated suffix
  continuation) and the neural-prefix `cascade.extension_after` path execute normally on the same verify budget.
  `suffix_only` cycles still perform no neural proposal/readback and feed no `dspark_prof` submission.
- Non-DSpark MTP/generic cascade branch also calls `observe_cycle(suffix_cycle, draft.size(), acc)`, so adaptive
  back-off works for both drafter families.
- Final `spec_cascade:` log now reports `gov_backoffs`, `gov_probes`, `gov_accept`, `gov_enabled`.
- `tests/test_spec_cascade.cpp` adds governor unit coverage (suffix hit → back-off after failures → neural
  cool-down → lean probe → re-arm; failed probe re-backoff; rolling floor) plus a low-entropy lossless loop
  (`12 backoffs, 11 probes, 15.3% suffix-only`, exact target output). `splice_weak_tail` existing checks still pass.

---

## 3. Promoted Verify Defaults (`core/ds41_defaults.hpp`) — Raw M=1 Untouched

Inside `apply_ds41_promoted_defaults()`, **only when `VEGAJET_DS41_VERIFY >= 2`**, added `setenv(..., 0)` promotions
(explicit caller values still win):

- `VJ_AQL_VERIFY_BAR0_AGENT=1`
- `VJ_DS41_VERIFY_ZERO_HOST=1`
- `VJ_DS41_VERIFY_COMPACT_SEED=1`
- `VJ_DS41_VERIFY_COMBINE_V5=1`
- `VJ_DS41_VERIFY_ONE_SUBMIT=1`
- `VJ_DS41_VERIFY_DENSE_V6=0` (keep the faster bit-identical v5 dense path at M≤6)
- `VJ_DS41_VERIFY_WOA_V4=0` (keep the wo_a v3 path)

All existing verify promotions and `VJ_DS41_VERIFY_REG_TILE=0` remain. The top-level Raw `M=1` promoted list was
**not changed** (`VJ_DS41_RAW_FAST_REPLAY=1`, `VJ_DS41_RAW_WOB_AR_OVERLAP=1`, `VJ_DS41_RAW_WOB_MEGA_FUSE=1`,
`VJ_DS41_RAW_IDX_FUSE=1`, `VJ_AQL_RAW_BAR0_AGENT=1`, `VJ_DS41_RAW_CSA_WOA_FUSE=0`, etc.); `VJ_DS41_NO_DEFAULTS=1`
still returns early. `tests/test_ds41_defaults.cpp` verifies: verify-armed promotions, explicit env precedence,
raw/no-verify leaves the new verify keys unset, and shortlist auto-discovery/off/explicit behavior.

---

## 4. Build / Test Evidence (CPU-only, fresh)

Commands run from the staged private tree `/tmp/w79_repo`:

```bash
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS=-ffp-contract=off
ninja -C build-cpu test_spec_cascade test_ds41_defaults test_ds41_dspark_e2e \
      test_ds41_verify_vs_m1_parity test_ds41_bringup_units test_ds41_dspark_fast_draft \
      test_dspark_shortlist
```

| Test | Result |
|---|---|
| `test_spec_cascade` | **PASS** — `all 2677 checks passed`; adaptive governor lossless line `12 backoffs, 11 probes, 15.3% suffix-only` |
| `test_ds41_defaults` | **PASS** — promoted toggles + zero-flag serve defaults, raw untouched, auto-discovery/off/explicit checks |
| `test_ds41_dspark_e2e` (no shortlist / shortlist / `--ultra-v2` / `--ultra-v3` / `--shard-v3`) | **PASS** — Q4 compact binding audit printed `3-way stripes 10944/10944/10880, tile_w4a4_v3 per rank (no Rank-0 solo head)`; all proposal counts/evidence parity checks pass |
| `test_ds41_verify_vs_m1_parity` | **PASS** — `DS41 TP3 synthetic Engram/KV: 16/16 IDs, 12/12 prefixes, peer status and malformed AQL rejected` |
| Extras `test_ds41_bringup_units`, `test_ds41_dspark_fast_draft`, `test_dspark_shortlist` | **PASS** (`OK`, `PASS`, `OK (n=32768, ranks 10944/10944/10880)`) |
| `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check .../dspark_cascade_and_defaults.patch` | **rc=0** |

Logs are in `logs/` (`w79_run_*.log`, `q4acc.log`). No live GPU/thermal measurement was performed by this offline
worker; a queued live A/B can validate the promoted verify defaults and the DSpark+suffix stream (compare
`gov_backoffs/gov_probes`, `spec_cascade suffix_only` share, and proposal submissions before/after).
