# W86 — DS4.1 FAST_PREFILL parity audit + W83/W84 defaults promotion

**Scope:** strictly offline (CPU + compilers + python). No `/dev/kfd`, no `gpuq`, no writes to
`/srv/dev-bulk/vj-ds41-swarm/repo`. All edits and CPU builds were done in
`/tmp/w86_prefill_defaults_build`.

**Deliverables**
- `lane.patch` — 5 files, `git apply --check` clean against `/srv/dev-bulk/vj-ds41-swarm/repo`
  (tested at the current dirty `df41fc7` working-tree state).
- `RESULT.md` — this file.

## 1. `VJ_DS41_FAST_PREFILL=1` parity / Raw M=1 audit

### Why it is still opt-in (default `0`)
`core/ds41_defaults.hpp` explicitly sets `VJ_DS41_FAST_PREFILL=0` in
`apply_ds41_promoted_defaults()`. The historical reason is concrete:
- W43D/Stage-4 fixed the original per-token `hc_post_ar_fused` BAR0 hang, but the promoted
  W4 / HC_MEGA / `FUSE_QKV=0` stack produced a numeric mismatch (`0.0 MiB moe scratch`) and kept
  fast prefill quarantined (`BEST_DS41_ENV.sh:112`, `docs/OPTIMIZATION-LEDGER-2026-12-14.md:226`).
- The W73/W76 work already landed the **decoupling** fix in the current tree:
  `core/vm_lower_ds41.cpp` no longer includes `!t.fast_prefill` in `scalar` or in the
  `tail_fuse` / `kv_comp_fuse` / `attn_chain` / `raw_mega` gates; `vm_engine.cpp` captures the
  scalar raw operands at bind time and expands them in `prefill_chunk_ds41` (including the W76
  `pending_wob` producer split and wide batched splits). With `VEGAJET_DS41_VERIFY=0` and
  `VJ_DS41_DSPARK=0`, `FAST_PREFILL=1` is pure prefill metadata and keeps the scalar
  **383-launch** plan (`test_ds41_raw_sol_v2_cpu` asserts `383` with `FAST_PREFILL=1`).
- `FAST_PREFILL` remains default `0` because the **live long-prompt / full 40L prefill parity and
  >=1,500 tok/s target are not certified yet** (HANDOFF Stage 4 is parked; W74/W75/W76/W78 are
  CPU/mock evidence, not live token parity or timing). Enabling it zero-flag before that would
  change the production serve/CLI plan without a live gate.

### Offline bug found and fixed
`ops/kernels/vj_prefill_gemm_q8.hip` (used by `VJ_DS41_FAST_PREFILL=1` via
`prefill_stage::make_q8_launch`) double-counted the producer sub-offset in both address bases
and the `koff` masks:
```cpp
const uint32_t wbase = wgrow * wld + wsub * (DWW * 4u);
const uint32_t xbase = xgrow * xld + xsub * 16u;
...
const uint32_t koff = kb0 + wsub * (DWW * 4u) + c * 16u;
rld128(rw, wbase + koff, koff < K);          // wsub counted twice
const uint32_t koff = kb0 + xsub * 16u;
rld128(rx, xbase + koff, koff < K);          // xsub counted twice
```
For K > 64 this reads wrong slices (and can read beyond the final row). This was independently
flagged in W74/W75 (`w74_astra_prefill_2500_ced_and_ar/REPORT.md`, `w75.../REPORT.md:36`) and is a
real parity bug for any production Q8 prefill (engram/compress/norm-Q8 paths, i.e. every prompt).

**Fix:** replaced the file with the W74 corrected, CPU-oracle-validated Q8 kernel
(byte-identical to `w74_astra_prefill_2500_ced_and_ar/ops/kernels/vj_prefill_gemm_q8.hip`,
SHA-256 `71b262038f6081ff9e625bdba774439ec45eb86132e232a19dddcf952c237a94`). It keeps the same
4 symbols, 96 B `Desc` ABI and 24 B kernarg layout, applies each sub-offset once, streams one
32-code panel while prefetching the next, and is covered by W74's CPU emulation oracle across
BT32/64, plain/H16, FP16/BF16 scales and K=32/64/96/256 (`oracle.log`: all exact + flipped-bit
negative controls). W74 strict gate: 58–63 VGPR, 0 scratch/spills, 0 FLAT, 0 `s_bfe_i64`,
`.text` 14,316 B (<24,576), hidden-block offset 24.

**Action required for live use:** rebuild `build-gpu/hsaco/vj_prefill_gemm_q8.hsaco` from this
source before any live `VJ_DS41_FAST_PREFILL=1` run — the prebuilt artifact predates this fix.

### Alias
`ds41_fast_prefill_on()` now also accepts `VEGAJET_DS41_FAST_PREFILL` (fallback when
`VJ_DS41_FAST_PREFILL` is unset), and `apply_ds41_promoted_defaults()` does not mask an explicit
`VEGAJET_DS41_FAST_PREFILL` with the `VJ_` `0` default. `VJ_DS41_NO_DEFAULTS=1` still opts out.

### Raw M=1 coexistence and prefill flags
- Exact **383-launch Raw M=1** coexistence: `VJ_DS41_FAST_PREFILL=1` with
  `VEGAJET_DS41_VERIFY=0 VJ_DS41_DSPARK=0` and `VJ_DS41_BATCH_TRUNK` unset/`0` keeps the scalar
  383-launch plan (existing test asserts `383`, 40 `sol_dual`, 40 `raw_mega`, 40 `attn_chain`,
  `down=40`), and the promoted Raw defaults (`RAW_SOL_V2`, `RAW_WOB_AR_OVERLAP`,
  `RAW_FAST_REPLAY`, `VJ_AQL_RAW_BAR0_AGENT`, `SKIP_IDX_SHORT`, …) are untouched.
- Maximum available **uncached prefill** levers:
  ```sh
  VJ_DS41_FAST_PREFILL=1 \
  VJ_DS41_BATCH_TRUNK=1 \
  VJ_DS41_PREFILL_M=256 \
  VJ_DS41_PREFILL_TURBO=1
  # VJ_DS41_PREFILL_TURBO arms W76 trunk q4_rt+idx_i8 and W78 turbo MoE;
  # VJ_DS41_TURBO_Q4 / VJ_DS41_TURBO_IDX / VJ_DS41_TURBO_MOE default on, set =0 to disable one.
  ```
  W76/W75 mock capture: **1,070 packets/rank, 80 BAR0 collectives** at M=256 (W78 turbo-MoE keeps
  1,070 packets, replaces the 88 q4 GEMMs and 16 indexer-score launches).
  **Caveat:** `VJ_DS41_BATCH_TRUNK=1` intentionally disables `VJ_DS41_SHARD_ENGRAM_KV` to remove
  the 512 per-token Engram gathers; the live wide plan is **381 launches**, not the 383-launch
  sharded Raw plan. Thus one process cannot simultaneously have the exact 383-launch scalar plan
  and wide batched trunk; for exact 383-launch Raw M=1 keep `BATCH_TRUNK=0` (which falls back to
  per-token prefill replay), or run the Raw M=1 arm without `BATCH_TRUNK`.
- **>=1,500 tok/s claim:** not established offline. W76's roofline puts the current merged
  kernel set at ~630 tok/s @4K (409 ms/256 tokens); reaching ~1,890 tok/s @4K requires the not-yet-
  merged/unwired plan (notably Flash-MLA dispatch — lowering emits `fast_prefill_mla` but
  `vm_engine.cpp` has no `make_flash_mla_launch` consumer — plus grouped wo_a and AR overlap).
  W78's turbo MoE is unmeasured on silicon. The flags above arm every prefill accelerator currently
  merged; the `>=1,500` target still needs live A/B certification (and the Q8 HSACO rebuild).

## 2. Promoted W83/W84 live-proven defaults (`core/ds41_defaults.hpp`)

Promoted to default ON with `setenv(..., 0)` (explicit `=0` always wins):
- Under `VEGAJET_DS41_VERIFY >= 2`: `VJ_DS41_VERIFY_ENGRAM_WARM=1` (Lane A, warm gather
  `8.2 -> 0.010 ms`, 100% bit-exact live) and `VJ_DS41_VERIFY_AR_OPT=1` (Lane D,
  `+0.3–2.7 tok/s`, 100% bit-exact live).
- Under `VJ_DS41_DSPARK=1`: `VJ_DS41_DSPARK_MARKOV_CONF=1` (W83 Astra #1, `-0.12 ms/sub`, 100% bit-exact).

Kept explicitly OFF (`0`, explicit env still wins):
- `VJ_DS41_VERIFY_DENSE_TILE_FUSE=0` (Lane C regressor), `VJ_DS41_VERIFY_MACRO_FUSED=0`
  (Lane B regressor), `VJ_DS41_VERIFY_LAUNCH_COLLAPSE=0` (fenced spin-free).

CLI and `vegajet serve` both go through `apply_ds41_serve_defaults()` (via
`apply_ds41_cli_defaults()` in `cli/bench.cpp`), so the resolved environment is identical;
`test_ds41_defaults` asserts the three promoted defaults, explicit-0 kill switches, regressor
zeros, `NO_DEFAULTS`/`--raw`/`--spec off` opt-outs, and CLI/serve key-by-key equality.

## 3. Files in `lane.patch`
- `core/ds41_defaults.hpp` — promote 3 winners + explicit-0 regressors; alias-safe prefill default.
- `core/vm_lower_ds41.cpp` — `VEGAJET_DS41_FAST_PREFILL` alias in `ds41_fast_prefill_on()`.
- `ops/kernels/vj_prefill_gemm_q8.hip` — corrected Q8 prefill GEMM (W74 exact kernel).
- `tests/test_ds41_defaults.cpp` — new default/kill-switch/CLI-serve assertions.
- `tests/test_ds41_prefill_safety.cpp` — fix stale `--serve-pack` expectations
  (`verify=12`, `fast_prefill=0`) to match current zero-flag serve defaults.

## 4. Offline build & test evidence
CPU-only CMake/Ninja build (`-DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release`) in
`/tmp/w86_prefill_defaults_build/cmake-build`; all rc=0 unless noted:

| Test | Result |
|---|---|
| `test_ds41_defaults` | PASS — `promoted toggles + zero-flag serve defaults PASS` (3 winners, explicit-0 kills, regressors 0, CLI=serve) |
| `test_ds41_raw_sol_v2_cpu` | PASS — `SOL V2 offline parity OK` (`SOL: 383 launches ... dual=40 pre=0 mega=40 down=40 chain=40`, `FAST_PREFILL=1`) |
| `test_ds41_prefill_safety` | PASS — synthetic M=16+tail5 21/21 bit-exact, raw SOL M=2 router ids `<136` + hidden bit-exact all ranks, W45A verify decouple |
| `test_ds41_prefill_safety --serve-pack ./vegajet` | PASS — `verify=12 ... fast_prefill=0` |
| `test_ds41_prefill_trunk` | PASS — wide 1,040/1,240 packets, 80 AR/rank; narrow fallback controls |
| `test_ds41_prefill_m256_oracle` | PASS — M=128/256/512 bit-exact, ABI/CSR/launch checks |
| `test_fast_prefill_suite` | PASS — Q8 / MLA / grouped MoE host contract |
| `test_ds41_bringup_units` | OK |
| `test_ds41_config_aliases` | PASS |
| `test_ds41_dspark_e2e` | PASS (incl. promoted dynamic depth + ultra V3) |
| `test_ds41_dspark_ultra_v3_cpu` | ok — fused embed+bias+argmax+confidence bit-exact |
| `test_ds41_verify_host_fast` | PASS — warm pinned-hit + MRI markers |
| `test_ds41_verify_ar_v5_cpu` | PASS — 616 AR_OPT replays + negative controls |
| `test_ds41_verify_collapse_cpu` | PASS — spin-free fenced collapse |
| `test_ds41_verify_sol_v2_cpu` | PASS |
| `test_spec_cascade` | PASS — 2693 checks |
| `test_spec_replay` | PASS — k=0 raw M=1 106.72 tok/s path preserved |
| `test_ds41_verify_m12_packets_cpu` | skipped rc=77 (no Recipe-D pack on offline host) |

`git apply --check` against `/srv/dev-bulk/vj-ds41-swarm/repo`: PASS (clean effective patch;
repo itself was not modified).
