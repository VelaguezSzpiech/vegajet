# W44 — merge of W42B (compact persistent verify GU + layer-selective Q2)

Merge commit `555b4c4` (`lane/w42b-astra-high-verify-gu-persistent-and-q2`) into
`feat/ds41-1214-v25` (base branch HEAD `b28f40e`, merge base `3be302a`) on branch
`lane/w44-merge-w42b`. Performed with `git merge --no-commit 555b4c4`. No GPU or
`/dev/kfd` work was run; all builds and tests were offline.

## Conflict resolution

- `core/vm_ds41_dispatch.hpp`: kept both option sets on `K7GuFusedIn` / `K7DownIn`:
  `ultra`, `v3`, `v2`, `q2` (W42B) and `raw_650` (W42A), plus W42A's
  `K7DownIn::scratch_bytes`.
- `core/vm_ds41_dispatch.cpp`: kept the W42A `raw_650` symbol/geometry branches
  and the W42B `q2` (`vj_ds41_k7_gu_q2` / `vj_ds41_k7_down_q2`) branches side by
  side (`raw_650` then `q2` before the v3/v2 path). Q2 fixed-geometry validation is
  intact.
- `core/vm_lower_ds41.cpp`: merged the v2 condition as
  `(T.k7_v2 || raw || q2_moe)` so W42A raw K7 and W42B Q2 both select V2. Made
  `raw` exclude `q2_moe` so the Q2 weight format cannot enter the Q3 raw-650
  kernels if both opt-in toggles are set simultaneously. Preserved the W42B Q2
  lowering (`q2_moe` / `q2_down` attrs, boundary-fusion exclusion) and HEAD's
  existing range-expansion bound.
- `core/vm_engine.cpp`: kept both assignments in the fused-K7 binder
  (`in.raw_650 = k7_v2 && attr("raw_650"); in.q2 = q2_moe;`). Kept W42A's
  `raw_650` and `raw_mega` object loaders alongside W42B's Q2-moe and Q2-down
  object loaders, and kept the V2 object load condition covering W42B Q2.
  W43A/W43B engine code (DSpark Ultra V2, VRAM AQL ring/kernarg placement) was
  untouched by the merge.
- `ops/kernels/vj_ds41_k7_v3.hip`: kept both `VJ_DS41_RAW_K7` and
  `VJ_Q2_MOE_BUILD` includes and both entry-point blocks (`vj_ds41_raw_down_compute`
  plus Q2 GU/down entries); converted the Q2 branch terminator to an independent
  `#ifdef VJ_DS41_K7_BENCH_BUILD` so the bench entries remain reachable.
- `tests/test_hsaco_manifest.py`: updated the pinned `ds41_step0` count from 129
  to the merged total 133 (HEAD 128 + the five W42B registrations), and kept the
  new compact/Q2 manifest-content assertions.

Preserved functionality: W42A `VJ_DS41_RAW_650GBS` and `VJ_DS41_RAW_MEGA_FUSE`;
W43A `VJ_DS41_DSPARK_ULTRA_V2`; W43B `VJ_VRAM_AQL_RING` / `VJ_VRAM_KERNARG=2`;
and all W42B compact-GU / routed-Q2 code and tests. `VJ_DS41_VERIFY_GU_COMPACT`
and `VJ_DS41_Q2_MOE_LAYERS` remain default-OFF.

## Build (`build_w44`, offline)

Configured with Ninja Release, `-DVEGAJET_CPU_ONLY=OFF` (GPU code objects enabled;
`-DVEGAJET_ENABLE_GPU=ON` was also passed, though this CMake tree enables GPU objects
via `VEGAJET_CPU_ONLY=OFF`), `VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12`,
`CCACHE_NOHASHDIR=1 CCACHE_BASEDIR=/srv MAKEFLAGS=-j2`.

Built successfully: `vegajet`, `vj_bench_verify_gu`, `test_ds41_verify_gu_compact_cpu`,
`test_ds41_fast_verify`, `test_vm_ds41_dispatch`, `test_ds41_dspark_ultra_v2_cpu`,
`test_kfd_vram_aql_ring_cpu`, `test_ds41_q2_moe_verify_cpu`, and the new/modified
GPU HSACOs (`vj_ds41_verify_gu_m4/m6_compact`, `vj_ds41_verify_down_m4/m6_q2`,
`vj_ds41_k7_q2_moe`, `vj_ds41_k7_v2/v3/compute_bench`, `vj_ds41_raw_k7`,
`vj_ds41_verify_down_m4/m6_v4`, and `vj_ds41_verify_gu_m4/m6_v3/v4/v5/v6`).

## Strict gate and ISA audit

Every new object was gated with `tools/vj_strict_gate.py --max-vgpr 48 --src <hip>`
and audited with `--audit`; all pass with 0 spills, 0 `s_bfe_i64`, no forbidden
LDS-direct dword loads, and all audit reports PASS. Compact GU is <=40 V; M4 LDS is
<=12288 B and M6 LDS < 16099 B.

| Object | Kernel | VGPR | LDS B | Text B | Spill | BFE64 |
|---|---|---:|---:|---:|---:|---:|
| `vj_ds41_verify_gu_m4_compact.hsaco` | `vj_verify_gu_prep_m4_compact` | 16 | 3880 | 7648 | 0 | 0 |
| | `vj_verify_gu_m4_compact` | 40 | 8704 | 13488 | 0 | 0 |
| | `vj_verify_gu_m4_q2` | 38 | 8704 | 12484 | 0 | 0 |
| `vj_ds41_verify_gu_m6_compact.hsaco` | `vj_verify_gu_prep_m6_compact` | 16 | 3880 | 7736 | 0 | 0 |
| | `vj_verify_gu_m6_compact` | 40 | 10752 | 16564 | 0 | 0 |
| | `vj_verify_gu_m6_q2` | 39 | 10752 | 15320 | 0 | 0 |
| `vj_ds41_verify_down_m4_q2.hsaco` | `vj_verify_down_m4_q2` | 36 | 11784 | 9308 | 0 | 0 |
| `vj_ds41_verify_down_m6_q2.hsaco` | `vj_verify_down_m6_q2` | 38 | 15896 | 9356 | 0 | 0 |
| `vj_ds41_k7_q2_moe.hsaco` | `vj_ds41_k7_gu_q2` | 35 | 7808 | 4140 | 0 | 0 |
| | `vj_ds41_k7_down_q2` | 31 | 10612 | 4680 | 0 | 0 |
| | `vj_ds41_k7_down_q2_compute` | 31 | 10608 | 2860 | 0 | 0 |

CMake's build-time strict gates also passed for the modified K7 objects
(`vj_ds41_k7_v2`, `vj_ds41_k7_v3`, `vj_ds41_k7_compute_bench`, `vj_ds41_raw_k7`:
all max 40 VGPR, 0 spills, 0 BFE64) and the shared-prep verify objects
(`vj_ds41_verify_down_m4/m6_v4`, `vj_ds41_verify_gu_m4/m6_v3/v4/v5/v6`), using
their target ABI mappings; audit reports for all were PASS. Compact GU static
`x4/VMWAIT` is 3.42 (M4/M6); Q2 M4 GU 3.15; Q2 down 2.67.

## Focused CPU tests and privacy audit

`ctest --test-dir build_w44 --output-on-failure` on the focused set: **7/7 passed**
(0 failures):

- `test_kfd_vram_aql_ring_cpu`
- `test_ds41_verify_gu_compact_cpu`
- `test_ds41_q2_moe_verify_cpu`
- `test_ds41_fast_verify`
- `test_ds41_verify_gu_compact_schedule`
- `test_ds41_dspark_ultra_v2_cpu`
- `test_vm_ds41_dispatch`

`python3 -m unittest tests.test_hsaco_manifest`: 27 tests, OK (8 skipped).
`bash tools/privacy_audit.sh`: `PRIVACY AUDIT: PASS`.
