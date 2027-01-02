# W87 Astra #3 — Ultra-Lean M=2 (MaxM=2) Verify Path for Hard Prose MTP

Workdir: `/srv/dev-bulk/vj-ds41-swarm/w87_astra_3_m2_lean_verify`
Reference repo: `/srv/dev-bulk/vj-ds41-swarm/repo` (HEAD `57fc767`, tag `golden-ds41-handoff`).
All work was offline CPU/compiler only; the live repo was not modified. `lane.patch` verifies with
`git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check`.

## 1. What executes at M=2 today, and what changed

Default DS41 zero-flag verify runs PMC (`VJ_DS41_VERIFY_PMC_KILL=1`) + SOL v5. At `M=2` before this lane:

| stage | selected object | MaxM | why wasted at M=2 |
|---|---|---|---|
| down | `vj_verify_pmc_down4` | 4 | `Act[4]` = 3,968 B + `Group[25]`; generic owner loop and `kMaxM=4` route/renorm; 4,488 B LDS |
| dense trunk v5 | `vj_verify_dense_v5_m4_*` | 4 | stages/consumes 4 token images (dead tokens replicated from token 0), e.g. W4A8 8,064 B LDS × 4 rows vs 4,032 B × 2 rows at M=2; 2× per-block FMAs |
| head batch | `vj_ds41_head_batch_m4` | 4 | `Cap=4`: 10,512 B LDS, `acc[4]`/`winners[4][8]`, 4-token loops; M=2 leaves half the slots unused (no M=2 head object in this lane) |
| CSA split-KV | `vj_ds41_verify_csa_splitkv_m` | 12 | grid Z = M scales token work, but LDS is fixed 10,288 B and partial workspace/LUT are M-generic; no dedicated M=2 object |
| DSpark/MTP width | `core/ds41_defaults.hpp` | — | forces `VJ_DS41_DSPARK_K_MIN=2` (`M>=3`) even when only slot 1 is confident |

`lane.patch` adds and wires:

- **`vj_verify_pmc_gu2`** (`vj_ds41_verify_pmc_gu2.hsaco`, `MaxM=2`, source `vj_ds41_verify_gu_compact.hip`):
  Tile shrinks to 6,912 B LDS (5×32 activation blocks + `y[2][2][32]`), pair/singleton tasks cover all M=2
  routed owners, shared uses a 2-token accumulator loop. Dispatch grid is the exact
  `verify_gu_grid(2) = (2*6+1)*24 = 312` WGs → 1,248 waves = **20.8 waves/CU** (not 40 waves/CU).
- **`vj_verify_pmc_down2`** (`vj_ds41_verify_pmc_down2.hsaco`, `MaxM=2`, source `vj_ds41_verify_down_v5.hip`):
  `Act[2]`, `Group[13]`, `kMaxPairs=12`, LDS 3,340 B; grid stays 360 WGs (6 WGs/CU × 4 waves = 24 waves/CU).
- **`vj_verify_dense_v5_m2_{w4a4,q8,w4a8}`** (`vj_ds41_verify_dense_v5_m2.hsaco`, source
  `vj_ds41_verify_dense_v5_m2.hip`): reuses the proven v5 bodies with `Tile<2,F>`/`acc[2]`, halving staged
  activation LDS (W4A8 4,032 B, W4A4 1,296 B, Q8 1,152 B) and per-block token FMAs. Loaded only when armed.
- **Opt-in selection** (`VJ_DS41_VERIFY_LEAN_M2=1`, default **0**):
  - `core/vm_ds41_dispatch.{hpp,cpp}`: `verify_lean_m2_on()`;
  - `core/ds41_dispatch_hot.cpp`: per-step symbols select `gu2`/`down2` at M<=2, GU grid uses MaxM=2,
    dense `push_sol` selects `dense_m2[format]` at M=2;
  - `core/vm_engine.cpp`: loads `vj_ds41_verify_dense_v5_m2.hsaco` only when armed and binds/requires the
    new symbols (PMC objects list includes gu2/down2);
  - `core/spec_cascade.{hpp,cpp}`: `kVerifyLeanM2Env`, `verify_lean_m2_from_env()`, `lean_m2` config fields
    (`lean_m2_verify_ms=13.5`, `draft_ms=2.0`), `dspark_lean_m2_choose()` (argmax expected tokens / cycle cost
    over `k in [min_keep, max_keep]`, seeded M=2 cost 13.5 ms, M=3..6 = 19.8/21.6/24.3/25.4 ms), used by
    `dspark_confidence_keep_probs/logits` when `lean_m2 && p_min>0`; `depth_gov_from_env` also seeds
    `ver(2)=13.5`, `draft=2.0` when armed. With the flag set and no explicit `K_MIN`, `dspark_confidence_from_env`
    defaults `K_min=1`; `ds41_defaults.hpp` defaults `VJ_DS41_DSPARK_K_MIN` to `1` only under the flag (explicit
    env, including `=2` or `DYN_DEPTH=0`, still wins).
- Kernel objects are registered in `cmake/hsaco_manifest.cmake`, gated in `CMakeLists.txt`,
  classified in `ops/kernels/hsaco_gates.txt`, and ABI-mapped in `vj_ds41_verify_pmc.abi` /
  `vj_ds41_verify_sol_v2.abi`.

## 2. Resource model: M=2 lean vs M=4 (measures from strict gate)

| kernel | MaxM | VGPR | SGPR | LDS B | .text B | FLAT | BFE64 | spills | grid / waves at M=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `vj_verify_pmc_gu2` | 2 | 39 | 87 | 6,912 | 8,920 | 0 | 0 | 0 | 312 WGs = 1,248 waves = 20.8/CU |
| `vj_verify_pmc_gu4` (old M=2 path) | 4 | 40 | 87 | 7,424 | 10,452 | 0 | 0 | 0 | 600 WGs = 2,400 waves = 40/CU |
| `vj_verify_pmc_down2` | 2 | 35 | 56 | 3,340 | 10,548 | 0 | 0 | 0 | 360 WGs = 1,440 waves = 24/CU |
| `vj_verify_pmc_down4` (old M=2 path) | 4 | 38 | 56 | 4,488 | 10,692 | 0 | 0 | 0 | 360 WGs = 1,440 waves = 24/CU |
| `vj_verify_dense_v5_m2_w4a4` | 2 | 34 | 48 | 1,296 | 1,376 | 0 | 0 | 0 | shape grid (192 thr, 3 waves/WG) |
| `vj_verify_dense_v5_m4_w4a4` | 4 | 37 | 48 | 2,576 | 1,804 | 0 | 0 | 0 | shape grid |
| `vj_verify_dense_v5_m2_q8` | 2 | 34 | 44 | 1,152 | 1,280 | 0 | 0 | 0 | shape grid |
| `vj_verify_dense_v5_m4_q8` | 4 | 36 | 44 | 2,304 | 1,804 | 0 | 0 | 0 | shape grid |
| `vj_verify_dense_v5_m2_w4a8` | 2 | 35 | 47 | 4,032 | 2,508 | 0 | 0 | 0 | shape grid |
| `vj_verify_dense_v5_m4_w4a8` | 4 | 38 | 47 | 8,064 | 3,280 | 0 | 0 | 0 | shape grid |
| `vj_ds41_head_batch_m4` (unchanged) | 4 | 39 | 48 | 10,512 | 8,664 | 0 | 0 | 0 | unchanged |
| `vj_ds41_verify_csa_splitkv_m` (unchanged) | 12 | 40 | 50 | 10,288 | 3,716 | 0 | 0 | 0 | Z=M |
| `vj_verify_pmc_hc6` (unchanged) | 6 | 33 | 78 | 104 | 13,872 | 0 | 0 | 0 | unchanged |

All new kernels hit the lane limits (≤40 VGPR, ≤8 KiB LDS, ≤16 KiB `.text`, 0 spills, 0 FLAT,
0 `s_bfe_i64`), zero untracked asm hits, and CMake's own `vj_hsaco_gate` passes with 0 waivers.

Strict-gate `--audit` reports match the pre-existing M=4 baselines' static audit characteristics
(not correctness failures): `pmc_gu2` `low_x4_per_wait=1.45, barrier_hazards=8` (identical to `pmc_gu4`);
`pmc_down2` `low_x4_per_wait=0.76, barrier_hazards=4` (identical to `pmc_down4`); dense M=2 `low_x4_per_wait`
1.67/2.00/1.00 (identical to dense v5 M=4). Terminal drain `DRAIN=OK`, zero load-use hazards on all.

### Timing / weight-traffic model (offline; no GPU measurement)

Each routed expert's GU+down weight footprint is
`2*768*160*14 + 5120*24*14 = 3,440,640 + 1,720,320 = 5,160,960 B ≈ 4.92 MiB`.
- M=4: up to 24 unique routed experts/layer → up to **123.9 MB/layer**; measured `pmc_gu4 + pmc_down4 = 7.04 ms`.
- M=2: up to 12 unique routed experts/layer (8–10 with typical overlap) → **41–62 MB/layer** (~0.4–0.5× routed weight traffic),
  plus half the dense/attention/KV/wo_a token work.
- Modeling the M=4 verify seed (21.6 ms, `ver(3..6)=19.8/21.6/24.3/25.4`) with ~0.58–0.65× MoE and ~0.5× dense/attn
  work and fixed HC/router/head-batch gives **M=2 verify ≈ 12.5–14.5 ms** (center seed **13.5 ms**), and with
  **2.0 ms** DSpark a cycle cost of **14.5–16.5 ms** (center **15.5 ms**). `head_batch_m4` (still Cap=4 padded)
  is the largest remaining un-leaned fixed component at M=2.

## 3. Strict-gate artifacts

Under `$WORK/hsaco/`:
- `vj_ds41_verify_pmc_gu2.hsaco`
- `vj_ds41_verify_pmc_down2.hsaco`
- `vj_ds41_verify_dense_v5_m2.hsaco`
- 3-col `SHA256SUMS` (`sha256 size filename`), verified column-by-column:

```
3d1e14e301c637852c9a79fa96c2f9662280955f64752f7f809ee9641e637376 13480 vj_ds41_verify_dense_v5_m2.hsaco
707036fd27f18d9f7f6a89e754906cb022ed5d414f81e00cd06c1c0f56e9b6a6 14848 vj_ds41_verify_pmc_down2.hsaco
2123162a8c7a168eac1b2ad92a820504e0580c3d9608414350fa448af5004263 13192 vj_ds41_verify_pmc_gu2.hsaco
```

Gate command (run from the patched clone, using its built `vj_hsaco_gate`/`vj_isa_scan`, no `--skip-manifest`):
`python3 tools/vj_strict_gate.py --max-vgpr 40 --max-lds 8192 --gate-bin-dir $WORK/build-cpu --kernarg-map ... --src <hip> <hsaco>`,
then `python3 tools/vj_strict_gate.py --audit <hsaco>`. Logs:
`logs/*.gate.log`, `logs/*.audit.log`, combined `gate.log` / `audit.log`.
CMake manifest integration was also exercised in an offline GPU-configure tree (`build-gpu-cfg`, no GPU use):
targets `hsaco_vj_ds41_verify_pmc_gu2`, `hsaco_vj_ds41_verify_pmc_down2`, `hsaco_vj_ds41_verify_dense_v5_m2`
built and passed with byte-identical SHA-256 hashes to the work artifacts. Existing `pmc_gu4`/`pmc_down4`
were recompiled from the patched sources and kept identical resource counts (40/7424/10452 and 38/4488/10692).

## 4. CPU parity in isolated CPU build

CPU-only build in `$WORK/build-cpu` (`cmake -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release`,
built `-j2`, `nice -n 15`).

`tests/test_ds41_verify_lean_m2_cpu.cpp` (`logs/test_ds41_verify_lean_m2_cpu.log`) proves bit-exact parity
with `memcmp` (and a one-bit negative control that must fail):

- **Dense v5** (`W4A4 k=1280`, `Q8/W4A8 k=5120`): dedicated `Tile<2,F>`/`acc[2]` replay vs serial per-token
  `Width=1,M=1` `dense_v3` oracle and vs `Width=4` for `M=2,3,4` — byte-identical including token stride
  padding sentinel; `Width=2,M=2` == `Width=4,M=2`.
- **PMC MoE host replay** (exact owner grouping, Q3 pair-shared FP16 scale/zero-point metadata, Q4 shared
  bias-corrected nibbles, duplicate/inactive route slots, Q8 max/scale/round/permutation, route multiply,
  slot partial layout and `combine7`): `simulate_gu<2>`/`simulate_down<2>` at M=2, `simulate_gu<4>`/`down<4>`
  at M=2/3/4 vs per-token M=1 references across 4 tokens with mixed routes; M=2 output == M=1 == MaxM=4;
  negative controls fail as expected.
- Existing relevant regressions pass: `test_ds41_verify_sol_v2_cpu` (SOL v2 M=2..6 dense/dual/down/HC),
  `test_ds41_verify_pmc_kill_cpu`, `test_spec_cascade`, `test_ds41_dspark_cascade` (35 checks).
- Note: `test_spec_replay` currently fails at its pre-existing `test_spec_replay.cpp:520` assertion expecting
  zero-flag `VEGAJET_DS41_VERIFY == "12"`, while HEAD `golden-ds41-handoff` `core/ds41_defaults.hpp` deliberately
  sets `"6"` (unmodified in this lane); its cost-governor traces before that point pass (`E~1` k=0 106.72 tok/s,
  `E=3.57` k=5 verify M=6 165.25 tok/s).

## 5. Cost-model replay: P_RAW

Tested in `test_ds41_verify_lean_m2_cpu` and mirrored in `core/spec_cascade`:

- Default (flag 0) with `VJ_DS41_DSPARK=1`: `p_min=0.20`, `K_min=2`; P_RAW probs
  `p=[0.85,0.30,0.10,0.05,0.01]` (full M=4 expected accepted drafts `E=1.13`) keeps `K=2` (M=3).
- `VJ_DS41_VERIFY_LEAN_M2=1`: `K_min=1`, cost-aware argmax picks `k=1` (**M=2**), expected cycle tokens
  `1+p1=1.85`, cost `13.5 + 2.0 = 15.5 ms` → **119.35 tok/s**.
  - Raw M=1: `1000/9.37 = 106.72 tok/s`.
  - M=3 (`K_min=2`, cost `19.8+2.0=21.8 ms`, tokens `1+0.85+0.255=2.105`) → **96.56 tok/s** (below raw).
  - Sweep over the hard-prose wedge `p1>=0.70, p2<0.35` always selects M=2 and beats both raw and M=3:

| p1 | p2 | M=2 tokens/cycle | M=2 tok/s (15.5 ms) | M=3 tok/s (21.8 ms) |
|---:|---:|---:|---:|---:|
| 0.70 | 0.30 | 1.70 | 109.68 | 87.61 |
| 0.80 | 0.30 | 1.80 | 116.13 | 93.58 |
| 0.85 | 0.30 | 1.85 | 119.35 | 96.56 |
| 0.90 | 0.25 | 1.90 | 122.58 | 97.48 |
| 0.95 | 0.20 | 1.95 | 125.81 | 98.17 |

The depth-cost governor path (`depth_gov_from_env` + `CostAwareDepthGovernor`) also seeds
`ver(2)=13.5 ms`, `draft=2.0 ms` under the flag and selects `k=1` over `k=0` raw and `k=2` M=3 on P_RAW.
A deterministic greedy replay truncating to the chosen `k=1` reproduces the target stream bit-for-bit
(greedy verification remains lossless for every K).

## 6. Artifacts / verification checklist

- `RESULT.md` (this file).
- `$WORK/hsaco/{vj_ds41_verify_pmc_gu2,vj_ds41_verify_pmc_down2,vj_ds41_verify_dense_v5_m2}.hsaco` + 3-col `SHA256SUMS`.
- Strict gate logs: `$WORK/gate.log`, `$WORK/audit.log`, per-object `$WORK/logs/*.gate.log` / `*.audit.log`.
- CPU build/test logs: `$WORK/logs/test_ds41_verify_lean_m2_cpu.log`, `test_ds41_verify_sol_v2_cpu.log`,
  `test_ds41_verify_pmc_kill_cpu.log`, `test_spec_cascade.log`, `test_ds41_dspark_cascade.log`,
  `cmake_gpu_build.log`, `privacy_audit.log` (`PRIVACY AUDIT: PASS`).
- `lane.patch` verified by `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check`.
