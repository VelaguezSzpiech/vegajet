# routefast: direct two-kernel pick + group

## Deliverables (all under `follow/route/`)
- `routefast.hip` — direct two-kernel implementation with the existing ABI/signatures:
  `vj_m5n_pick(const RouterArgs)` (grid `M`, block `64`) and
  `vj_m5n_group(const PlanArgs)` (grid `1`, block `256`). `M5N_GROUP=4` and `8`.
- `routefast4.hsaco`, `routefast8.hsaco` — gfx906 code objects.
- `routefast4.gate`, `routefast8.gate` — strict-gate results (max VGPR 48, kernarg map).
- `route_abi.hpp`, `route_abi.txt` — unchanged 64B/40B ABI and kernarg map.
- `test_routefast.cpp`, `test_inc/hip/hip_runtime.h` — CPU golden/SIMT emulation test,
  extended from `wave4/router/test_route.cpp`.
- `test4.log`, `test8.log` — CPU test output.

## Design (what is faster than the shipped pick/group)

### Pick — per-lane sorted top-8 with head pop (replaces 10x rescan+clear)
The shipped wave picker rescans all 8 keys in every lane for each of the 10
selection rounds, then clears the winning entry with another 8-way loop
(~160 register compare/select operations per row). `routefast` sorts each
lane's 8 experts once with the optimal 19-comparator sorting network
(descending key, exact ties ordered by lower expert id), carrying key, sigmoid,
and local expert index. Each of the 10 global rounds is then just:
wave maximum of the lane heads (`wave_max64`, DPP + 2 shuffles), 64-bit ballot,
lowest-lane `ctz` (lowest expert id), two readlanes for sigmoid/id, and a
7-element head shift in the one winning lane. Sigmoid computation, sum order,
normalization and scale expression are unchanged, so ids/weights remain
bit-identical. Total VGPR is 41 (<=48), 0 spills, 0 MUL32.

### Group — single packed shared record + exact divide-by-10 reciprocal
- The shipped group uses separate `cnt[512]` and `base[512]` shared arrays
  (4112 B total) and re-reads both in the write phase. `routefast` keeps one
  packed 10-bit record per expert:
  `info[e] = (token_prefix << 20) | (group_base << 10) | count`
  (counts/prefixes fit 10 bits for the supported row range; 2064 B LDS, nearly
  half the shared footprint, one load in the write phase).
- The pair-packed `(tokens<<16 | groups)` wave scan and cross-wave sums are
  retained unchanged, so the item layout, `nitems`, `pad[0]`, `tokref` and
  token bytes are identical up to the allowed slot permutation inside a group.
- `div10_small` was an iterative `while (x >= 10) x -= 10` loop (up to 29
  divergent iterations at M=30). It is replaced by `div10_fast`:
  `x*205 >> 11` built from shifts/adds (exact for `x < 1024`, all `fi < 512`),
  no `v_mul_lo_u32`.
- No cross-group locks; one workgroup of 256 is retained because 512 experts
  map optimally to two adjacent experts per thread for the pair-packed prefix
  and there is no benefit to more barrier participants for n<=300 ids.

## Offline ISA gate (gfx906, max 48 VGPR, 0 spills, text < 24576)

Commands (local source only, no CMake):
```
/srv/dev/opt/therock-7.12/bin/hipcc --offload-arch=gfx906 --genco -O3 -std=c++17 \
  -DM5N_GROUP=8 routefast.hip -o routefast8.hsaco   # then unbundle hipv4-amdgcn-amd-amdhsa--gfx906
python3 -B ../../src/tools/vj_strict_gate.py --max-vgpr 48 --src routefast.hip \
  --kernarg-map route_abi.txt routefast8.hsaco
```
(`hipcc` emits a clang offload bundle; `clang-offload-bundler --unbundle` extracts
the ELF `.hsaco`, matching `compile_hsaco.sh`.)

| GROUP | kernel | VGPR | SGPR | LDS | Spill | Text | FLAT | MUL32 | BFE64 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | `vj_m5n_pick` | 41 | 24 | 0 | 0 | 3216 | 0 | 0 | 0 | PASS (<=48) |
| 4 | `vj_m5n_group` | 18 | 20 | 2064 | 0 | 1272 | 0 | 0 | 0 | PASS (<=48) |
| 8 | `vj_m5n_pick` | 41 | 24 | 0 | 0 | 3216 | 0 | 0 | 0 | PASS (<=48) |
| 8 | `vj_m5n_group` | 18 | 20 | 2064 | 0 | 1272 | 0 | 0 | 0 | PASS (<=48) |

Compared with the shipped `long20_vj_m5n_plan8.gate`: pick VGPR 27->41 (still
within the 48 ceiling; M=30 uses 30 waves across the GPU, far below occupancy
limits), group LDS 4112->2064 B, both 0 spills/MUL32/FLAT/BFE64 and text far
below 24576. Kernarg ABI exact (pick=64 B, group=40 B). No GPU/KFD/gpuq/network/
subagent/automation used.

## CPU golden proof (bit-exact pick, full map/bijection group validation)

```
clang++ -O2 -std=c++17 -Itest_inc -DM5N_GROUP=8 test_routefast.cpp -o test_routefast8 && ./test_routefast8
clang++ -O2 -std=c++17 -Itest_inc -DM5N_GROUP=4 test_routefast.cpp -o test_routefast4 && ./test_routefast4
```
Results:
- `G=8: 344 checks, 0 failures`
- `G=4: 344 checks, 0 failures`

Coverage per GROUP:
- Golden host reference from `wave4/router`: ids and weights compared bit-for-bit.
- M = 1, 2, 8, 16, 17, 30 (pick + group) and M = 64 (pick).
- Modes: random, all-512 tied, cross-lane/lane-boundary/cutoff ties, negative-key
  ties with duplicate logits+bias, forced duplicate keys, and per-lane all-equal
  keys with repeated expert IDs.
- Every active M=8..30 across 4 randomized seeds, including duplicate-key mode.
- 40 additional M=30 tie-heavy randomized runs (8 seeds x 5 modes).
- Group validation: exact `nitems`, `Item.expert/ntok/pad[0]`, byte-level token
  mapping checked as a bijection/permutation per group, `tokref` unique and in
  range, and token bytes consistent with every map.

GPU timing/gates are left to the owner as requested.
