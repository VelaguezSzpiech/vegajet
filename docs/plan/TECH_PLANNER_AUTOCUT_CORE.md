# Technical plan: shared planner and AutoCut core

Scope: VJ-100, VJ-200, VJ-201, VJ-207, VJ-209 (planner side). This branch is CPU-only.
Authority: `docs/CONTRACTS.md`, the sprint backlog, `docs/specs/AUTOPACK.md`,
`docs/specs/AUTOCUT.md`, `docs/specs/MODEL_ADVISOR.md`, and the executable reference
`tools/vegajet_plan.py`. The masterplan audit's warning applies: projections are not
measurements, and additional cards cannot erase host-bandwidth/synchronization cost.

## Files and data structures

| Issue | Exact paths | Responsibility / state |
|---|---|---|
| VJ-100 | `include/vegajet/{planner,autopack,autocut,ir,transport,error}.hpp` | Compilable contracts; existing hardware/metadata/shard/IR types reused |
| VJ-100 | `docs/CONTRACTS.md`, `docs/contracts.openapi.json`, `.github/CODEOWNERS`, `docs/briefs/*.md` | Ownership, review process, later-phase reservations, exact brief references |
| VJ-200 | `planner/planner.cpp` | Pure `solve`, prediction/refusal/explain and row-sharding facade |
| VJ-200 | `planner/catalog.cpp` | Python model budgets and card inventory; accepts measured profiles separately |
| VJ-200 | `cmake/lanes/planner.cmake` | Small `vj_planner` static library plus independent CPU test targets |
| VJ-200 | `tests/planner_test.cpp`, `tests/planner_probe.cpp`, `tests/planner_fixtures.py`, `tests/fixtures/planner/reference.json` | Release-active unit checks, JSON adapter, reproducible reference fixtures and parity |
| VJ-201, next | `core/autopack/materialize.cpp`, `core/autopack/manifest.cpp`, `core/autopack/cache.cpp`, `cli/plan.cpp`, `cli/pack.cpp` | Tensor budgets, per-rank capacity validation, manifest I/O/cache; proposed new files, not implemented |
| VJ-207 | `include/vegajet/autocut.hpp`, `planner/planner.cpp` | Shared estimate facade, retained best candidate and explicit refusal; implemented prototype scope |
| VJ-209, next | `core/autocut/score_curve.cpp`, `core/autocut/materialize.cpp`, `cli/score.cpp` | Measured curves, IR expert mapping and opt-in capacity policy; proposed new files |
| Consumers, next | `cli/fit.cpp`, existing serve entry point | Adapter calls only; no copied solver math |

`HwProfile` aliases `hw::Profile`. `ModelBudget` contains global parameter/KV
footprints, not another tensor reader. `Options` is the scenario input.
`Prediction` carries every Python candidate field; `Plan` adds a typed error,
aggregate rig budget, ordered bandwidth shares, and future tensor/expert placement
slots. `TensorPlacement::source` is `GgufTensorInfo`; ranges are `shard::Range`.
The current graph remains `universal::Model`. Existing `topo::ModelFit`/`topo::Plan`
and `planner::SplitKPlan` remain topology and launch contracts respectively.
`planning` is a separate namespace so the solver cannot shadow the grid planner.

## Reference algorithm (VJ-200 / estimate-only VJ-207)

1. Validate finite model/card/options, one to eight cards, positive bandwidth and
   context, and legal fractions. Inventory parsing rejects mixed ISA groups; the
   Python warning does not actually implement pipeline stages, so C++ must not
   pretend it does. Reserve 1.6 decimal GB on each card. Sum remaining capacity
   and measured/estimated streaming bandwidth without calling runtime methods.
2. Reserve KV using exactly `kv_kib_per_token * context / 1024 / 1024 * 0.53`.
   Refuse if KV alone exceeds capacity. This is intentionally a stronger safety
   rule than the prototype outside its supported fixture domain.
3. Enumerate the Python quant ladder in the same order. Filter by source precision
   (`bpw <= source_max_bpw + 0.3`) and quality floor. The smallest remaining bpw
   defines the hypothetical all-VRAM reference speed, not the chosen quant.
4. For MoE enumerate prune fractions 0 through 0.60 in steps of 0.05; dense models
   only consider zero. Quality retention is `q_quant * (1 - 0.24*p*p)`.
   Keep bytes `total_billion * bpw/8 * (1 - expert_fraction*p)`; overflow goes to RAM
   only for MoE and only within 85% of host capacity. Dense offload is refused.
5. Estimate cold fraction from overflow / kept expert bytes; clamp at one.
   Cold traffic is `cold_fraction^2.2`. GPU time is memory time at 85% of aggregate
   BW, plus twice-per-layer collective latency and `layers * 0.037` ms overhead.
   One card has exactly zero collective tax. Two/three-card constants come from
   the reference; larger counts are estimates, not measured topology support.
6. CPU time is cold routed active bytes / RAM bandwidth. Add per-layer sync
   `layers * (1 - (1-miss)^topk) * 0.015` ms to `max(GPU time, CPU time)`.
   Rank candidates lexicographically by `(meets_speed, quality_if_ok_else_speed,
   -prune)`; preserve the first exact tie. Stop at the least-pruned passing
   candidate for a quant. Do not silently relax the requested floor.
7. Return no prediction with `NoPlan`, or retain the best prediction with
   `SpeedFloor`. Explanations identify which floor failed and suggest more cards,
   RAM capacity/BW or an explicitly changed target. They do not claim a precise
   hardware fix without a counterfactual search. All quality is marked placeholder.
8. Compute fractional work shares by streaming BW. `shard_rows` calls the existing
   `shard::split_rows` (Hamilton largest remainder, 32-row units, lower-rank tie).
   This is independent of quant selection and is tested for exact row coverage.

The solver is a fixed small search, independent of model payload size. It does not
open devices, read weights, allocate tensors, probe RAM, fetch catalogs, or link the
runtime. It retains the prototype's aggregate-capacity limitation: asymmetric
capacity can invalidate a proportional rank assignment even when total VRAM fits.
`placement_ready=false` prevents treating this estimate as a validated pack.

## Fastest integration order and consumer flow

1. Owner approves VJ-100 (VJ-104). Land VJ-200 and its fixtures first; downstream
   lanes can immediately call one function without waiting for GPU availability.
2. Wire `cli/plan.cpp` and `cli/fit.cpp` to metadata/catalog adapters and `solve`.
   `fit` repeats the same call per catalog model, ranks by the user's goal outside
   the solver and keeps source/date plus estimated/measured labels. Catalog
   signature verification remains the advisor lane. No duplicated quant search.
3. VJ-201 materializes `Plan::tensors` from `GgufFile::tensors()`: enforce actual
   source-format constraints per tensor, format availability and quant-block
   geometry. Add ROI/knapsack selection; the aggregate reference ladder is not
   this per-tensor algorithm. Feed exact resident/KV/token bytes into the existing
   topology planner for TP/Swarm selection and capacity-constrained shares. Reuse
   the grid planner for CU-aware launches, not for model quant selection.
4. Validate every rank's weight + KV + workspace footprint; reject overflow or
   repartition using topology capacity clamping. Never pin a rank past its VRAM.
   Only validated materialization sets `placement_ready`. Apply swizzle and write
   `.vjpack` manifest/blob files atomically, keyed by source/plan/card identity/ISA.
   Validate rank identity ordering, truncated blobs, hash mismatch and alignment
   on read. Bound upload chunks; replacing one card invalidates affected ranks.
5. `serve` loads/calibrates the hardware profile and actual metadata, calls the
   same solver, prints `explain`, then requires materialized capacity-valid placement
   and any required measured cut gate before pack/load. Cache hits validate the
   same plan identity. A failed plan is not permission to load the retained best
   candidate. Pure AutoPack must not silently enable pruning/offload; the adapter
   must demand explicit AutoCut policy before materializing such a prediction.
6. VJ-207 already has the reference solver/refusal facade. Extend it only through
   contract review: separate quality-first/speed-first counterfactual explanations,
   measured quality curve input, traffic curve input and precise hardware deltas.
   Do not mutate the reference fixture algorithm to hide a product policy change.
7. VJ-209 joins VJ-205 IR families, VJ-206 scoring, VJ-207 solver and VJ-208 CPU
   offload. Map IR layer/expert IDs to actual per-expert bytes; choose cold/cut
   identities from measured router scores with deterministic ties. Preserve shared
   experts and top-k feasibility. Load versioned `.vjscore` data bound to source,
   quant and calibration identities; refuse missing/stale curves at the measured
   98% gate. Require KLD <= 0.02 and per-task loss <= 4 points, not only mean score.
8. Add explicit capacity mode for pruning above 15%; never silently turn it on.
   An execution-policy contract must prevent placeholder or excessive pruning
   from passing the normal serve path. Adapt the existing synchronous
   `offload::ExpertExecutor` to the owning async request contract only after fixed
   pinned buffers, NUMA policy, error propagation and return synchronization work.

## CPU test plan and iteration loop

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-lane -j2 --target vj_planner_test vj_planner_probe
ctest --test-dir build-lane -R '^planner_' --output-on-failure
python3 tests/planner_fixtures.py --probe build-lane/vj_planner_probe
```

Only planner targets are built; the static library compiles its two implementation
files plus existing `core/sharder.cpp`. `vj_test` is intentionally not used because
it links the model library. No top-level CMake changes are needed. The anchored
regex is important: plain `planner` also selects unrelated unbuilt runtime tests.

`python3 tests/planner_fixtures.py --generate` executes the real reference module
and writes JSON including a source SHA-256. There are **160 unique cases**, exceeding
VJ-200's 50-case acceptance: every catalog model, all inventory SKUs, card counts
one to eight, heterogeneous same-ISA mixes, source precision limits, varied context,
quality, speed and RAM capacity/BW. CTest regenerates expected values in memory to
detect drift, then compares every candidate field, rig summary, rank share and
refusal flag. Strings/booleans are exact; floating-point uses relative/absolute
1e-12 tolerance for libm rounding, not printed rounded sample values.

The C++ test remains active under Release/NDEBUG. It covers empty/invalid inventory,
nonfinite bandwidth, transactional parse failure, unknown models, dense refusal,
KV overflow, source ceiling, RAM-dependent refusal/recovery, quality disclaimers,
and aligned contiguous row ranges/ties. Every public header compiles independently.
It also includes existing topology/grid contracts to catch namespace collisions.

Loop: inspect source/spec change -> add deterministic case -> regenerate only when
reference behavior intentionally changes -> build the two CPU targets at -j2 -> run
anchored CTest -> inspect diff/privacy/ownership -> cross-vendor review -> queued rig
verification only when runtime integration changes. Retain the Python oracle and
legacy Ornith runtime; do not refactor either to make a test pass.

## What needs the rig

No GPU correctness or throughput claim is made here. After implementation of the
runtime consumers, use `tools/rig_queue.sh` for one-card smoke and nightly whole-rig
jobs; never open the device directly. Required gates:

- VJ-201: 129/129 reference parity, Ornith >=175 tok/s, <=60 s cold pack load,
  measured prediction error within 10%, asymmetric BW utilization >=95%, and
  masked small-card capacity case. CPU parity is not this evidence.
- VJ-209: at least two MoE models, measured quality within 0.5 point and throughput
  within 10% at two RAM bandwidths. Score by three screening bisection runs plus
  one full confirmation, not a seven-point sweep.
- All runtime changes: zero private scratch, <=1% unexplained performance loss,
  zero UE/DE ECC delta, actual collective/CPU-offload synchronization and queue logs.
- Other ISAs and XGMI need their own qualification hardware. Inventory recognition
  does not qualify gfx908/gfx900 or multi-hive collectives.

## Done in this branch

- VJ-100 source-level contracts, ownership/change policy, explicit lane references,
  isolated header compilation and design-only OpenAPI endpoint reservation.
- VJ-200 independent static library with model/card inventory, byte-budget search,
  quant/prune/keep/offload estimates, bandwidth shares and reused row sharder.
- Generated Python oracle fixtures and CPU parity tests; no runtime linkage.
- VJ-207 estimate-only facade, failure reason and retained best candidate; not the
  full measured product acceptance or illustrative two-alternative explanation.

## Remaining

- Owner approval and cross-vendor review; no approval or PR merge is claimed.
- VJ-201 tensor ROI/knapsack, per-rank capacity materialization, manifest I/O/cache,
  and actual plan/pack/serve/fit CLI wiring.
- VJ-209 measured curve schema/gating, expert identity selection, capacity-mode
  opt-in and IR/offload integration. The fixed prototype quality curve cannot prove
  98% retention; the current result is intentionally non-executable.
- Implement the reserved IR registry, transport and async backend adapters in their
  lanes. Complete/validate OpenAPI request/response semantics in B9.
- Add CPU corruption/cache tests and recorded metadata tests alongside those
  implementations, then run the rig gates above.
- `scripts/privacy_audit.sh` is absent in this checkout; use a scoped diff scan here
  and restore the repository audit via the hygiene lane. Do not claim that absent
  script ran or that the full runtime suite passed.
