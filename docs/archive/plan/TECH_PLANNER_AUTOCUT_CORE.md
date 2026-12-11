# Technical plan: shared planner and AutoCut core

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

Scope: VJ-100, VJ-200, VJ-201, VJ-207, VJ-209 (planner side). This branch is CPU-only.
Authority: `docs/CONTRACTS.md`, the sprint backlog, `docs/specs/AUTOPACK.md`,
`docs/specs/AUTOCUT.md`, `docs/specs/MODEL_ADVISOR.md`, and the executable reference
`tools/vegajet_plan.py`. The masterplan audit's warning applies: projections are not
measurements, and additional cards cannot erase host-bandwidth/synchronization cost.

## Files and data structures

| Issue | Exact paths | Responsibility / state |
|---|---|---|
| VJ-100 | `include/vegajet/{planner,autopack,autocut,ir,transport,error}.hpp` | Compilable contracts; existing hardware/metadata/shard/IR types reused |
| VJ-100 | `docs/CONTRACTS.md`, `docs/contracts.openapi.json`, `.github/CODEOWNERS`, `docs/archive/briefs/*.md` | Ownership, review process, later-phase reservations, exact brief references |
| VJ-200 | `planner/planner.cpp` | Pure `solve`, prediction/refusal/explain and row-sharding facade |
| VJ-200 | `planner/catalog.cpp` | Python model budgets and card inventory; accepts measured profiles separately |
| VJ-200 | `cmake/lanes/planner.cmake` | Small `vj_planner` static library plus independent CPU test targets |
| VJ-200 | `tests/planner_test.cpp`, `tests/planner_probe.cpp`, `tests/planner_fixtures.py`, `tests/fixtures/planner/reference.json` | Release-active unit checks, JSON adapter, reproducible reference fixtures and parity |
| VJ-201 CPU | `core/autopack/cache.{hpp,cpp}`, `cli/reference_plan.{hpp,cpp}`, `cmake/lanes/vjpack.cmake`, `tests/test_vjpack{,_cli}.cpp` | Versioned CPU envelope, metadata/table and ordered hardware identity, atomic writer, validating reader, shared-planner CLI; implemented |
| VJ-201, next | `core/autopack/materialize.cpp`, `core/autopack/manifest.cpp`, `cli/pack.cpp` | Exact tensor placement and production materialized directory ABI; not implemented |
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
2. `cli/reference_plan.cpp` now wires positional `plan` and `autocut --explain`
   to metadata/catalog adapters and `solve`; `cli/fit.cpp` remains next.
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
8. The proposed product capacity policy needs explicit consent for threshold
   waivers/pruning above 15%; never silently turn it on. The VJ-209 CPU subset
   below deliberately implements **offload without pruning or threshold waivers**.
   An execution-policy contract must prevent placeholder or excessive pruning
   from passing the normal serve path. Adapt the existing synchronous
   `offload::ExpertExecutor` to the owning async request contract only after fixed
   pinned buffers, NUMA policy, error propagation and return synchronization work.

## Done in branch — VJ-209 CPU capacity subset

`planner/autocut.hpp` adds an internal `AutoCutOptions::capacity_mode` and complete
`ExpertCandidate` inventory (layer/expert, parameter count, traffic rank).
`solve_autocut` calls the same quant/cost search used by `solve`; mode=false is
reference-compatible. With explicit mode=true, prune is fixed at zero. Select
whole experts by ascending `(traffic, layer, expert)` until estimated overflow
is covered, recompute actual rounded cold bytes/cost, and refuse if host RAM,
nonexpert VRAM, requested quality or requested speed cannot fit. Fractions alone
never become execution identities. Invalid/incomplete/duplicate inventories refuse;
capacity refusals return no host IDs, and explain offload/no-cut policy.

This produces estimate-only `Plan::host_experts`, consumed by
`universal::apply_autocut`; it does not set `placement_ready` or `quality_measured`.
Inventory byte estimates derive from parameter counts and selected bpw, not exact
quant blocks or per-rank placements. Existing `pack::place` retains final exact
capacity responsibility. Explicit cut decisions remain a separate scored input
and cannot be combined with this no-cut capacity mode.

CPU tests cover a normally prunable plan that capacity mode refuses rather than
cutting, whole-expert RAM rounding, all-hot fit, offload choice, nonexpert overflow,
speed refusal, malformed inventory and deterministic traffic ties. Existing
planner unit/Python reference tests remain required.

**Exact next step / contract gap:** public Options/Plan lack capacity consent and
waiver metadata; review that contract before exposing this mode through CLI/serve.
Bind the inventory to source/quant/calibration identities and measured traffic,
then run exact placement and the deferred VJ-209 rig matrix. No public headers
were changed and no strict 90/98 or measured-capacity claim is made.

## CPU cache envelope and CLI (VJ-201 pre-integration)

`core/autopack/cache.hpp` exposes `write`, validating `read`, `validate`, `key`,
`directory`, `path`, and metadata/hardware SHA-256 helpers. It reuses the existing
bundle SHA-256 implementation, `GgufFile`, `hw::Profile`, JSON parser and VJ-106
I/O/config exceptions. It does not duplicate the solver or quantization policy.

The schema-1 single-file `.vjpack` CPU envelope is little-endian, not a dumped
C++ struct. This is separate from the production `PackFormat` directory layout:

| Offset | Field |
|---|---|
| 0 | Eight-byte magic `VJPACK` followed by CR/LF |
| 8 | uint32 cache schema, currently 1 |
| 12 | uint32 planner revision, currently 20001; bump when decisions change |
| 16 | uint64 manifest JSON byte length |
| 24 | UTF-8 manifest JSON: metadata/table hash, ordered hardware hash, plan JSON string, ordered ranks (card digest, ISA, offset, length, blob hash) |
| aligned payload extents | Raw per-rank shard bytes, zero-padded between extents |
| final 32 bytes | SHA-256 of all preceding bytes, including header, manifest and padding |

All hashes are full SHA-256, not mtimes or truncated prefixes. Model identity
hashes the exact raw header/metadata/tensor-table prefix, including skipped
large tokenizer arrays and alignment padding. It deliberately does **not** hash
weight payloads: modifying only weights does not change this metadata identity.
A source must remain unchanged during the metadata read; this is not a trusted
content identity and must never authorize serving/reuse of packed real weights.
The hardware hash includes ordered cards, indices, private unique identities,
ISA, CU/VRAM/memory/clock/power/BW/efficiency values and the ordered link matrix;
it excludes display labels, paths and timestamps. Only digests are serialized.
Estimated same-SKU cards without unique identities cannot identify a physical
card swap; measured ordered identities remain required for production reuse.

Keys hash a domain tag, cache schema, planner revision, model hash, hardware hash
and length-delimited exact plan JSON bytes. Callers should use deterministic plan
serialization; harmless whitespace changes safely miss rather than alias. Rank
blob hashes/bounds bind the shard table and bytes against accidental corruption.
Checksums provide integrity detection, not authenticity against a malicious writer.
Cache directory precedence is explicit API override, `VEGAJET_CACHE_DIR`,
`XDG_CACHE_HOME` plus `vegajet/packs`, then the user cache directory from `HOME`.
Files are named `<full-key>.vjpack`.

The reader rejects malformed/truncated files, checksum/hash mismatch, unknown
schema/planner versions, invalid JSON/types/numbers, overlapping/misaligned or
out-of-bounds extents, excess ranks, trailing bytes and symlink targets. Nested
JSON is limited to 64 levels. Lookup distinguishes hit/miss/stale/corrupt/I/O;
failed reads leave caller output untouched. Corruption is reported, not silently
rebuilt. CPU limits are eight ranks, 4 MiB manifest, 64 MiB source metadata prefix
and 256 MiB complete envelope. Every rank begins on a 2 MiB boundary. Publication
uses an exclusive same-directory temporary file, file fsync, atomic rename and
directory fsync; failed pre-publication writes preserve the old file and remove
the temporary file. Concurrent writers can atomically replace complete files,
never expose partial bytes. Large streaming packs, writer coordination and
per-tensor layout/ABI validation belong to the production backend, not this
bounded CPU fixture envelope. CLI planning does not publish cache files yet.

`plan` reads only GGUF metadata/table (no `tensor_data`/mmap or device probe),
derives total/routed/active parameters and standard full-attention FP16 KV,
then calls `planning::solve`. Missing geometry, unrecognized routed layouts,
hybrid/MLA KV and uncalibrated source precision are explicit refusals, not guessed
budgets. The new JSON path labels all quality/performance as estimates and
`placement_ready=false`. `autocut --explain` calls `cut::estimate`; without a
model it identifies the `ornith-122b` catalog example. Exit 0 means estimated
targets met, 1 means planner refusal or I/O error, 2 means usage/config error.
Legacy explicit dry-run/rig options retain their existing paths. Common CLI
configuration still flows through VJ-106 before dispatch.

CPU verification for this integration (no HIP/kernel targets):

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-lane --target vegajet test_vjpack test_vjpack_cli vj_planner_test vj_planner_probe vj_mini_gguf -j2
ctest --test-dir build-lane -R '^(test_vjpack|test_vjpack_cli|planner_unit|planner_python_parity|vegajet_cli_help|test_cli_reference|test_cli_e2e|test_tp3_preflight)$' --output-on-failure
bash tools/privacy_audit.sh
```

Tests use the existing `tests/test_common.hpp` synthetic GGUF writer. The CLI
test executes the actual binary, checks metadata-derived solver parity and typed
refusal/errors, with invalid GPU-selection environment to catch accidental probing.
No real model files are required.

## CPU test plan and iteration loop

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-lane -j2 --target vj_planner_test vj_planner_probe
ctest --test-dir build-lane -R '^planner_' --output-on-failure
python3 tests/planner_fixtures.py --probe build-lane/vj_planner_probe
```

The planner-only command above builds only planner targets; the static library compiles its two implementation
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
- VJ-201 CPU cache envelope writer/reader/validator/key/directory API and corruption,
  version, ordering, atomic-replacement/failure-cleanup, path, bounds and metadata tests.
- Metadata-only `plan <model> [--cards mi50-32:3] [--json]` and
  `autocut --explain`, preserving explicit legacy dry-run/rig modes and common config.
  Both call the existing solver. No GPU selection/probing happens on these new paths.
- Proposed value-error namespace correction to `vegajet::status` resolves the
  VJ-100/VJ-106 ODR collision; combined-header compile is tested. This is branch-only
  pre-integration, not owner approval of the source-level contract change.
- VJ-207 estimate-only facade, failure reason and retained best candidate; not the
  full measured product acceptance or illustrative two-alternative explanation.

### VJ-201 CPU placement — done in branch `p/vj201`

- Internal `core/autopack/placement.{hpp,cpp}` walks the source tensor table in
  file order, retaining name/type/dimensions, layer/expert identity, row ranges,
  relative source offsets and exact source bytes. Classifies embeddings,
  attention, dense FFN/router, per-layer expert banks, norms and output tensors.
  Unknown roles/layouts fail closed. Matrices use the shared BW-proportional,
  32-row largest-remainder sharder; norm/vector payloads are replicated.
  Quant blocks must fit whole source rows. No requantization is claimed.
- Explicit host/cut expert identities move whole expert matrices to RAM. Cut
  payloads remain recoverable with `cut:true`; this is not routing execution or
  permission to substitute CPU evaluation for pruning. The solver's fractional
  prune/offload estimates without concrete IDs are refused, not guessed.
- Each card is independently checked: source weights + page-rounded
  `kv::kv_bytes` (context, batch, selected F16/Q8/Q4/TQ3 tier and stored local GQA
  heads) + activations + workspace + reserve <= inventory VRAM. MQA sequence
  sharding conservatively reserves full KV per card. MLA/hybrid/GDN metadata
  requires an IR adapter and is refused. Integer sums/products are checked.
  A refusal lists each offending card rank/index and its exact overflow bytes.
- Documented CPU estimates: activations are eight FP32 scratch vectors at the
  largest matrix dimension per batch item (`32 * max_dimension * batch` bytes);
  workspace is 256 MiB/card and code/runtime/safety reserve is 512 MiB/card.
  These are decode-oriented estimates, not measured prefill/IR lifetime bounds.
  Internal options can override the two fixed byte budgets. Inventory VRAM is
  physical capacity; reserve is subtracted by including it on the demand side.
- Cache envelope version 2 persists canonical `placement_json`, hashes it into
  the expected cache identity, permits empty rank blobs for metadata envelopes,
  and rejects old version 1. Existing non-placement CPU envelopes still work.
  Header/table (not tensor payload) model identity and the bounded single-file
  cache are deliberately NOT production source-content/materialization claims.
- `plan model.GGUF --cards mi50-16,mi50-32 --context N --batch N --kv-type q8_0
  --write-pack model.vjpack` prints the per-card table, writes the metadata
  envelope only if it fits, then reads that exact target back. `--json` includes
  the placement. Scoring still uses the shared solver's FP16 assumptions; the
  final capacity check uses the explicitly selected KV tier and source bytes.
- CPU proof: `test_autopack_placement` covers mixed capacities/BW, quant row
  byte conservation, replication, exact 17-byte overflow, explicit RAM experts,
  KV/batch accounting, deterministic JSON/hash/cache bytes, version rejection,
  identity staleness and the real CLI table/write/read-back adapter. Existing
  `test_vjpack`, `test_vjpack_cli`, `planner_unit`, `planner_python_parity` pass.
- Contract gaps kept internal (no `include/vegajet/*` changes): source tensor
  slices, per-rank memory components, batch/KV policy, conservative reserve,
  source/native format distinction and placement digest. Public PackPlan/IR
  translation, concrete scored expert masks, legal kernel-specific head/column
  layouts and production content/ABI validation remain integration work.
  `placement_ready` is still false for serving.
- Exact next step: bind these internal slices/budgets and the CPU stream below
  to the approved IR/native-layout upload adapter, then integrate OFF-by-default
  serve consumption. `ops/rig_jobs/VJ-201.sh` runs CPU pack verification before
  the genuine serve/completion/VRAM-delta comparison (<=10% per card). Its GPU
  measurement job needs the integration owner's real adapter argv; no unsupported
  CLI flag or GPU result is invented. No GPU is present in this CPU lane.

### VJ-201 CPU materialization — Done in branch `p/vj201-mat`

- `core/autopack/materialize.{hpp,cpp}` consumes a validated v2 metadata pack
  and model path without solving again. Before the first weight mmap it checks
  metadata/table model identity, placement digest, source types/dimensions,
  expert identities/routes, exact byte offsets, gap-free/nonoverlapping row
  coverage, replicated vectors/norms and source-byte capacity accounting.
  A different metadata/table identity is refused before weight access. This
  retains v2's identity scope: **payload-only changes are not identity mismatches**;
  emitted checksums cover the actual payload. The source must remain immutable.
- The read-only `GgufFile` mmap feeds one tensor/row chunk at a time; pages are
  released after consumption. Separate synchronous rank and host sinks route
  explicit host/cut experts into the caller's host buffer list. Cut payloads are
  retained in source format with their original layer/expert identity, not run.
  Callback ownership expires on return; retaining copies is the caller's budget.
  Default limits: 256 rows/chunk, 64 MiB conservative payload/repacker working
  set. Metadata allocations are separate and bounded by existing reader/cache
  limits (4 MiB placement JSON); there is no full-model heap buffer or decode.
- Current `plan --write-pack` output omits slice `format` and remains source
  passthrough. Internal per-slice `format` requests can explicitly select
  `VJ_Q8_DP4A`, `VJ_Q4_DOT8`, `VJ_Q4_A8`, or `VJ_IQ_PACKED`; true `fwht64` is
  supported only for DOT8. These call the existing repackers with no environment
  format override. Unsupported requests/layouts and host repacking fail closed.
  Native buffers carry rows, source type, plane names/offsets/bytes/strides,
  including A8 padding. Planes are ordered `qs,ds`, `qs,dm`, or `scale,sign,index`.
  **Each chunk is independently packed**: do not concatenate multi-plane chunks
  as if they were a whole tensor's repacker output. Native byte totals are
  reported, not substituted for the source-only planner's serving budget.
- Every buffer carries SHA-256 over all its output bytes, including padding.
  Report totals carry per-rank/host bytes, buffer counts and non-cryptographic
  FNV-1a-64 of concatenated callback bytes (planes in the order above). Source
  totals are independent of chunk size; native aggregate hashes depend on
  chunking because planes are grouped per chunk. Keep identical stream options
  when comparing runs; verify individual buffer SHA-256 after GPU upload.
- CPU-only tool: `build-lane/vj_pack_verify model.GGUF model.vjpack` (target
  `vj_pack_verify`). It uses `cache::inspect` for the existing bounded envelope
  checksum/version/shard validation, **not hardware/plan authorization**, then
  materializes all payload and prints rank/host byte totals and checksums.
  Nonzero status and no success summary on mismatch/corruption/refusal.
  Existing identity-bound `cache::read` semantics are unchanged.
- `test_pack_materialize` uses the existing generated-model writer: independent
  fixture slicing (mixed 1:3 BW ranks, norms, both expert matrices, host/cut),
  all four native repackers plus FWHT, SHA-256 and rank checksum checks, malformed
  coverage/routes/format/digest rejection, CLI success/failure, and mmap wrapping
  to prove identity/placement refusal precedes weight mapping. A sparse generated
  **32 MiB tensor payload** is walked with a 64 KiB working limit: observed
  largest heap allocation 32,768 bytes and peak tracked heap 36,781 bytes;
  native fixture runs also check allocation ceilings. No GPU result is claimed.
- Exact next step (outside this branch): implement an OFF-by-default serve
  adapter that validates source content, ordered hardware and IR/layout ABI,
  consumes **this same pack** without a fresh solve, allocates native planes
  with `Runtime::vram_arena(rank).alloc`, and places each chunk plane at its
  destination row/stride using `Runtime::upload_to_vram` (already 4 MiB-capped).
  Retain host/cut expert buffers separately, download/reassemble each uploaded
  chunk to compare SHA-256, bind the resulting tensors to the IR, and account
  actual native weights plus KV/workspace/runtime reserve before device open.
  Then serve a real completion and run the queued per-card VRAM comparison.
  The frozen Ornith GPU loader and KFD runtime are unchanged.
- Manual real-model CPU proof is now `VJ-201-pack-verify` immediately after the
  pack-writing step in `ops/rig_jobs/MANUAL_RUN.sh`; its output is saved as
  `VJ-201-pack-verify.txt`. This lane only ran generated CPU fixtures, not the
  owner's real model. The real-model/manual and all GPU results remain pending.

## Done in branch — VJ-207 measured retention (stacked proposal)

- Contract proposal `d39d198` adds only the AutoCut facade; owner approval remains
  pending. The implementation uses VJ-206's `eval/score.py` writer format (there is
  no `core/*score*` implementation in this checkout), with no new dependencies.
- `cut::read_score` reads complete `vegajet.vjscore.v1` fitted retention, validates
  monotone finite knots and matching screening/full points, and leaves output
  unchanged on error. Noisy raw q may rise; only the fitted q must decrease.
  Point `q_fit` accepts VJ-206's six-decimal rounding. Malformed/duplicate-key JSON,
  partial/missing data and invalid p/q refuse. Input is bounded to 16 MiB.
- The shared solver uses measured q(p) in percent via linear interpolation, never
  extrapolation or invalid-input fallback. Omitting a curve preserves the reference
  algorithm and Python parity. Quantization quality, speed and memory remain
  estimates. The existing five-percent search grid and 60% maximum are unchanged.
- `autocut --score FILE [--explain]` prints the measured/estimate source and distinct
  quality-first (speed floor waived) and speed-first (quality floor waived)
  counterfactuals, or their refusals. The requested-floor result is never replaced.
  Text/JSON label model ID as unverified provenance; `quality_measured` and
  `placement_ready` stay false. CLI reference flag rows document this boundary.
- CPU fixtures are explicitly synthetic, not quality evidence. Unit/CLI coverage
  includes flat/declining curves, missing points, non-monotone fits, out-of-range p,
  sparse interpolation, no extrapolation, malformed values, missing files, raw
  noise/PAVA rounding, unchanged fallback and both counterfactual objectives.
- Verification: CPU Release configure; `cmake --build build-lane --target vegajet
  vj_autocut_test vj_planner_test vj_planner_probe vj_contract_headers_test
  vj_ir_autocut_test test_vjpack test_vjpack_cli vj_mini_gguf -j2`.
  `ctest --test-dir build-lane -R '^autocut_(unit|cli)$' --output-on-failure`:
  **2/2 passed**. Full relevant lane regression regex:
  `^(autocut_unit|autocut_cli|planner_unit|planner_python_parity|vj_contract_headers_test|vj_score_cpu|vj_ir_autocut_qwen3moe|vj_ir_autocut_mixtral|vj_ir_autocut_gptoss|test_vjpack|test_vjpack_cli|vegajet_cli_help|test_cli_reference|test_cli_e2e|test_tp3_preflight)$`:
  **15/15 passed**, not the entire project/GPU suite. Clang-format 18.1.8,
  `git diff --check` and `bash tools/privacy_audit.sh` are required final gates.
- **Exact next step:** owner approval and cross-vendor review of the proposal and
  stacked implementation. An execution consumer still must bind model/quant/calib
  identity, measured traffic and KLD/task gates before any serving or placement
  claim. This CPU-only metadata change needs no GPU job and enables no execution.

## Remaining

- Owner approval and cross-vendor review; no approval or PR merge is claimed.
- VJ-201 exact tensor ROI/knapsack, production directory manifest/streaming weight
  cache, and pack/serve/fit runtime wiring remain. CPU passthrough per-tensor
  placement/capacity and `plan --write-pack FILE` are done in branch `p/vj201`;
  the envelope is metadata-only, not serving.
- **Exact next GPU step: serve wiring (OFF by default).** After reviewed exact
  per-tensor placement and production source-content/ABI validation exist, add the
  adapter in `cli/serve_cmd.cpp`, `core/engine_factory.{hpp,cpp}` and
  `models/universal/universal_engine.cpp`: parse explicit pack/cut policy, read
  GGUF metadata plus calibrated ordered hardware profile, call the same solver,
  print explanation, reject any error or `placement_ready=false` before device
  open, validate/build the production pack, then bounded 4 MiB upload and graph
  binding. The metadata-only CPU envelope is not a trusted serving cache. Require
  explicit AutoCut consent and measured quality gates for prune/offload decisions;
  do not execute the solver's retained failing candidate. Queue the one-card smoke
  first via `tools/rig_queue.sh`, then the listed whole-rig parity/performance gates.
- VJ-209 measured curve schema/gating, expert identity selection, capacity-mode
  opt-in and IR/offload integration. The fixed prototype quality curve cannot prove
  98% retention; the current result is intentionally non-executable.
- Implement the reserved IR registry, transport and async backend adapters in their
  lanes. Complete/validate OpenAPI request/response semantics in B9.
- Extend the synthetic CPU corruption/cache/metadata tests for the production
  streaming/IR adapter, then run the rig gates above.
- Run the existing `bash tools/privacy_audit.sh`; report its real outcome separately
  from a scoped diff scan and do not claim the full runtime suite passed.
