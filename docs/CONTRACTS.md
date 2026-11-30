# VegaJet lane contracts — VJ-100

Status: proposed freeze for owner review (VJ-104), not an approved SDK ABI.
All declarations are header-only and CPU-compilable. The reference solver is
implemented by `vj_planner`; abstract later-phase interfaces have no backend here.
Owner: **@VelaguezSzpiech**. Ownership paths are in `.github/CODEOWNERS`.
Every lane brief links its exact public headers.

## Inventory and planning — `include/vegajet/planner.hpp`

B5 produces `HwProfile`, an alias of **`hw::Profile`**, not a second hardware schema.
Its `hw::Gpu` carries `unique_id`, CU count, byte capacity, streaming BW and P2P
links. `Profile::arch` is the homogeneous ISA. Optional `CardCapabilities` carries
SKU, per-card ISA, BAR aperture, ECC capability and PCIe generation/width; callers
keep these in profile-vector order. Zero/empty means unknown. Existing XGMI links
remain `hw::P2pLink`, not a new link enum. Do not copy private hardware identity
into example fixtures or public logs. Qualification is separate from inventory.

B1/B4 own `planning::ModelBudget`, `Options`, `Prediction`, `Plan` and `solve`.
`ModelBudget` has total/active parameter billions, layers, routed expert count,
top-k, routed fraction, KV KiB/token and source precision ceiling. Custom callers
can supply budgets without a catalog key. `Options` specifies host capacity/BW,
context and relative quality/speed floors. Defaults reproduce the Python tool.
`catalog_model` returns no value for unknown keys; `inventory` returns a value
error and leaves its output unchanged on failure. Inventory accepts up to eight
same-ISA cards, but that is a reference estimate, **not an eight-way TP runtime**.
Estimated SKU profiles are not complete calibrated `hw::Profile::valid()` inputs.

Units intentionally match `tools/vegajet_plan.py`: weight/RAM/VRAM budgets are
**decimal GB**, bandwidth is GB/s, parameters are billions. The synthetic 32 GB
SKU is 32 billion bytes (not 32 GiB). KV uses the reference's KiB-to-GiB expression
and 0.53 factor despite the output name `kv_gb`; changing this requires an explicit
reference-version change. Real probes retain exact byte capacities.

`Plan::prediction` is optional. No candidate gives `NoPlan`; a best candidate below
the speed floor is retained with `SpeedFloor`. `meets_estimated_targets()` does not
mean a measured quality guarantee. `explain()` includes refusal/advice and the
placeholder disclaimer. No silent target relaxation. `quality_measured` and
`placement_ready` remain false in this reference implementation.

`rank_share` follows profile vector positions, not hardware indices. It is the
uncapped BW fraction. `shard_rows` reuses **`shard::Range`** and the existing
32-row Hamilton splitter, including its stable lower-rank tie-break. Invalid
sharding input (including row counts above 2^53) throws `std::invalid_argument`;
invalid solve input returns `Error`.
The reference solver checks aggregate capacity, not per-rank capacity. Consumers
must not execute an estimate: B1 must materialize `TensorPlacement` from existing
**`GgufTensorInfo`**, check capacity on every rank, and then set `placement_ready`.
The existing **`topo::ModelFit` / `topo::Plan`** still own TP/Swarm topology search;
**`planner::KernelMeta` / `SplitKPlan`** still own kernel launch planning. They are
not replaced or duplicated by `planning::Plan`.

`host_experts` and `cut_experts` are `(layer, expert)` identifiers. They stay empty
until measured scoring and tensor materialization choose actual experts. A prune
fraction is not an expert identity list. Source tensors are copied metadata, not
mapped weight ownership; no model payload pointers are retained by a plan.

## Pack schema — `include/vegajet/autopack.hpp`

B1 owns `pack::PackFormat` schema 1: source hash, plan hash, engine version, ordered
rank blobs (`card_unique_id`, ISA, filename, bytes), and tensor formats/ranges.
The manifest is a value description, **not** a packed binary C++ ABI. B1 will add
serialization, validation and source-precision-aware per-tensor selection.
Blobs are 2 MiB aligned; upload chunks are 4 MiB. Cache identity combines source,
plan, card identities and ISA; validation must preserve rank-to-card association
rather than merely matching an unordered identity set. The branch-only CPU cache envelope in `core/autopack/cache.hpp` now has bounded
serialization/validation and atomic publication. It is not the materialized
`PackFormat` directory ABI and is never consumed by serving; see
`docs/plan/TECH_PLANNER_AUTOCUT_CORE.md` for its limits and invalidation rules.

## Cut/offload — `include/vegajet/autocut.hpp`

B4's `cut::estimate` calls the same solver as pack/fit. It implements the VJ-207
prototype refusal path, not measured production AutoCut. Later-phase
`cut::OffloadBackend::submit(Request)` takes owning FP32 hidden state plus layer
and expert IDs; its future yields an owning summed hidden-width FP32 result and
an `Error`. Backend lifetime extends beyond all outstanding futures. Unsupported
tiers return `Unsupported`; do not fabricate results or silently switch tiers.
The current `offload::ExpertExecutor` remains the synchronous executor; a future
adapter must preserve its error semantics. No async CPU/NVMe/GPU backend is added.

## IR — `include/vegajet/ir.hpp`

B3 owns aliases to **`universal::Model`, `Op`, `OpKind`, `Options`** in the existing
`universal_draft/core/universal_ir.hpp`. Its fifteen kinds remain Linear, RMSNorm,
ResidualAdd, AllReduce, RoPE, QKNorm, PagedKVWrite, AttentionGQA, AttentionMLA,
SSMRecurrence, MoERouter, MoEFFN, ActMul, Quantize and GridBarrier.
`Registry::register_lowering` is a minimal, later-phase registration boundary:
register before compilation; reject duplicate kinds and null callbacks. Adding
an op extends the existing enum under contract review, not a second graph family.
There is no registry implementation, plugin ABI or VM in this branch.

Branch-only VJ-204 pre-integration: `ir/graph.hpp` adds a schema-2 typed SSA
`universal::Graph` alongside the legacy `Model`; `ir/cpu.hpp` supplies an isolated
CPU reference interpreter, not a registered device backend. It reuses `Family`
and `OpKind`. Six appended kinds (Softmax, SiLU, ExpertLinear, ExpertCombine,
StateRead, StateWrite) preserve the first fifteen ordinals and legacy structs.
These additions are authorized for branch work, not an approved SDK contract;
legacy lowering/dispatch does not gain support for them. Graphs are contiguous
F32/U32 with explicit opaque state effects; weights are owned CPU bindings,
not mapped payload pointers. Unsupported ops, malformed shapes and bindings
throw `std::invalid_argument` before execution. See the plan's “Done in branch”
section for the supported subset and replay limitations.

## Transport — `include/vegajet/transport.hpp`

B5 owns the later-phase `Transport` adapter. Kinds: None, Bar0P2p, Sdma,
UserptrStaging, Xgmi. Calls complete synchronously and borrow FP32 host buffers.
Allreduce sums in place; allgather writes rank-ordered `rank_count * count` values.
The caller allocates sufficient storage and calls collectives in the same order
on every rank. None is valid only for a single rank. Device/runtime adapters,
validation, synchronization and failure propagation remain B5 work.

## Errors — `include/vegajet/error.hpp`

A2 owns `status::ErrorCode` and `status::Error` plus owned message text.
Branch-only pre-integration moved these reference value types into `vegajet::status`
to resolve their same-name ODR collision with VJ-106 runtime `vegajet::ErrorCode`
and `vegajet::Error` exceptions. This changes proposed source-level names, not an
approved ABI: owning lane/owner review remains required; no compatibility alias
is installed in the root namespace. Runtime exceptions and common CLI config
remain VJ-106-owned and unchanged. `None` is success. Invalid inputs,
unsupported execution, no feasible candidate, speed-floor refusal and unmeasured
quality are distinct codes. Ordinary solver refusal does not throw. Allocation
failure remains a standard C++ exception; the API does not claim `noexcept`.
This is the reference boundary, not a migration of all legacy runtime errors.

## REST — `docs/contracts.openapi.json`

B9 owns the OpenAPI 3.0 stub reserving OpenAI-compatible `/v1/models`,
`/v1/completions`, `/v1/chat/completions`, Anthropic-compatible `/v1/messages`, and
`/vj/v1/{plan,fit,metrics,hot-swap,logprobs}`. The stub declares bearer auth and
unimplemented responses only; it is **not a working service or compatibility
certification**. B9 must define request/response bodies, streaming and error
mapping, keep local-only defaults, and test actual endpoints. Planner values
must retain estimated/measured labels in the eventual network schema.

## Change process and ownership

1. Open a `contract:` PR naming the header/schema, owning lane and all consumers.
2. Explain compatibility, units, ownership, refusal and migration. New functionality
   must not reinterpret an existing field or upgrade an estimate to measured.
3. Update contracts, affected briefs, isolated header compilation and fixtures in
   the same PR. Schema changes require a version bump and cache invalidation rule.
4. Obtain cross-vendor review and **@VelaguezSzpiech** approval (VJ-104). Compilation
   alone is not approval. Do not work around a frozen interface privately.
5. Keep device implementations in their owning lanes. The CPU planner must not
   link `vegajet_core` or `vegajet_models`; there is no HIP/runtime requirement.

Human ownership is deliberately one account; lane ownership is documented by the
path comments, not invented GitHub teams. Contract source headers remain AGPL-3.0-only.
