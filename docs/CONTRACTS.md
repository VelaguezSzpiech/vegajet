# VegaJet lane contracts — VJ-100

Status: proposed freeze for owner review (VJ-104), not an approved SDK ABI.
All declarations are header-only and CPU-compilable. The reference solver is
implemented by `vj_planner`; abstract later-phase interfaces have no backend here.
Owner: **@VelaguezSzpiech**. Ownership paths are in `.github/CODEOWNERS`.
Every lane brief links its exact public headers.

**Contract revision: 2** (previous unnumbered VJ-100 proposal is revision 1).
This is a source-contract revision, not SDK ABI, IR schema or pack-schema version.

### Revision 3 proposal — VJ-209 cold expert biases and activation

**Proposed, not approved:** additive source extension of `offload.hpp` only;
revision 2 remains the prior proposed baseline. Requires owner/cross-vendor contract
review before merging the stacked implementation. No IR/pack schema bump or
binary ABI compatibility is claimed; rebuild consumers together.

`WeightsView` retains gate/up/down as its first members, then appends optional
`BiasView gate_bias/up_bias/down_bias` and `ActivationDesc activation`. Existing
three-matrix aggregate callers remain valid, with absent biases and ordinary
SwiGLU. Absence means null data and zero bytes/elements; a present bias is a
borrowed contiguous F32 vector of exactly F/F/D elements, respectively, with at
least elements times sizeof(float) accessible bytes and float alignment. It is
immutable and alive until release, like matrices; no weight copying or ring
resize is implied. Absent bias skips the addition rather than adding zero.

`ActivationKind::SwiGLU` preserves existing backend arithmetic and ignores alpha
and limit. `GptOss` uses positive finite alpha (default 1.702) and limit (default
7): add projected gate/up biases, upper-clamp gate to limit (no lower clamp),
clamp up to [-limit,limit], then compute
`gate * sigmoid(alpha * gate) * (up + 1)`. Add down bias after down projection,
**before routing weighting**. Backend output remains unweighted; the caller
combines it once. Nondefault parameters are forwarded, not replaced by defaults.

At fill, malformed bias extents/alignment or GPT-OSS parameters return
`InvalidInput`; unknown activation or unsupported bias dtype returns
`Unsupported`, leaving the lease Acquired/retryable. Backends unable to implement
these fields must explicitly refuse them, not silently produce unbiased output.
Consumers: IR AutoCut (including its CPU interpreter and test backend), cold CPU
FFN helpers, and the separately integrated VJ-208 ring backend. That backend must
adopt validation and propagate the complete view; this proposal alone provides
no quantized adapter, GPU qualification, performance or real-model parity proof.

### Changelog — revision 2

- IR RopeAttrs gains scaling type/fields (additive, schema 2)

- Promote canonical schema-2 Graph; version and append-only op rules, SSA lowering.
- Replace synchronous host transport with typed device buffers, copy/sum submission,
  issuer-tagged tickets, timeout/status, capability and lifetime rules.
- Replace future offload proposal with fixed byte-slot ring lifecycle and cold-path mapping.
- Clarify value errors versus runtime exceptions; append Busy/Timeout/ExecutionFailed
  and extend the CLI error-name switch so the new enum remains warning-clean.
- Add explicit unit constants/comments, direct standard includes and namespace fix;
  preserve legacy aliases, mark drafts and superseded plan sketches explicitly.
- Move/expand isolated header checks into the dedicated contract lane; add integration
  assertions and ownership for the canonical IR and new contract tests.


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
`docs/archive/plan/TECH_PLANNER_AUTOCUT_CORE.md` for its limits and invalidation rules.

## Cut/offload — `include/vegajet/autocut.hpp`, `offload.hpp`

B4's `cut::estimate` remains the estimate-only VJ-207 facade. The draft VJ-208
`cut::OffloadBackend` replaces the unimplemented owning-request/future interface.
Construction by the backend's factory allocates/registers a fixed `slot_count`
of fixed `slot_bytes` each once. Both must be positive; overflow, invalid alignment
and pin/register failure are hard initialization errors with full rollback. The
interface does not prescribe a factory or allocator. No ring resize, per-request
slot allocation or silent pageable fallback is permitted. Backend scratch is
separate from the fixed ring; do not claim allocation-free `cold::ffn` execution.

`acquire_slot` is nonblocking: exhaustion returns `Busy` and an invalid lease.
A lease is `(issuer, index, generation)`; cross-backend/stale/double releases fail.
`fill(slot, expert, weights)` binds `(layer, expert)` and borrowed contiguous
row-major gate/up/down matrices shaped `[F,D]`, `[F,D]`, `[D,F]`. Packed rows must
contain whole GGML blocks and metadata; bytes must cover their declared shapes.
Weights stay alive/immutable until release. Fill does not copy an entire expert
into an activation slot. Errors leave the slot acquired and retryable.

`compute(slot, inputs/outputs)` accepts one D-element vector and issues a
Transport-compatible `Submission`; output is the unweighted SwiGLU FFN vector.
The caller performs routing-weight application and expert combination. Backends
validate dtype, exact logical shape, extent, no input/output aliasing and ring
capacity before acceptance. A slot must fit the input plus output payload and
backend-required padding; an oversized request is `InvalidInput`, never a resize.
Rejected compute leaves Filled; successful compute moves to InFlight. Terminal
wait makes output visible (or invalid on failure); only then can release recycle
the slot. A timeout is not cancellation. Release also allows abandoning
Acquired/Filled slots, but returns `Busy` on InFlight without changing state.
Finish downstream transport reads before release. Calls are externally serialized,
non-reentrant, and the backend outlives all slots, weights and outstanding work.

The existing path is **`core/offload/cold_executor.{hpp,cpp}`**, not `core/` directly.
An adapter can translate `MatrixView` Q4_K/Q8_0/Q4_0 to `cold::Matrix`/`GgmlType`,
use host F32 activations with `cold::ffn`, and publish already-completed tickets.
Its bounded `PinnedRing` takes element counts: validate divisibility and convert
byte sizes explicitly. Its `return_one` callback's true means copy **completed**;
false/throw retains the head. Async transport adapters must wait for terminal
success before returning true. CPU `mlock` is not KFD USERPTR registration.
The cold kernels, synchronous `offload::ExpertExecutor`, and existing FIFO stay
unchanged; no backend adapter or device qualification is claimed by this PR.

## IR — `include/vegajet/ir.hpp`

The executable contract **is `vegajet::ir::Graph`, an alias of `universal::Graph`
from `ir/graph.hpp`**, not a duplicate type. GraphBuilder, Node, ValueId, ValueDesc,
DType, WeightRef, StateDesc, OpAttrs and validate_graph expose the same definitions.
Typed SSA values include shape/dtype; weights carry named bindings; state reads
and writes carry explicit effects; routing produces expert IDs and weights.
`Graph::schema_version` defaults to **2**. Readers must reject unknown versions;
changes to existing serialized meaning/layout require a schema bump and replay
cache invalidation. The lane-contract revision below is independent of this schema.

OpKind remains the canonical enum in `universal_draft/core/universal_ir.hpp`,
included by `ir/graph.hpp`. The original fifteen ordinals are preserved; Softmax,
SiLU, ExpertLinear, ExpertCombine, StateRead and StateWrite are appended. Kinds
are append-only: never reorder, renumber or reuse one. Adding a kind requires
contract review; consumers reject unsupported kinds, never reinterpret them.
Legacy `ModelGraph` (= `universal::Model`), `Op`, and `Options` source aliases are
retained only for existing draft consumers, **not** the executable graph contract.
No legacy lowering/dispatch support for new kinds is implied.

`RopeAttrs` retains `rotary_dim`, `base` and `split_half` and appends
`RopeScalingParams scaling`. `RopeScalingType` is append-only: `None` (0),
`Linear` (1), `Yarn` (2), `Llama3` (3), `LongRope` (4). Default `None` preserves
unscaled rotation. Parameters are `factor` (default 1), `original_context_length`
(absolute token count), `beta_fast`/`beta_slow` (32/1), `attention_factor` (0 means
infer), `mscale`/`mscale_all_dim` (0 disables the YaRN ratio),
`low_freq_factor`/`high_freq_factor` (1/4), `short_factor`/`long_factor` (one positive
finite divisor per rotary pair), and `truncate` (true). The CPU follows HF
transformers v4.57.1 initialization equations; LongRoPE selects long factors when
max absolute position + 1 exceeds the original context, for the whole invocation.
Invalid types, nonfinite/range-invalid parameters, missing original context or
wrong factor-vector lengths are rejected. This is additive schema 2, not a
serialized replay ABI or GPU implementation claim.

`Registry` is still draft, without an implementation or plugin/VM ABI. Its
`Lowering` callback now receives `(const Node&, Graph&)`. Reject duplicate kinds
and null callbacks; register before compilation. The isolated CPU interpreter
supports contiguous F32/U32 tensors and owned CPU weight bindings. Graph
validation and CPU execution retain `std::invalid_argument` refusal semantics;
the value-error registration boundary does not change those implementation APIs.

## Transport — `include/vegajet/transport.hpp`

B5's draft `transport::Transport` is a device-buffer async source interface.
Root `vegajet::Transport` / `TransportKind` are aliases, not duplicate definitions.
`DeviceBuffer` holds a local device index (-1 = host), VA or opaque registered
handle selected by AddressKind, accessible bytes, dtype, and guaranteed power-of-two
alignment in bytes. Registration/pinning lifetime belongs to the backend/caller;
this descriptor does not allocate, register, own, or make remote addresses local.
For network copies, handles are resolved in the specified endpoint rank's
registration table. A VA is usable only within the owning process. Remote
endpoints must exchange registered handles via backend setup, never raw pointers.

DType includes F32, F16, BF16, I8, U8, Q8_0, Q4_K, MXFP4, Q4_0, U32. These IDs
are not GGML type IDs: adapters map them explicitly. Copy transfers exact bytes,
not numeric conversion; source/destination dtype must match, offsets/extents must
fit without overflow, and packed formats require complete blocks including their
metadata. H2D/D2H/D2D/peer plus H2H enable device paths and CPU loopback. Peer
means distinct devices or ranks. H2D/D2H device residency and rank roles must be
validated; overlapping copy ranges are rejected, not treated as memmove.
AllReduce sums in place using buffer.dtype, count_elements and offset_bytes.
Every communicator rank calls collectives in the same order with matching count
and dtype; packed quantized reduction is `Unsupported` unless the backend
explicitly implements it. Unknown/unsupported dtypes or operations are refused
before submission. This is not a guarantee of any backend's arithmetic support.

`submit(Operation)` copies descriptors and returns a ticket or an immediate error;
rejection performs no work. Queue saturation is `Busy`, not a hidden wait.
Tickets contain issuer and sequence identities; zero is invalid and identities
must not be reused during the process lifetime. Wait is on the issuing instance.
`wait(ticket, nanoseconds)` returns Complete/None, Pending/Timeout, or Failed/error.
Zero timeout polls; max waits indefinitely; negative durations are InvalidInput.
Invalid/foreign tickets return Failed/InvalidInput without touching other work.
Timeout does not cancel: buffers and registrations remain alive until a terminal
wait. Failed is terminal only after hardware/network access has quiesced; failed
outputs are unusable. Terminal results are repeatable until instance destruction.
Complete guarantees destination visibility (including required device fences).
Callers must drain before destruction. Calls are serialized and non-reentrant;
wait must drive or arrange progress, not require concurrent calls on that instance.

Kinds are None (one rank only), Bar0P2p, Sdma, UserptrStaging, Xgmi, Loopback,
Tcp and Roce. Directional capability queries report usable peer access, USERPTR
and XGMI, with false covering unknown/unverified. They do not prove bandwidth,
a hive link, residency, pinning success or hardware qualification. No implicit
fallback: explicit backend selection must report refusal instead of success.
VJ-211 reuses existing KFD USERPTR allocation/map rollback; VJ-300 reuses peer
mapping/topology checks; VJ-311/401 can register pinned staging once for TCP/RoCE.
This supersedes the older synchronous host-float methods and design sketches in
TECH_HARDWARE/TECH_PHASE_D (ITransport/reg/fence and future submit); those are
implementation planning notes, not additional frozen public interfaces.

## Errors — `include/vegajet/error.hpp`

`vegajet::status::ErrorCode` and `Error` are owned-message **value** errors.
`None` means success; bool(Error) is true on failure. InvalidInput, Unsupported,
NoPlan, SpeedFloor and Unmeasured retain their values; Busy, Timeout and
ExecutionFailed are appended for backpressure, waits and accepted-work failures.
They are unrelated to `vegajet::ErrorCode` and `vegajet::Error` **exceptions** in
`core/vj_error.hpp`: no root aliases or numeric casts are permitted. Both headers
can coexist in one translation unit without ODR/name collision. An adapter must
translate runtime/standard exceptions into a meaningful status at an async
boundary; initialization failure must release partially acquired resources.
Allocation failure may still throw standard C++ exceptions (no noexcept promise).
Planner shard_rows and existing IR/cold helpers keep their documented exceptions;
this is not a migration of legacy runtime APIs or a C exception boundary.

## AutoCut — rev 3 proposal (VJ-207, owner review pending)

This additive **proposal**, not an approved execution/SDK contract, extends only
`include/vegajet/autocut.hpp`. Existing `cut::estimate`, `planning::Options`,
`Prediction`, `Plan` and exported signatures/layouts are unchanged. New
`QualityPoint`, `MeasuredQualityCurve`, `QualitySource`, `SolveResult`,
`cut::read_score` and `cut::solve` are independent types/symbols.

- `cut::solve(model, hw, options, optional_curve)` uses the shared solver.
  Without a curve its primary plan is identical to `cut::estimate`. When present,
  measured **retention** q(p) takes precedence over (replaces) the placeholder
  `1 - .24 * prune^2`; candidate quality is `quant_quality * q(p)`. Quant quality,
  speed and memory remain estimates. Thus `Plan::quality_measured` stays false;
  `SolveResult::quality_source` and `explain()` label the retention source.
- Public p and VJ-206 p are percentages `[0,100]`; `Prediction::prune` remains a
  ratio. A supplied curve needs at least two finite knots, strictly increasing p
  starting at zero, and finite nonnegative, non-increasing q. Ratios above one
  are allowed by VJ-206. Interpolate sparse knots linearly, never extrapolate;
  candidates beyond the last measured knot are excluded, not estimated. The
  existing solver's 0..60 percent / 5 percent candidate grid is unchanged.
- `read_score` reads `vegajet.vjscore.v1`, `quality_curve.metric` equal to
  `suite_score_ratio`, complete status, three screen points and one full point,
  and `quality_curve.fit.knots` (the isotonic fit produced by VJ-206). Screen
  locations must match the knots; each point has a finite p and nonnegative q,
  and the full point lies inside the measured domain. Raw q may contain noise;
  monotonicity applies to the fit, not the unfitted measurements. The fit is the
  authoritative retention input; `chosen_p` is not a forced solver decision.
- Unsupported schema/metric, partial/missing data, malformed/nonfinite numbers,
  non-monotone q, unordered/duplicate knots or out-of-range p return the value
  error `InvalidInput`; read failure does too. `read_score` leaves output
  unchanged on error. Supplied invalid curves **never** trigger fallback.
  Valid curves that cannot satisfy the requested floors retain `NoPlan` or
  `SpeedFloor`. Absence alone enables the estimate fallback.
- `SolveResult::explain()` labels the source and prints distinct **quality-first**
  (highest quality at the requested quality floor, waiving the speed floor) and
  **speed-first** (highest speed at the requested speed floor, waiving the quality
  floor) counterfactuals, or their refusal. Memory/source/curve coverage limits
  remain in force. These advisory plans never replace the requested-floor plan.
- CLI: `vegajet autocut --score FILE [--explain]` consumes a curve;
  `autocut --explain` retains the estimate-only example. Neither executes cuts.
  Text and JSON explain identify source/counterfactuals. A file's `model.id` is
  provenance only: no content/quant/calibration identity, KLD or per-task gate is
  certified. Those checks and traffic curves remain execution-consumer work;
  this proposal must not unlock serving or `placement_ready`.

## Header and unit rules

All public headers have guards/pragma once and are tested independently, twice
included per translation unit, without HIP or runtime linkage by
`vj_contract_headers_test`. It also checks schema/type identity, appended op
ordinals, async signatures and value/exception coexistence. This verifies the
contract surface, **not** backend conformance, device parity or qualification.
`c_api.h` remains a separate unimplemented C ABI draft at its existing version.
Names ending `_bytes` are exact bytes; `_gbs` is decimal **GB/s**, never Gb/s.
Legacy Prediction size/vram_used/offload are decimal GB; tok_s is tokens/s,
bpw bits/weight, and prune/miss/quality/speed are ratios. Preserve the documented
kv_gb reference exception. Pack constants now have Bytes suffixes; old names
remain aliases with unchanged values. No planner math or pack schema changed.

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
