<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Universal IR: production implementation and parity plan

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

**Scope:** VJ-204 (critical path), VJ-205, VJ-208, VJ-209, VJ-201 and VJ-110.
**Source baseline:** `b962a2c43f026bc5d7e67f9a0a6b340792fb8a2f`.
**Status:** implementation proposal grounded in that tree, not implementation or rig evidence.
All line references below refer to that baseline. New files, types, flags, test targets
and commands explicitly labelled **proposed** do not exist yet.

## 1. Decisions, dependencies and acceptance

1. First execute an Ornith layer graph using **the oracle's existing kernels, packed
   weights, launch dimensions and numerical order**. Do not simultaneously replace
   kernels, alter quantization, change TP partitioning and replace the runner.
2. Keep the semantic graph separate from physical storage and dispatch selection.
   The same graph must support a slow CPU interpreter, existing optimized GPU
   bindings, and the draft descriptor VM. The VM is not a prerequisite for the
   first exact layer replay.
3. VJ-204 closes only after the entire Ornith path, not just a synthetic graph or
   one layer, passes 129/129 token parity and the performance gate. Intermediate
   byte comparisons are stronger diagnostics, not substitutes for that gate.
4. AutoPack, AutoCut and `fit` consume **one VJ-200 solver result**. Do not grow a
   second solver in the universal runner. Existing estimators are adapters until
   they are reconciled with VJ-200.
5. A cold expert is a placement decision; a pruned expert is a semantic change.
   They must never share a zero-expert sentinel or an ambiguous routing ID.
6. Unsupported layouts, missing kernels, absent scores and unqualified transport
   produce explicit errors, never identity ops, fabricated predictions or a quiet
   fallback that is reported as an IR success.

### 1.1 Required gates, not aspirational benchmark claims

| Task | Acceptance to preserve | Evidence required |
|---|---|---|
| VJ-110 | Flags default OFF; CI green | Default/opt-in build matrix; unchanged oracle output; staged-code inventory |
| VJ-204 | 129/129 parity; at most 1% performance loss | Full reference token dumps, exact-layer reports, matched golden performance JSON, ELF audit |
| VJ-205 | Logit cosine at least 0.9999 across four families | Full-vocabulary, teacher-forced logits against independent references; model and quant digests |
| VJ-208 | Measured tok/s within ±10% of plan | Forced-cold correctness plus measured activation shipping, unpack, compute and return costs |
| VJ-209 | At least two MoE models pass measured gates | Ornith plus conventional Qwen3-MoE, measured quality/speed, refusal and capacity-mode results |
| VJ-201 | At least 175 tok/s; cold start at most 60 s; prediction ±10% | Ornith reference rig; separate cache-miss and cache-hit timings; plan versus measured report |

Sources: `backlog/ISSUES_v3_SPRINT.csv:12-23`. Additional spec obligations remain:
AutoPack Ornith 129/129, a two-card 16-GiB-class Qwen3-30B-A3B load, and mixed-card
aggregate bandwidth at least 95% of measured sum (`docs/specs/AUTOPACK.md:47-51`).
AutoCut requires speed at least 90% of the quality-qualified fully resident
counterfactual; quality at least 98% of the BF16/Q8 reference, mean KLD at most
0.02, and no task drop over four points (`docs/specs/AUTOCUT.md:8-12,60-67`).
Measured speed must be within ±10% of prediction at two measured RAM bandwidths;
quality prediction error must be within 0.5 points after scoring exists.

Every changed kernel: **0 B private segment/scratch spill**; every rig job:
**0 UE / 0 DE delta in all six RAS blocks**. At most 1% throughput loss unless
explicitly approved by the owner (`AGENTS.md:12-18`). Use `--max-drop 1.0`, not
the regression tool's looser 2% default. A pack that changes weight values needs
quality evaluation as well as correctness tests. No new runtime ROCm dependency.

The critical dependency chain is contracts → VJ-204 → VJ-205 → VJ-209
(`docs/archive/masterplan/03_ROADMAP_v3_SPRINT.md:21-27`). VJ-201 follows VJ-200;
VJ-209 additionally waits for measured scores VJ-206, solver VJ-207 and CPU path
VJ-208. CPU-path development can proceed beside VJ-204 without modifying its math.

### 1.2 Prerequisites that are missing or ambiguous in this tree

* `AGENTS.md:8-10` requires `docs/CONTRACTS.md` and `CODEOWNERS`; neither is tracked
  at the inspected baseline. Before production code changes, land VJ-100/VJ-104
  and obtain lane ownership. Signatures in this plan are proposals for that
  review, **not permission to change frozen contracts**. Existing model and engine
  interfaces remain unchanged wherever possible.
* `AGENTS.md:17` names `scripts/privacy_audit.sh`, but the actual tracked audit is
  `tools/privacy_audit.sh`. Use the latter; fix the policy pointer separately.
  The full audit currently stops at `unexpected non-file: CLAUDE.md`: that tracked
  entry is a symlink, which the script rejects (`tools/privacy_audit.sh:38-40`).
  This is a pre-existing gate blocker, not a document privacy finding. Audit the
  new document separately and report the full-audit failure; do not modify an
  unrelated tracked link merely to force a green result.
* The model interface comment calls it a five-method contract, but the actual
  virtual surface includes `name()` (`core/model_interface.hpp:48-61`). Preserve
  the actual header, not its abbreviated description.
* Brief B3 requests a two-block VM and four-family correctness, while the actual
  draft has attention/FFN/**aux** entries and an MLA implementation. Keep the aux
  entry as an explicitly experimental correctness vehicle; reaching the brief's
  two-block resource target is a separate measured optimization, not a renaming.
* To avoid weakening “four families”, qualify the four existing structural
  families (DenseGQA, PureMoE, HybridGDNMoE, SparseMLAMoE), **plus** a gpt-oss
  MXFP4 case within PureMoE. If MLA remains a flag-only stub, report VJ-205 as
  incomplete for the structural four-family gate; do not count a second pure-MoE
  model as a completed MLA family. Obtain an explicit contract clarification if
  the owner intends a different acceptance matrix.

## 2. Current implementation: what can actually be reused

### 2.1 VJ-204 / VJ-205: IR, VM and model execution

| Source | Current behavior | Consequence |
|---|---|---|
| `universal_draft/core/universal_ir.hpp:8-16` | Fifteen abstract op kinds; four family tags; weight tensors have name, shape and disk type; ops have numeric value IDs, tags and launch hints | No activation type table, tensor-role binding, layer ID, state effects, explicit routing tuple or physical layout |
| `universal_draft/core/universal_ir.cpp:13-29` | Validates some metadata and tensor-role substrings; infers family from names | Not a schema-complete architecture parser; substring matching cannot establish semantics |
| `universal_draft/core/universal_ir.cpp:30-41` | Emits a repeating skeleton, including per-layer post-norm/quant; attention consumes `qkv` plus KV output; no embedding/output head or explicit attention output projection | Do not treat the skeleton as the Ornith graph; resolve Q after RoPE explicitly and import the actual residual/norm order |
| `universal_draft/core/emit_bytecode.cpp:29-71,94-125` | Binder callback supplies actual addresses; op/opcode checks and fused tags exist; AR must be host-decomposed | Useful descriptor infrastructure, but no real-model binder; local fused AR opcode is not cross-rank communication |
| `universal_draft/core/emit_bytecode.cpp:74-91` | Separate attention, FFN and aux opcode ownership | Preserve ownership checks and reject unsupported opcodes rather than falling through |
| `universal_draft/ops/vj_universal_vm.hip:278-335` | Ordered one-op launches provide inter-workgroup ordering; separate VM entries implement subsets | Not a safe arbitrary-length persistent interpreter; a host barrier is not a device-wide spin barrier |
| `universal_draft/ops/vj_vm_cpu.cpp:57-306` | CPU descriptor interpreter includes F32, packed GEMV, routing, GDN, attention, KV and combination cases | Reuse low-level reference routines, but add independent semantic-graph checks, real shapes and state fixtures |
| `universal_draft/core/tiny_execution.cpp:44-91,106-188,336-399` | Synthetic weights/data and private binding; executes bytecode and compares a separate tiny reference, including routing/state | Real numeric CPU coverage, not execution of model tensor payloads |
| `universal_draft/core/tiny_execution.cpp:403-539` | Small sharded execution with host reductions and wrong-slice negative control | Good collective test pattern; not production TP ownership or a throughput claim |
| `universal_draft/core/workspace_packer.cpp:9-24` | Checked interval placement, 256-byte local alignment and final arena alignment; graph overload assigns hidden-width F32 requests and attention scratch | Reuse interval packing, replace guessed buffer sizes and add event-completion lifetimes |
| `universal_draft/tests/test_plug_and_play_e2e.cpp:33-129` | Tiny metadata fixtures, budget/shard checks and synthetic numeric tests | These do not establish any real-model logits or 129-token reference parity |
| `tests/test_universal_vm_gpu.cpp:29-191` | Device microtests for descriptors using KFD; environment can return skip | Not end-to-end Ornith execution; successful CTest with a skipped GPU test is not evidence |
| `CMakeLists.txt:586-627` | `vegajet_universal`, four CPU test executables and GPU VM test already build from the draft | Extend these targets; avoid copying a second draft library |

The production model plugin is `models/ornith/ornith_model.hpp`, loader is
`models/ornith/ornith_loader.cpp`, graph emitter is
`models/ornith/ornith_runner.cpp`. `OrnithModel::load` classifies tensors, selects
attention/GDN shards and budgets KV/state (`ornith_loader.cpp:216-307`); it is
not a replacement for the live runner's packed-weight ABI. Its coarse graph
uses `ops::OpGraph` (`ornith_runner.cpp:20-150`), whose descriptors have dimensions,
rank and a weight name but no SSA buffers or state ownership (`ops/op_desc.hpp:40-52`).

The actual GPU oracle is `models/ornith/ornith_gpu.cpp`: live load/run begins at
line 949, kernel handles at 302-456, fused Q4-A8 upload at 469-505. It contains
important numerical and layout choices that a generic repacker must not silently
replace. It also **already has a serving engine**: `generate` at 9581-9608 and
`register_ornith_serve_engine` at 9639-9666. The “no streaming engine exists”
comment in `core/engine_factory.hpp:8-11` is stale; do not build a second worker
just because that comment says so. CPU-only registration is intentionally empty
at `ornith_gpu.cpp:88`.

### 2.2 VJ-110: oracle and fixtures

Existing layer capture writes selected stage boundaries for layer 0 and the GQA
layer (`ornith_gpu.cpp:3760-3778,4229-4241,4273-4279,4753-4760`); fixture generation
and its manifest are at `6187-6287`. Hidden-state dumping is at `7029-7068`.
These are useful capture points, not a complete every-layer, every-state trace.
The checked-in built-in reference is only a gated 32-token code sample, with a
32-token prose sample explicitly informational
(`models/ornith/ornith_golden.hpp:2-21`). It cannot prove the required 129/129.
VJ-105 must supply and freeze the exact 129-token/case manifest and legacy dumps;
the new wrapper must reject the built-in 32/32 as insufficient rather than silently
promote it to a full reference gate.
`docs/archive/TESTING_FRAMEWORK.md:19-58` describes CPU, module and full-commit tiers.
Freeze numerical behavior, not an imaginary absence of instrumentation.

### 2.3 VJ-208: existing host/offload primitives and limitations

* `core/moe_offload.hpp:5-24` describes expert-file staging/placement; arena pinning
  uses `mlock` (`core/moe_offload.cpp:678-733`), and `fetch` reads expert blobs
  (`1104` onward). This is **weight staging**, not hidden-state shipping with CPU
  execution and asynchronous GPU return.
* `core/offload/host.cpp:29-46,67-109,128-145` already has NUMA/pinning setup,
  AVX2 integer-dot unpack, scalar reference, CPU feature dispatch and worker rings.
  Extend it. Do not advertise AVX-512 as present. SIMD packing must agree with
  `Matrix` strides/format, not assume a contiguous source tensor.
* `core/offload/executor.cpp:14-46` tries hot/fetch/L2/L3 backends and can instantiate
  a CUDA tier; `end_step` adjusts frequency every eight steps (`48-59`). New AMD
  execution must select a CPU-only backend explicitly, not inherit CUDA environment
  fallback. `TableExecutor` consumes a fetched row synchronously (`90-100`).
* `models/ornith/ornith_offload.hpp:9-79` is an experimental **Down-only** path:
  hard-coded 256 experts, 48 layers and top-8; remaps cold IDs to a zero expert,
  downloads intermediate quantized activations and adds a CPU correction. Its
  comments require drained queues. This is neither generic full-FFN offload nor
  the future overlap protocol. Reuse its numerical test cases, not its indexing.
* `core/moe_lru_cache.cpp:50-137,210-250` implements admission, route-to-slot
  mapping, commit/pin/unpin and resize/rebalance. Slot residency/eviction is
  separate from semantic expert IDs; VJ-306's adaptive promoter must not become
  a hidden dependency of VJ-208.
* `core/kfd_runtime.hpp:280-359` exposes initialization, module loading, userptr
  pinning and synchronous/asynchronous **kernel dispatch**, plus blocking upload
  and download. `alloc_userptr_pinned` is at 334. There is no public asynchronous
  SDMA-copy completion API here. `mlock` alone does not establish a GPU mapping.

### 2.4 VJ-201 / VJ-209: planning, sharding, repacking and serving

* `core/sharder.cpp:10-48` implements largest-remainder apportionment, row snapping
  and expert splitting; attention/GDN helpers begin at `57` and `89`. Reuse these
  legal-unit boundaries, but validate capacities per rank after rounding.
* `core/quant_repacker.hpp:2-6` defines decoder/native pack concepts and the
  roofline intent; its implementation and registry are production host machinery.
  The draft's MXFP4 decoder is separate
  (`universal_draft/core/universal_quant.cpp:9-28`): 32 values in 17 bytes,
  exponent byte and split-nibble E2M1 payload. Register a validated bridge rather
  than introduce another incompatible decoder.
* `core/rig_planner.hpp:37-96` already has a metadata summary, **homogeneous**
  `RigSpec`, per-type decisions and a fit/offload estimate. It is not yet a
  heterogeneous VJ-200 quality/traffic/latency solver. `plan_rig` and draft
  `onboard::plan` cannot independently decide AutoCut policy.
* `core/model_interface.hpp:22-60` separates device-free load/graph emission from
  execution; preserve it. `core/engine_interface.hpp:48-56` is the streaming
  interface to preserve, including callback cancellation.
* `core/engine_factory.cpp:13-16` overwrites providers by architecture. Register
  exactly one dispatching provider per architecture; do not let static-init order
  decide between legacy and IR. `create` verifies a nonempty engine (`30-58`).
* `cli/serve_cmd.cpp:220-227` fills `EngineSpec` and creates the provider; it
  currently has model/architecture/GPU indices/TP/context/module directory, not
  AutoPack/AutoCut policy (`core/engine_factory.hpp:26-33`). This is the wiring seam.

## 3. Typed semantic graph (VJ-204 foundation, reusable by all tasks)

### 3.1 Format and ownership

Extend `universal_draft/core/universal_ir.hpp` in namespace `universal`; do not
serialize raw C++ objects, `std::variant`, pointers or `size_t`. The in-memory
schema is version 2. A canonical JSON **debug representation** is stored in
`graph.ir.json`; it is not executable input from an untrusted cache. Production
load reconstructs and validates the graph from GGUF metadata plus an approved
plan. Use fixed-width IDs and stable op strings in debug files.

Proposed core types (their complete declarations belong in the indicated header):

```cpp
using ValueId = uint32_t;
using WeightId = uint32_t;
using StateId = uint32_t;
using NodeId = uint32_t;
enum class DType { F32, F16, I8, I32, U32, Q8Blocks, Route, Effect };
enum class Storage { Input, Constant, Temporary, Persistent, HostPinned };
struct ValueDesc {
    ValueId id;
    DType dtype;
    std::vector<uint64_t> shape;       // specialized concrete dimensions
    std::vector<uint64_t> byte_strides;
    Storage storage;
    std::string debug_name;
};
struct WeightRef {
    WeightId id;
    std::string tensor_name;
    uint32_t source_type;
    std::vector<uint64_t> source_shape;
    uint64_t source_offset, source_bytes;
};
struct Node {
    NodeId id;
    int32_t layer;                    // -1 for embedding/head
    SemanticOp kind;
    std::vector<ValueId> inputs, outputs;
    std::vector<WeightId> weights;
    std::vector<StateId> reads, writes;
    OpAttrs attrs;                    // typed variant described below
};
struct Graph {
    uint32_t schema_version = 2;
    Family family;
    std::vector<ValueDesc> values;
    std::vector<WeightRef> weights;
    std::vector<StateDesc> states;
    std::vector<Node> nodes;
    std::vector<ValueId> inputs, outputs;
};
```

`SemanticOp` is the op set in §3.2. `OpAttrs` is a closed variant of
`EmbedAttrs`, `NormAttrs`, `LinearAttrs`, `RopeAttrs`, `AttentionAttrs`,
`GdnAttrs`, `RouterAttrs`, `ExpertAttrs`, `CollectiveAttrs`, `QuantAttrs`,
`ViewAttrs` and `NoAttrs`, not a string-keyed bag. `StateDesc` contains ID,
kind (`KV`, `GdnMatrix`, `ConvHistory`, `Position`, `Replay`), dtype, shape,
slot count and lifetime policy. Runtime sequence/slot IDs select a state instance;
weights and immutable graph may be shared, mutable state may not.

IDs refer to tables, never to addresses; ID 0 is an ordinary declared value,
not an implicit input/output sentinel. Each value has one producer or is declared
as an input/constant. Each node has a stable `(layer, role, ordinal)` debug key
that survives fusion via an origin list. Weight axes follow explicit GGUF
`ne[]` interpretation; record mathematical `[out,in]` versus disk axes instead
of reversing dimensions heuristically. Preserve tied embedding/head references.

Example debug node, after specialization to a tiny case:

```json
{
  "id": 17, "layer": 0, "op": "ExpertGateUp",
  "inputs": [12, 15, 16], "outputs": [18, 19], "weights": [31, 32],
  "attrs": {"top_k": 2, "expert_count": 4, "activation": "silu",
            "accumulation": "oracle", "route_order": "selected_slot"},
  "origin": ["0.ffn.gate", "0.ffn.up"]
}
```

Here 15 is IDs `[M,K]`, 16 is probabilities `[M,K]`; placement is not encoded by
changing either ID. The CPU interpreter can execute the node without device VAs.
No shape is inferred from its role string.

### 3.2 Minimum semantic op set and attributes

| Op | Inputs → outputs and checks | Required attributes/state |
|---|---|---|
| `Embed` | token IDs `[M]` → hidden `[M,D]` | vocabulary, source weight, tied-head mapping |
| `RMSNorm` | x `[M,D]`, optional residual → normalized `[M,D]` | exact epsilon, scale, norm domain, cast point; do not assume RMSNorm for LayerNorm models |
| `Linear` / `BiasAdd` | x `[M,K]`, W `[N,K]` → y `[M,N]` | bias optional, accumulation/order, explicit row/column axes and partial-sum status |
| `Split` / `Concat` / `View` | typed shape/stride transform | axis, ranges; checked alias lifetime; no implicit copying |
| `QKNorm` | Q/K per head → Q/K | separate weights/epsilon and Q versus K head counts |
| `RoPE` | Q/K and positions → rotated Q/K | rotary dimension, base, scaling/YaRN parameters, interleaved versus split-half, positional offset |
| `KVWrite` | K/V, positions, state → effect | page geometry, quant dtype, slot map, bounds; exactly one owner writes each page region |
| `AttentionGQA` | rotated Q, KV state and mask → context | Q/KV heads, head dims, scale, causal/sliding window, sink/bias semantics if present; state-write dependency |
| `GdnConv` / `GdnStep` / `GdnChunk` | projected streams/gates, conv/matrix state → mixed output and state effect | groups, heads, dimensions, conv width, gate transforms, checkpoint/replay order |
| `Router` | normalized x and gate W → IDs `[M,K]`, probabilities `[M,K]` | expert count, top-k, softmax/sigmoid policy, pre/post-top-k normalization, correction bias, deterministic tie break |
| `ExpertGateUp` | x, IDs, probabilities → gate/up `[M,K,F]` | gate/up expert axes; both tensors refer to identical semantic expert IDs |
| `ActMul` | gate/up → activated `[M,K,F]` or dense `[M,F]` | SiLU/SwiGLU or model-defined activation/clamp; rounding/quantization point |
| `ExpertDown` | activated, IDs → per-route outputs `[M,K,D]` | down weight, local shard range; **not** pre-summed completion-order output |
| `ExpertCombine` | per-route outputs, probabilities, optional shared output → `[M,D]` | selected-slot reduction order, exactly-once weighting, shared gate policy |
| `ResidualAdd` | two equal shapes → sum | operand order, dtype and cast; distinguish pre/post norm |
| `AllReduce` / `AllGather` | local partial → replicated/global value | group/rank layout, algorithm and deterministic accumulation order; TP1 identity only where proven |
| `Quantize` / `Convert` | typed float → quant payload plus scales, or cast | block size, rounding, saturation, scale dtype, asymmetric offset and packed layout |
| `FinalNorm` / `LmHead` / `Sample` | hidden → full or sharded logits → token | norm math, vocab offset, deterministic argmax ties and sampling seed/state |
| `AttentionMLA` | Q/latent/rotary streams → context | latent ranks, projection weights and latent cache layout; experimental until real logits pass |

`FinalNorm` and `LmHead` may canonicalize to `RMSNorm` and `Linear`, but retain
model-level debug origins. Sampling is a host step, not a fake GEMV output.
A physical `Barrier`/`EventWait` is introduced only after scheduling; do not emit
an arbitrary semantic `GridBarrier` for every layer.

The frontend must read every supported architecture's actual math: separate
Q/K/V and attention output projection, optional QK norm, optional shared experts,
router normalization, GDN versus GQA layer schedule, final norm and vocab head.
The current blanket post-norm/quant in the draft is **not** a specification.

### 3.3 Graph validation before packing or dispatch

Implement checked element/byte arithmetic; reject zero/overflow dimensions,
out-of-range IDs, duplicate producers, use-before-definition, cycles, incompatible
broadcasts, incorrect matrix axes, invalid top-k, and inconsistent expert axes.
Validate head counts/head dimensions and rotary dimensions per layer, not only
`hidden / heads`. Every state write has an effect edge; each reader must consume
the correct state version. Reject unsupported bias/window/activation semantics
rather than silently omitting them. Validate source byte ranges against tensor
payload extent before any mmap pointer is formed.

`Quantize` has two outputs (payload and scales); `Router` has two outputs; state
updates have explicit effect outputs. A single hidden-width output per op cannot
represent these. Reject sharding decisions that mix route-slot IDs with expert IDs.

## 4. Lowering, binding, workspace and first exact Ornith execution

### 4.1 Ordered passes and their contracts

The compiler is a sequence of pure, individually testable transformations:

1. **Parse metadata + resolve tensor roles.** `build_ornith_graph` reads the real
   loader's hparams/roles but emits full SSA and state effects. Required/optional
   roles are architecture tables, not global substring scans. No tensor payload
   reads during dry-run. Emit an error naming architecture/layer/role.
2. **Verify and specialize.** Bind `(M, context capacity, phase, slot geometry)`;
   materialize shapes for M=1, verify batches and prefill. The current draft's
   M restrictions (`universal_ir.cpp:14`, `workspace_packer.cpp:9`) are not universal
   model limits. Unsupported shapes must get a supported chunk schedule or fail.
3. **Choose layouts/quant policy.** Consume the approved VJ-200 plan. For the
   initial exact backend, use the oracle's existing packed blobs and scale planes
   unchanged. Record strides, padding, swizzle, block width, offset and alignment.
4. **Shard.** Apply row/column/head/group/expert ranges. Insert reductions after
   column-partial projections (attention output and FFN down where required),
   not a generic unconditional AllReduce once per layer. Shared experts keep their
   own TP policy. TP1 removes only true identity collectives.
5. **Recognize exact fusions.** AR→Residual→RMS→Quant;
   QKV→QKNorm→RoPE→KVWrite; Router/shared→GateUp→ActMul→Down. Match by def-use,
   exact attrs, dtype, single-use/alias checks and effects, not adjacent tags.
   Retain origin lists and an unfused debug mode. Fusion cannot change reduction
   order or discard a tensor needed by a debug tap. Ordinary attention output
   projection remains explicit even when fused into a larger launch.
6. **Schedule effects and resources.** Produce ordered GPU dispatch, CPU job,
   copy, collective and event-wait nodes. Host-to-device and cross-rank effects
   are not “implemented” by the local VM AR opcode. Prohibit device-wide spinning
   barriers whose participants exceed residency.
7. **Plan storage.** Derive intervals from scheduled uses and completion events;
   reserve persistent state, weights, host rings and transport scratch separately.
8. **Select kernel + bind args.** Resolve code object/symbol and ABI; validate
   shapes, rank-local ranges, alignment, grid/workgroup/LDS/split-K and resources.
   Fill pointers only after the plan is complete. Fail closed if no exact binding.
9. **Validate executable plan.** All reads initialized, all effects dominated by
   required waits, no cross-request state alias, every kernel audited, all copies
   within mapped regions, all outputs defined. Then allocate/upload/execute.

Proposed functions in `universal_draft/core/compiler.hpp` and small matching
implementation files (`validate.cpp`, `specialize.cpp`, `lower.cpp`):

```cpp
bool validate_graph(const Graph&, Diagnostic&);
bool specialize_graph(const Graph&, const StepShape&, Graph&, Diagnostic&);
bool lower_graph(const Graph&, const CompileOptions&, const PlacementPlan&,
                 LoweredPlan&, Diagnostic&);
bool validate_plan(const LoweredPlan&, Diagnostic&);
```

`Diagnostic` has code, layer, node, rank, role and message (no tensor contents or
private device identifiers). `StepShape` has phase, M, context capacity and slots.
`CompileOptions` has backend, fusion policy, oracle numerical policy and ISA.
`PlacementPlan` is the approved solver result adapted to graph IDs. `LoweredPlan`
contains layout records, scheduled steps, workspace requests, bindings and origins.
These definitions belong in `compiler.hpp`/`lowered_plan.hpp`; use an explicit
error return, not a “valid iff ops nonempty” convention for every stage.

Keep the current draft `Model lower_gguf(...)` API for its existing synthetic
consumers during migration; it must not be silently reinterpreted as this typed
schema. Add `bool lower_gguf_graph(const GgufFile&, const LoadOptions&, Graph&,
Diagnostic&)` in `compiler.hpp`, delegating to the reviewed architecture builder.
Migrate callers one test target at a time; remove the compatibility model only
in a later, separately reviewed API change.

Add `universal_draft/core/cpu_interpreter.{hpp,cpp}` with
`bool interpret(const Graph&, CpuBindings&, CpuState&, CpuTrace*, Diagnostic&)`.
`CpuBindings` maps declared graph inputs and weight IDs to typed host spans and
validated packed-layout views. `CpuState` owns slot-indexed KV/GDN/conv storage;
`CpuTrace` receives the same node-origin keys as the GPU trace. Every op validates
its spans before execution. Use scalar, explicitly ordered implementations as
the semantic reference, selectively reusing checked decoder helpers from
`vj_vm_cpu.cpp`, not its device descriptor binding. Implement the whole supported
tiny-layer op set, including embedding/head, projections, attention masks, router,
shared/routed FFN and recurrent state; reject an unsupported op, never return its
input unchanged. The CPU evaluator is slow by design and never opens a device.

### 4.2 Kernel registry and executor

Add `universal_draft/core/kernel_registry.{hpp,cpp}` and
`universal_draft/core/executor.{hpp,cpp}`. Keep the existing descriptor VM intact
while building the independent dispatch backend. Proposed boundary:

```cpp
struct KernelKey { SemanticOp op; Backend backend; uint32_t layout_id;
                   Phase phase; uint32_t numerical_policy; };
struct KernelBinding {
    std::string module, symbol;
    uint32_t abi_version, kernarg_bytes, alignment;
    LaunchShape launch;
    std::vector<NodeId> origins;
};
bool select_kernel(const LoweredNode&, const KernelCatalog&,
                   KernelBinding&, Diagnostic&);
bool bind_kernel_args(const KernelBinding&, const BindingContext&,
                      void* args, size_t capacity, Diagnostic&);
bool execute(const ExecutablePlan&, ExecutionContext&, TraceSink*, Diagnostic&);
```

`KernelCatalog` owns audited `kfd::LoadedKernel` handles, code digests and legal
shape predicates. `BindingContext` resolves weight/value/state IDs to mapped
allocations for one rank/slot. `LaunchShape` contains grid, workgroup and dynamic
LDS. `ExecutablePlan` owns immutable bindings and arg templates; `ExecutionContext`
owns runtime, sequence state, scratch, events and cancellation state. Arg blocks
use explicit ABI PODs plus `static_assert` size/offset tests; never memcpy `Node`.

Initial catalog entries reuse modules in `docs/archive/TESTING_FRAMEWORK.md:8-15`:
`vj_ornith_ar`, `vj_ornith_gemm`, `vj_ornith_attn`, `vj_ornith_moe`,
`vj_ornith_moe_m1`, `vj_ornith_vocab`. Build a checked-in symbol/ABI table from
the actual `ornith_gpu.cpp:302-456` handle set and its load calls; use exact
existing symbols, never generate a symbol by concatenating an op name. Reuse
kernel arg declarations under `ops/kernels/`; if a POD currently lives inside the
oracle, duplicate only the immutable ABI declaration into a reviewed shared
header with static layout tests, not the numerical orchestration code.

For VM-backed entries, bridge `DescriptorBinder` in
`universal_draft/core/emit_bytecode.hpp:11-16`; preserve validation in
`emit_bytecode.cpp:50-70`. Upload the descriptor and auxiliary POD payloads to
GPU-accessible allocations; CPU addresses in tiny tests cannot be copied to a
GPU descriptor. Use `plan_device_segments` and ordered dispatch boundaries;
never dispatch a host-only barrier to a device kernel. Preserve descriptor ABI
version separately from graph schema and cache schema.

Resource targets for a future two-entry VM remain per B3: text below 24 KiB,
at most 64 VGPR and zero spill. Do not add all GDN/MLA/CPU-copy handling to a
single giant device switch merely to satisfy the name “two-block”. During VJ-204,
exact optimized-kernel bindings may be enabled while VM lowering stays opt-in;
this closes the real-model IR runner, **not** the final zero-model-specific-kernel
migration. Record that remaining B3 work explicitly. Default selection changes
only after the full performance gate.

### 4.3 Workspace planning that matches execution

Retain interval packing in `workspace_packer.cpp:9-14`, replace its graph-overload
request derivation at `16-22`. Add:

```cpp
bool derive_buffer_requests(const LoweredPlan&, const StepShape&,
                            std::vector<BufferRequest>&, Diagnostic&);
bool plan_memory(const LoweredPlan&, const MemoryBudgets&,
                 MemoryPlan&, Diagnostic&);
```

`MemoryPlan` records allocation class, rank, offset, bytes, alignment, birth event,
last-consumer completion, alias group and persistent owner for every buffer.
Calculate bytes from dtype/block geometry and padded strides, not `hidden * 4`.
Separate Q/K/V widths, intermediate FFN size, selected-expert dimension, router
IDs/probabilities, split-K partials, KV scratch, logits and collective flags.

* Weights and `.vjpack` offsets are immutable, with stable tensor/rank mapping.
* KV pages, GDN matrix/conv history, replay/checkpoints and position counters
  persist across steps. They are never interval-colored against transient values.
* A debug output stays live through the trace download completion. Cold input
  stays live through D2H completion and CPU consumption; cold result through H2D
  completion and GPU combination. Reuse at host enqueue time is a use-after-free.
* Local scratch is at least the existing 256-byte alignment; DMA/cache regions
  follow their own stronger requirements. Round final arenas, pack shards and
  pinned slot regions to their recorded alignment (pack shard alignment 2 MiB).
* Budget weights + exact scratch + KV/state + code/kernargs/signals + transport
  buffers + reserve **per card**. Uneven BW partitioning does not excuse a card
  exceeding capacity. Feed exact memory requirements back to the shared solver;
  use a bounded, deterministic re-plan, fail if no feasible fixed point.
* CPU tests walk every lifetime boundary, inject overflow/aliases, and prove
  no simultaneously live overlapping ranges except approved views.

### 4.3a Schema-2 GPU binding — done in branch `p/ir-gpu-bind`

`ir/gpu/bind.{hpp,cpp}` lowers validated schema-2 `Graph` without changing the
frozen SDK or legacy `Model`/`Op` contract. `Program` is compiler-owned in-memory
state, not an untrusted executable serialization. It contains arena-relative SSA
allocations, VM descriptors, nested ABI records, relocations and ordered kernel
segments; no device addresses are persisted.

**Memory plan:** 256-byte alignment, inclusive node lifetimes, first-fit reuse
only after the previous live interval ends. View aliases extend their root's
lifetime; graph outputs survive through completion. Inputs, weights and checked
host-gathered embeddings are pinned for the invocation. Nested descriptors, FP16
KV conversion buffers and packed-weight planes occupy appended persistent space.
Bounds, overflow, live overlap and optional `max_arena_bytes` are checked. This
is not an optimized cache/residency planner: each invocation uploads all weights,
logical F32 weights are retained with packed overrides, and auxiliary scratch is
not yet lifetime-recycled.

| Schema-2 operation | Existing VM selection |
|---|---|
| Embed / View | Checked external-token/immutable-weight host gather / contiguous zero-copy alias |
| F32 Linear | `GemvF32`, one descriptor per token |
| Explicit packed Linear override | `QuantizeF32`, then `GemvQ8Dp4a` or `GemvQ4A8` |
| RMSNorm, including Q/K normalization | `RmsF32` on flattened leading axes |
| RoPE | `QkNormRopeKv` with `SkipRms`, patched external position per token |
| AttentionGQA | Two `ConvertF32ToF16`, then per-query `FlashDecodeGqa` / `VjVmFlashDesc` |
| MoERouter | `MoeRouterTopK`; selected-top-k normalization or full-top-E softmax with extra scratch for unnormalized selection |
| ExpertLinear gate/up | `MoeGateUpF32` / `MoeF32Desc`, duplicate projection in an explicit second scratch plane |
| ExpertLinear down | `MoeDownF32`, unit-mixture single-slot descriptors; real routing probabilities applied exactly once later |
| ExpertCombine | `MoeExpertCombine` |
| SwiGLU ActMul, residual, ordinary last-axis Bias | `ActMulF32`, `ResidualAddF32`, per-vector residual for Bias |

`BindOptions::packed_weights` explicitly supplies **VM layouts**, not GGUF IDs or
native-repacker layout guesses: contiguous signed Q8 or signed low-nibble-first
Q4, FP16 scales per row/32, columns a multiple of 32. Preparation verifies their
dequantization equals the logical F32 weights. Opting in also selects lossy Q8
activation quantization. Schema 2 still has only F32/U32/Effect dtypes; standalone
Quantize lacks layout/attributes and is refused, while inserted activation
Quantize descriptors are fully specified.

**Explicit refusals:** standalone Softmax/SiLU/Quantize; legacy QKNorm nodes
(use schema-2 RMSNorm); Q4DOT8 activation packing; source-native MXFP4/IQ; effects,
persistent state/paged KV writes, AllReduce, MLA, SSM/GDN and legacy MoEFFN;
attention sinks/windows; GPT-OSS activation/routed Bias; nonexternal Embed sources
or RoPE positions; partial/interleaved/scaled RoPE, theta other than 10000 or
non-power-of-two head width/>256; GQA width >256; nonrepresentable VM integer
shapes. Unsupported graphs fail before GPU submission, never silently skip work
or fall back to CPU. Source-native GPT-OSS parity remains blocked.

**Precision boundary:** GQA requires explicit `allow_f16_kv=true`, because the
existing flash ABI has FP16 KV only. The planned-memory oracle executes each
node with `ir/cpu.cpp` semantics and exactly matches direct CPU logits. A second
test executes the actual relocated VM descriptors against an independent SSA
interpreter with explicitly rounded FP16 KV:

| CPU fixture | VM vs all-F32 max abs | VM vs FP16-KV reference |
|---|---:|---:|
| Synthetic dense | 4.66704e-5 | 5.96046e-8 |
| Dense | 0.00108057 | 8.34465e-7 |
| Qwen | 0.000429094 | 4.02331e-7 |
| Qwen3 MoE | 0.000403583 | 3.57628e-7 |
| Mixtral | 0.000365436 | 4.76837e-7 |

Dense exceeds 1e-3 against all-F32; it is **not** relabeled as passing that gate.
Tests additionally cover repeat invocation input/position changes, packed GEMV
against an independently rounded-activation projection, router ties and both
normalization policies, odd widths, retained aliases/outputs, overlap/bounds,
budget and unsupported-operation refusals.

`ir/gpu/exec.{hpp,cpp}` is gated by `NOT VEGAJET_CPU_ONLY`. It uses existing KFD
arena/upload/dispatch/download methods, checks zero private segment, launches
one descriptor synchronously (enough flash groups for all heads), and checks
status before consuming outputs. A fixed caller-arena allocation is reused;
failures poison the executor, requiring drain/runtime teardown before arena
reuse, not rollback of potentially in-flight memory. The caller exclusively owns
the runtime/arena. No generation loop, TP or serving CLI integration is claimed.

**Verification / exact next step:** build `test_ir_gpu_bind_cpu` with `-j2`, then
`ctest --test-dir build-lane -R '^ir_gpu_bind_cpu$' --output-on-failure`.
GPU-enabled executor/test sources are also checked using C++17 host
`-Wall -Wextra -Wpedantic -Werror -fsyntax-only` without the CPU-only macro.
`hsaco-upstream-gfx906` was attempted but cannot configure here: no
`clang-offload-bundler`, and installed clang 18 is below the lane's >=19 minimum.
No device execution/resource/performance/ECC evidence is inferred from host tests.

Next run **J5a immediately after J5** in `ops/rig_jobs/MANUAL_RUN.sh` (also queued
in VJ-204.sh as `VJ-204-ir-bind`): `test_ir_gpu_bind` on one card through
`q --cards 0`. Its two synthetic dense invocations need no model and add no
user environment variables beyond `VEGAJET_MODEL_PATH` / `VEGAJET_ROCM_PATH`.
Pass: finite logits, max absolute error <=1e-3 vs CPU for an all-FP32 dense FFN
and additionally a dense transformer with explicitly FP16 KV (two runs each);
preserve queue/ECC output. Real-model adapters/parity and missing kernel semantics
remain before VJ-204/205/209 completion; VJ-209 also needs the cold backend adapter.

### 4.4 Fastest path to the first bit-exact parity result

Do **not** begin with a new universal GEMM. Use a golden-stage adapter:

1. Pin the oracle commit, build flags, modules, token input and all run flags.
   Capture existing layer-0 GDN+MoE and GQA fixtures, including packed weights.
2. Add `tests/test_ir_layer_gpu.cpp` (**proposed**) which loads those bytes into
   KFD allocations, constructs one typed layer graph, binds the existing kernels
   and compares every named output to the fixture. The first target is M=1 on
   one card, no pruning, no cold experts, no draft and no changed quant layout.
3. Validate norm/quant bytes first, then projection, GDN or GQA, router IDs/weights,
   expert mid/down, residual, and next-layer input. Match oracle fusion boundaries
   before comparing finer unfused operations; fused and unfused math may round
   differently even if mathematically equivalent.
4. Expand capture to a typed manifest and all layer boundaries with a small,
   default-disabled trace hook. Replay a chosen layer with the **oracle input and
   pre-state**, compare post-state too. Teacher forcing prevents an earlier
   token error from poisoning every subsequent layer.
5. Add embedding/final norm/head and replay the whole stack at TP1. Then use the
   same rank layouts and reduction schedule as the oracle at TP2/TP3; start with
   the first divergent rank before debugging the collective.
6. Expand M through 1, 5, 16, 128, 512; exercise long-context page transitions,
   GDN state advance/reset and verification/replay. Preserve tree/draft behavior
   before claiming parity for those modes; keep unimplemented modes disabled.
7. Run the actual reference sequence gate, then performance. Only now evaluate
   replacing any catalog entry by the generic VM one at a time.

A layer-capture-only test is an intermediate milestone. The final 129/129 gate
must exercise loading, graph construction, state evolution, sampling and output.

## 5. Task-specific implementation contracts

### 5.1 VJ-110 — freeze the oracle; flags and controlled staging

Add `docs/plan/ORNITH_ORACLE.md` and an artifact manifest with source commit,
compiler/build options, module hashes, model digest, tokenizer metadata, exact
input IDs, generation settings and numerical environment. Keep weights and
activation dumps out of git. Record the **actual** oracle kernel choices, including
M-dependent paths. A stale benchmark label must not stand in for these choices.

Proposed CMake options, all default OFF:

* `VEGAJET_ENABLE_IR_RUNNER`: compile experimental real-model IR dispatch.
* `VEGAJET_ENABLE_IR_VM`: permit generic descriptor VM bindings.
* `VEGAJET_ENABLE_AUTOPACK_SERVE`: allow the VJ-200 plan/cache loader in serving.
* `VEGAJET_ENABLE_AUTOCUT`: compile graph-level placement/pruning.
* `VEGAJET_ENABLE_CPU_COLD`: compile the activation-shipping path.

Proposed explicit runtime `--engine legacy|ir`, default `legacy`. Reject `ir`
when not compiled; report the selected backend in each result. Do not overload
an old experimental environment variable with a different meaning. Staged
sidecar imports need base commit, file inventory, diff review and test evidence;
a file named READY or an old handoff report is not new-tree evidence.

Leave `ornith_gpu.cpp` monolithic. Allowed edits are narrow backend selection or
trace/provider seams, independently reviewed and default-disabled; no math,
layout or scheduling cleanup. Prefer a wrapper outside it. Trace hooks must
first reproduce the old output byte-for-byte; never regenerate golden data from
the candidate to make a test pass. CI builds default and opt-in combinations.

**Done in branch `p/vj110` (CPU/source-freeze scope):** the legacy file is
byte-unchanged and pinned by `tools/oracle_freeze.sha256`, checked by the unconditional
`vj110_oracle_freeze` ctest plus negative contract fixtures. The 21-ref classification,
complete commit inventories, scoped import provenance and verification commands are
in `VJ110_STAGED_BRANCHES.md`. Five default-off build options expose independent
FP/DFlash, host-Q4, tree-plan, rank-timing and DOT8 reference sidecars only; none links
into production inference. `ORNITH_ORACLE.md` describes owner-reviewed hash updates;
`oracle_artifact_manifest.json` distinguishes the recorded source/CPU build from
uncaptured hardware artifacts.

**Exact next step:** the owner captures the frozen oracle's real module/model/tokenizer
hashes, exact input IDs, generation settings, numerical environment and M-dependent
kernel selections on the rig before claiming GPU numerical-oracle reproducibility.
VJ-204/205 own production IR integration. Historical runtime/server safeguards require
review in their current owning lanes, not replay into the frozen oracle. No hardware
parity, performance or ECC result is claimed by this CPU-only lane.

### 5.2 VJ-204 — Ornith frontend and engine adapter

Add `models/ornith/ornith_ir.{hpp,cpp}` for metadata-only graph construction:

```cpp
bool build_ornith_graph(const GgufFile&, const LoadOptions&,
                       universal::Graph&, universal::Diagnostic&);
```

Translate `OrnithModel` roles and hparams; do not infer layers by a fixed
`layer % interval` when per-layer metadata exists. Represent the convolution
history, GDN recurrent matrix and replay state explicitly. Separate routed and
shared expert branches and reproduce the oracle's placement of weights/gates.
Use `ornith_loader.cpp:231-307` as a shape/shard cross-check, not authority to
change oracle partitioning in the first parity PR.

Add `models/universal/universal_engine.{hpp,cpp}`. Implement `IEngine` methods
unchanged (`core/engine_interface.hpp:48-56`) and a device-free
`models/universal/universal_model.{hpp,cpp}` adapter implementing every existing
`VegaJetModel` virtual, including `name()`. Proposed factory:

```cpp
bool create_universal_engine(const serve::EngineSpec&,
                             const UniversalServeOptions&,
                             serve::EngineHandle&, std::string* err);
```

`UniversalServeOptions` is a new sidecar configuration with engine mode,
pack/cache policy, AutoCut mode and score path. Contract review decides whether
`EngineSpec` holds it or whether one outer provider captures it; do not add pure
virtual methods to `IEngine`. The legacy provider stays selectable; the dispatch
provider registers once, and only its create function may open the runtime.

Start single-sequence; preserve tokenizer/chat formatting, EOS, callbacks,
cancellation and teardown. Each generated token must correspond to completed
state updates. Reject unsupported continuous batching rather than alias sequence
state or claim a batch engine exists. Later implement `sched::BatchEngine`
with per-request slot tables and graph specialization. Dry-run never opens KFD.

### 5.3 VJ-205 — family adapters and MXFP4 without false support claims

Add `models/universal/family_schema.{hpp,cpp}` containing checked metadata/tensor
role tables and `models/universal/dense_ir.cpp`, `moe_ir.cpp`, `gpt_oss_ir.cpp`,
`mla_ir.cpp`. They register semantics, not new model-specific HIP files.

```cpp
bool build_family_graph(const GgufFile&, const LoadOptions&,
                        universal::Graph&, universal::Diagnostic&);
bool register_mxfp4_decoder(quant::DecoderRegistry&, std::string* err);
```

The decoder bridge belongs in `core/quant_mxfp4.{hpp,cpp}` and uses the existing
registry's actual callback ABI after contract review. Do not change the on-disk
type number by guessing from enum order. Validate GGUF type-ID mapping and
block bytes against the reader/registry. Add fixed independent reference vectors
for every exponent/sign/nibble position, zero and signed zero, tail rejection,
nonfinite/reserved scale behavior and malformed lengths. The draft's
`ldexp(1, exponent-127)` and 17-byte block are implementation evidence, not proof
of all special-case upstream semantics. Resolve those cases against the canonical
format reference before registering support.

For initial gpt-oss correctness, decode MXFP4 losslessly to F32 for tiny CPU
layers; for real GPU use either source-preserving native kernels or a validated
lossless expansion with correct memory cost. A generic Q4 re-quantization is not
lossless MXFP4 support. Preserve model-specific attention windows/sinks, biases,
activation variant/clamping, router policy and rope metadata from the actual
fixture. Reject any unimplemented feature with its layer/role. Expansion to Q8
cannot invent source precision; an optional lossy repack needs its own evaluation.

Qualification matrix:

| Family / model class | CPU prerequisite | Rig prerequisite |
|---|---|---|
| DenseGQA, Llama/Qwen dense | Tiny multi-layer attention+FFN, causal mask, tied head | Full logits versus pinned independent reference |
| PureMoE, Qwen3-MoE | Top-k ties, shared branch if present, expert axes, no double weighting | Logits plus forced expert routes |
| HybridGDNMoE, Ornith | GDN conv/matrix state, mixed GQA schedule, replay | VJ-204 129/129 remains mandatory |
| PureMoE, gpt-oss MXFP4 | Independent blocks plus model-specific attention/FFN semantics | Full source-quant reference logits, cosine at least 0.9999 |
| SparseMLAMoE | Latent projection/cache/state and masking reference | Real MLA logits; stays experimental until this passes |

Compare the complete vocabulary at fixed token positions, not just argmax or a
small top-k. Record maximum/mean error alongside cosine; nonfinite or zero-norm
unexpected vectors fail. A dummy tensor-name fixture cannot satisfy this table.
Add `agent/ONBOARD_MODEL.md` with the role-table registration, required op/attrs,
shape/state checks, CPU fixture, independent logits reference, catalog bindings
and exact qualification commands. Onboarding must require no new model-specific
HIP file; an unsupported semantic op becomes a reviewed shared op first. This is
the concrete onboarding deliverable required by `docs/archive/briefs/B3_universal_ir_codex.md:10`.

### 5.4 VJ-208 — full cold-expert path, rings and asynchronous transport

**Fixed-slot adapter done in branch `p/vj208` (stacked on `p/contract`, PR #6).**
`core/offload/cpu_ring_backend.{hpp,cpp}` implements the frozen
`cut::OffloadBackend` without public-header changes. One persistent FIFO worker
runs the existing full `cold::ffn`, with scalar/AVX2/AVX-512 dispatch unchanged.
Fixed page-aligned mlock-backed input/output slots and queue metadata are allocated
once; full slots return `Busy`, never grow or overwrite. This adapter uses its
own arena because `cold::PinnedRing` exposes only FIFO push/return, not the
lease-addressed input+output storage required by the contract. Weight views are
borrowed and validated at fill; they are not copied into activation slots.

Host F32 input is copied into its slot at acceptance. Input+output must fit
`slot_bytes`; dimensions, packed extents, dtype, device/address kind, alignment,
overflow, and aliasing are checked before issuing a ticket. Issuer/generation
checks reject foreign/stale leases. A single mutex serializes client calls,
allowing a client thread pool beyond the public externally-serialized minimum.
Timeout is not cancellation; terminal success/failure retains the slot until
explicit release. Terminal ticket history survives slot reuse as required by
Transport semantics (small records grow until destruction, payloads do not).
FFN scratch still uses owning vectors: this is not allocation-free execution.

The default return is host memcpy only. Optional once-only arena registration
hooks and a worker-thread `return_copy` hook provide integration seams, not GPU
support claims. Copy true means destination visibility, not mere submission;
false/throw fails the ticket, without silent fallback or automatic retry. Hooks
must retire any outstanding source access before returning/throwing. Destructor
drains the worker before unregistering/unlocking; registration failure refuses
construction, and partial registration rollback belongs to the failing hook.

`tests/test_cpu_ring_backend.cpp` and `cmake/lanes/vj208.cmake` cover lifecycle,
FIFO ordering, deterministic pending/backpressure, thread-pool submissions,
all three quant formats versus scalar FFN across available ISAs, non-square
hidden/intermediate-width FFNs, invalid leases, double release, overflow,
malformed buffers/weights, registration/copy failures
and repeated terminal waits, pinning refusal without pageable fallback, and
drain-before-unregister. Release CPU tests pass (3/3 including `cold_unpack` and
`cold_spill`). A separate GCC Debug build with `-fsanitize=thread
-fno-omit-frame-pointer -g` passes `cpu_ring_backend` under
`setarch x86_64 -R ctest --test-dir build-vj208-tsan -R '^cpu_ring_backend$'
--output-on-failure` (1/1). Without ASLR disabling this host's TSan runtime fails
at startup with `unexpected memory mapping`; this is not a race-clean result.
TSan intercepts mlock as a successful no-op, so only its pin-refusal subtest is
explicitly skipped there; the ordinary build verifies actual mlock refusal.
AVX-512 is unavailable on this host and is explicitly skipped in both builds.
ASan/UBSan with `ASAN_OPTIONS=detect_leaks=1` also passes `cpu_ring_backend`.
ASan likewise intercepts mlock/munlock as successful no-ops; this test executable
alone overrides those symbols with direct Linux syscalls in address-sanitized
builds, preserving the real zero-memlock-limit refusal check. The child accepts
only the backend's specific mlock failure, not an unrelated runtime error.
Release `cpu_ring_backend`, `cold_unpack` and `cold_spill` remain the CPU gate.

**Exact next step / rig blocker:** approve the stacked contract, then supply a
reviewed KFD register-borrowed-arena adapter and real SDMA completion qualifier.
The current runtime exposes `alloc_userptr_pinned` (allocation, not registration
of this arena), and blocking upload/download, not a public SDMA queue API.
`ops/rig_jobs/VJ-208.sh` is a fail-closed job list requiring the external
`VJ208_RIG_HARNESS` and `VJ208_GOLDEN` artifact; its mode contracts specify
once-only KFD registration, 10,000 FFNs/wraps/Busy/failures, real SDMA visibility,
GB/s versus golden, 129/129 strict parity and zero ECC deltas. No GPU, real SDMA,
strict CPU/GPU parity or performance qualification was observed on this CPU host.

**CPU subset done in branch `w2/cold-unpack`.**
`core/offload/cold_executor.{hpp,cpp}` provides a borrowed row-major tensor view,
scalar-reference and CPUID/OS-state-dispatched AVX2/AVX-512 dequant-dot for Q4_K,
Q8_0 and Q4_0, and a complete gate/up/SwiGLU/down FFN. `MoeOffload` stages
opaque expert bytes without a quant tag; the existing synchronous CPU executor
uses Q4_0/Dot8Iq3Sub32, so callers must select actual per-tensor GGML types, not
infer a type from the file or repacked GPU payload. This sidecar does not change
that executor's int8 activation boundary or any frozen interface.

Scalar accumulation uses double; SIMD uses bounded 1024-element FP32 partials
then double reduction. Dot tolerance is `2e-5 * sum(abs(weight * activation))`
for finite non-overflowing inputs (plus test absolute floor `1e-8`). FFN tests
propagate this bound through 1.1-Lipschitz SiLU and the down projection, rather
than using relative error near cancellation zeros. No strict GPU parity is claimed.
The AVX-512 target compiles without global ISA flags and skips execution on CPUs
without avx512f. `vj_cold_bench` reports compressed-weight and weight+activation
GB/s separately; these are CPU/cache measurements, not SDMA bandwidth.

The bounded `PinnedRing` owns mlock'ed pages and refuses pinning failure. A full
FIFO returns backpressure; failed/throwing synchronous return callbacks retain
the head for retry. A successful callback means the return copy has completed;
no slot is recycled on mere submission. This is a single-threaded host primitive,
not KFD registration, device visibility fences or asynchronous overlap. FFN uses
owning vectors; preallocated scratch/worker integration remains future work.
CPU tests and benchmark are registered in `cmake/lanes/cold_unpack.cmake`.

**Exact rig follow-up (not run here):** build the CPU lane on the rig and run
`tools/rig_queue.sh --cards 0 -- build-lane/vj_cold_bench`, then
`tools/rig_queue.sh --cards 0 -- build-lane/test_cold_unpack`; save queue JSON and
ISA/BW output. Run the latter on an avx512f host as well (no SKIP permitted for
that ISA qualification). After the approved KFD return adapter exists, register
the ring once, perform 10,000 gate/up/down requests with at least two ring wraps,
force queue-full and failed-copy retries, and compare returned unweighted
per-route outputs against scalar before oracle-order combination. Record H2D
completion-before-reuse and unchanged 129/129 parity, <=1% performance regression,
and zero ECC deltas. There is deliberately no invented SDMA executable/claim in
this CPU-only branch; that adapter and its rig harness remain outstanding.

Add `core/offload/cold_executor.{hpp,cpp}` and
`core/offload/activation_ring.{hpp,cpp}`; extend `host.{hpp,cpp}` for unpack/
compute feature dispatch and `executor.{hpp,cpp}` for an explicit CPU-only policy.
Keep existing `MoeOffload` file staging usable behind a separate interface.

Graph-side placement table:

```cpp
enum class ExpertPlace { HotGpu, ColdCpu, Pruned };
struct ExpertKey { uint32_t layer, expert; };
struct ExpertPlacement {
    ExpertKey key;
    ExpertPlace place;
    uint32_t owner_rank, packed_layout;
    uint64_t weight_offset, weight_bytes;
};
struct RouteBatch {
    uint64_t request, step, generation;
    uint32_t layer, rank, m, top_k;
    const int32_t* ids;
    const float* probabilities;
};
```

Hot/cold split is computed from measured statistics at load, not from slot
availability halfway through a token. A pruned model first applies a measured,
versioned routing-mask/remapping policy, with its own normalization rules;
physical hot/cold placement happens **after** that semantic routing decision.
Keep original IDs for trace output. Never route a cold expert to a zero matrix
and forget its correction.

Proposed host API:

```cpp
bool ColdExecutor::initialize(const ColdConfig&, const PackedExpertTable&,
                              kfd::Runtime&, Diagnostic&);
bool ColdExecutor::enqueue(const RouteBatch&, const DeviceActivation&,
                           ColdTicket&, Diagnostic&);
PollResult ColdExecutor::poll(ColdTicket&, DeviceExpertResults&, Diagnostic&);
bool ColdExecutor::drain(Diagnostic&);
```

`ColdConfig` specifies bounded slot count, maximum M/K/D/F, permitted CPU ISA,
NUMA/worker affinity and timeouts. `ColdTicket` includes slot, generation and
completion handles. `DeviceExpertResults` exposes `[M,K,D]` slots plus readiness,
not a pre-summed correction; `PollResult` distinguishes pending, complete, failed
and cancelled. `PackedExpertTable` owns gate/up/down layouts and validated byte
ranges for all cold experts; it is not a pointer into an evictable temporary row.

Add `core/offload/transport.{hpp,cpp}` and approved KFD implementation changes in
`core/kfd_runtime.{hpp,cpp}`. **Proposed**, not an existing SDMA API:

```cpp
struct CopyTicket { uint64_t id, generation; };
bool enqueue_copy(uint32_t rank, uint64_t dst_va, uint64_t src_va,
                  uint64_t bytes, CopyTicket&, Diagnostic&);
PollResult poll_copy(const CopyTicket&, Diagnostic&);
bool wait_copy(const CopyTicket&, uint64_t timeout_ns, Diagnostic&);
```

The transport is owned by runtime, with explicit mapped-buffer bounds, queue
capacity, submit ordering, completion signals, timeouts and teardown. Start with
a blocking-copy implementation **labelled blocking** for correctness. Real SDMA
queue/packet submission and dependency fences require the KFD lane's contract
review. Do not claim async overlap or planner performance until actual SDMA and
completion instrumentation exist. Chunking and bounds must preserve the existing
4-MiB maximum transfer discipline noted in `kfd_runtime.hpp:6`.

Ring protocol (fixed-size metadata cache lines, fixed preallocated payloads):

```text
FREE → RESERVED → D2H_PENDING → CPU_READY → CPU_RUNNING
     → H2D_PENDING → GPU_READY → CONSUMED → FREE
                           ↘ FAILED / CANCELLED → drain → FREE
```

* At initialization allocate/prefault/NUMA-bind/pin all payloads and register GPU
  mappings once using runtime userptr support. Both pinning and mapping must
  succeed. Metadata atomics use acquire/release; HSA/SDMA visibility uses the
  required device/system fences, not C++ atomics alone. Align cache lines to
  prevent producer/consumer false sharing. Reserve a generation per reuse.
* GPU router produces the original IDs/probabilities. Partition routes into hot
  and cold work lists without changing selected-slot order. If no cold route,
  skip copies entirely. D2H ships each needed token input once plus compact
  route metadata, not one full expert weight blob per miss.
* CPU workers execute **gate + up + activation + down** for full cold experts in
  the same approved packed formats. The Down-only legacy adapter is an initial
  diagnostic/fallback, not completion of this task. Avoid per-token heap allocation,
  mmap, mlock, expert file reads or thread creation. If RAM cannot hold the table,
  refuse this mode; an Engram/disk tier is a separately measured capacity path.
* Extend scalar and AVX2 unpack first; add isolated target-specific AVX-512
  functions and runtime CPUID/OS-save-state checks. Do not compile the whole
  library with `-mavx512*`. Never use saturating packed dot instructions that
  overflow the legal code range. Preserve blockwise integer sums, scale casts,
  affine offsets and FP32 accumulation order; prove SIMD matches scalar for all
  supported formats. Keep a portable scalar fallback and report its predicted cost.
* H2D returns unweighted per-route outputs into disjoint slots. GPU hot work and
  CPU cold work may overlap; combine waits for both and reduces in oracle route
  order, applying each probability exactly once. Shared expert is combined once.
  If an approved fused kernel expects a different rounding boundary, preserve
  that boundary or reject the strict binding until a byte-exact variant exists.
* Attention for the next layer needs this layer's residual. Contrary to the
  speculative sentence in `AUTOCUT.md:45`, do not launch it early without an
  explicitly proven independent input; ordinary serial decoder layers cannot
  bypass that dependency. Overlap independent hot/shared work or other requests.
* Full ring means bounded backpressure, not overwrite/drop. Cancellation retires
  copies/jobs before slot reuse. Teardown drains work before unmapping host pages.
  Timeouts fail the request with ticket/layer/rank diagnostics, never emit zeros.

CPU transcendental/reduction behavior can differ from GPU ISA even with equal
weights. Reuse quantized boundaries, test adversarial rounding and retain strict
129/129 gating for runtime changes. A tolerance-passing CPU FFN is not evidence
of bit-exact Ornith offload; keep strict mode on a proven path if it fails.

VJ-306 adaptive promotion remains OFF for this release: use fixed load-time
placement. Existing LRU slot machinery may cache weights, but do not invalidate
in-flight pointers or borrow KV storage without an explicit lease and event fence.

### 5.5 VJ-201 — AutoPack solve, cache and serve wiring

**Done in branch `p/vj201` (CPU metadata only):** internal tensor-source row
placement, explicit RAM expert slices, per-card capacity refusal and version-2
CPU `.vjpack` placement section; `plan --write-pack` emits and reads back that
metadata envelope. Constants, tests and contract gaps are recorded in
`TECH_PLANNER_AUTOCUT_CORE.md` under “VJ-201 CPU placement”. No public contract,
production PackFormat, payload repacking or serving readiness is implied.

**Done in branch `p/vj201-mat` (CPU materialization):**
`core/autopack/materialize.{hpp,cpp}` validates model metadata/table identity and
all source extents/coverage before mapping weights, then emits bounded row chunks
to separate rank/host sinks. Explicit native requests reuse the Q8, Q4 DOT8 (+FWHT),
Q4 A8 and IQ repackers; host/cut experts retain source bytes and identities.
Every buffer carries plane/stride metadata and SHA-256; per-rank/host totals carry
bytes and FNV-1a-64. `vj_pack_verify model.GGUF model.vjpack` exercises this CPU path.
Generated CPU tests and allocation/mmap instrumentation are described under
“VJ-201 CPU materialization” in `TECH_PLANNER_AUTOCUT_CORE.md`. v2 remains a
metadata-only cache format with metadata/table (not full-payload) identity;
independently packed multi-plane chunks are not a production serving layout.

**Exact next step:** an approved IR/native-layout GPU adapter must consume these
same placements without solving again, validate full source content plus ordered
hardware/ABI/context policy, preflight actual native weights/KV/workspace capacity,
allocate per-rank planes, and copy each chunk's planes at the correct row/stride
using `Runtime::upload_to_vram`. Download/reassemble chunks to compare their
SHA-256, retain host/cut buffers separately and bind the allocated tensors to IR.
Then add OFF-by-default serve wiring and run the queued
`ops/rig_jobs/VJ-201.sh` mixed-card measured prediction comparison. The manual
script now runs CPU `vj_pack_verify` on the real model immediately after writing
the VJ-201 pack; that real-model result and every GPU result remain pending.

Add `core/autopack.{hpp,cpp}` and `core/pack_cache.{hpp,cpp}`. Integrate with
VJ-200's approved `core/plan/solver.{hpp,cpp}` (**proposed location; reconcile
with its lane before adding**). Adapt `rig::ModelSummary`, exact IR memory,
quant candidates and heterogeneous device profiles into that solver. Do not
retain independent decision-making in `rig::plan_rig` and `onboard::plan`.

```cpp
bool make_pack_plan(const GgufFile&, const HardwareProfile&,
                    const PackOptions&, PackPlan&, Diagnostic&);
bool write_pack(const GgufFile&, const PackPlan&, const std::string& directory,
                Diagnostic&);
CacheLookup read_pack(const std::string& directory, const PackKey&,
                      ValidatedPack&, Diagnostic&);
bool load_pack(kfd::Runtime&, const ValidatedPack&, LoadedWeights&, Diagnostic&);
```

`CacheLookup` distinguishes hit, miss, stale and corrupt. Only miss/stale may
rebuild automatically; corrupt is reported and quarantined or explicitly rebuilt,
never interpreted as valid. `PackOptions` includes preference/context/batch and
numerical policy. `PackPlan` contains per-tensor native format, quant policy,
rank ranges, layout/stride/swizzle, exact bytes and prediction provenance.

Policy and solve order:

1. Read GGUF source type/shape/offsets and measured per-card capacity/BW/CU/ISA.
2. Reserve exact code/runtime, IR workspace, KV/state, transport and safety slack.
3. Enumerate source-compatible candidates. Lossless re-layout is distinct from
   lossy quantization; never imply an MXFP4 source became BF16-quality by expanding.
4. Apply shared quality/budget/roofline policy. For initial exact Ornith mode,
   constrain the solver to the oracle's approved bytes/layout choices.
5. Allocate rows/columns by BW using `shard::split_rows`, snapped to all applicable
   quant/tile units (not just a generic 32). Use whole legal GQA groups and GDN
   groups; place whole experts where chosen. Deterministic largest-remainder ties
   use rank order. Verify conservation/no gaps/no overlaps and per-rank capacity.
6. Emit the plan and pack it. `plan` and serving must print identical decisions
   given identical inputs. Mixed-card kernel/resource limits are per rank.

Directory layout follows `AUTOPACK.md:29-37`:

```text
model.vjpack/
  manifest.json
  shard.0.bin
  shard.1.bin
  plan.txt
```

Manifest fields: cache schema, GGUF content digest, canonical plan hash, graph/
layout/descriptor ABI versions, tool version and packer digest, ISA list,
**ordered rank-to-card mapping**, private local device identity digests, tensor
names/source ranges/native types/shard slices/strides/swizzles/offsets/byte lengths,
per-blob digest and alignment, numerical policy, KV/context/batch envelope and
prediction provenance. Never store runtime VAs or publish private identifiers.

Use the spec's source digest + plan hash + sorted identity set + ISA key, augmented
with ordered rank mapping and ABI/layout versions. A sorted card set alone does
not detect rank permutation. If swapping one card preserves every other rank's
slice/layout/ISA/plan subhash, reuse those shards; if the global solver changes
all slice boundaries, invalidate all affected shards. Do not promise partial
reuse when the plan itself changed.

Write into a same-filesystem temporary directory, bounded exclusive writer lock,
fsync blobs and manifest, then atomic publish. Validate sizes, hashes, offsets,
alignment, no overlapping tensor extents or overflow, no path traversal/symlink
escape before mmap/upload. A truncated source hash or mtime-only match is not a
hit. Bound manifest lengths and rank/tensor counts. Hashing large sources counts
in cold-start timing unless a separately trusted digest already exists.

Serve wiring in `cli/serve_cmd.cpp`, `core/engine_factory.{hpp,cpp}` and
`models/universal/universal_engine.cpp`: parse explicit pack/cut options → read
metadata/profile → shared solve → validate/read or build cache → allocate mapped
buffers → chunked upload → bind graph → create engine. A failed plan must not
open devices first. Keep automatic serving pack use behind its OFF-by-default
flag until measured; no hidden re-quantization or stale-cache fallback.

### 5.6 VJ-209 — general AutoCut, measurable quality and capacity mode

Add `core/autocut.{hpp,cpp}` and `core/score_file.{hpp,cpp}`; consume the VJ-200
solver and graph expert metadata, not Ornith-specific constants.

```cpp
bool read_score(const std::string&, const ModelFingerprint&, ScoreFile&, Diagnostic&);
bool make_cut_plan(const universal::Graph&, const ScoreFile&,
                   const HardwareProfile&, const CutOptions&, CutPlan&, Diagnostic&);
bool apply_cut_plan(const universal::Graph&, const CutPlan&,
                    universal::Graph&, PlacementPlan&, Diagnostic&);
```

Score schema contains source model/quant/tokenizer/calibration/evaluation digests,
layer/expert axes, frequency and gate mass, measured prune-quality points,
traffic-skew curve, confidence/sample counts, and full reference score/KLD.
Missing, mismatched or extrapolated curves cannot certify 90/98. Non-monotonic
measured points require conservative screening/full evaluation, not blind bisection.
Use VJ-206's three screens plus one full run where monotonicity is justified.

`CutOptions.mode` is `Strict` by default, `Capacity` only by explicit opt-in.
A strict plan enforces score ratio ≥0.98, KLD ≤0.02, task loss ≤4 points,
load-time capacity, predicted speed ≥0.90 of reference and measured validation.
Reference is the same model at the smallest quality-qualified quant as if fully
resident on this rig, not the already-slow offloaded candidate.

Predict with measured costs consistent with `AUTOCUT.md:25-33`:

```text
t_token = max(t_gpu_hot, t_cpu_cold) + t_sync
t_cpu_cold = cold_traffic_bytes / measured_RAM_BW + measured_unpack_compute
```

Include D2H/H2D payload/batch cost and per-layer cold-hit probability, queueing,
route dispatch, CPU NUMA contention and combine overhead. The audit explicitly
identifies omitted per-layer round trips and unmeasured pruning quality as
blocking assumptions (`docs/archive/masterplan/02_AUDIT.md:43-44,94-108`); its example
quality/speed tables remain projections, not calibration evidence.
Do not confuse a cold
fraction of experts with the fraction of traffic they receive. Fit coefficients
from VJ-208 measurements, use held-out validation and record predicted/measured
ratios. Do not double-count unpack time if it is already included in measured
effective CPU throughput.

Apply pruning via explicit expert mask/logit normalization and preserved original
IDs, then use `ExpertPlacement` for hot/cold decisions. CPU and GPU must execute
the same masked graph; no special model-index arithmetic. Shared experts are
kept unless explicitly supported by measured scoring. `p=0,cold=0` must reduce
to the original graph and exact parity. `p=0,cold>0` changes placement, not math.

Infeasible strict plans return a structured refusal: failed quality/speed/capacity
constraint, best quality-first and speed-first alternatives, measured versus
estimated labels, and hardware changes that would close the gap. Do not silently
turn on pruning/capacity. Explicit capacity mode records waived thresholds and
measured quality/speed in plan, logs and API metadata; numerical safety, memory
bounds, ECC and zero-spill gates are never waived. If scores do not exist, label
quality unknown and require explicit experimental capacity consent, never “98%”.

Final measured matrix: Ornith and Qwen3-MoE, fully resident / forced cold /
pruned-plus-cold, two measured RAM bandwidth configurations; infeasible strict
refusal and explicit capacity opt-in. Restricted CPU affinity is not proof of
a specific RAM bandwidth: measure the resulting bandwidth and use that value.
Do not complete VJ-209 using only one Ornith legacy result.

#### Done in branch — VJ-209 CPU specialization

`ir/autocut.{hpp,cpp}` applies explicit `Plan::cut_experts` / `host_experts`
transactionally to a lowered graph and decoded immutable weights. No public
contract or schema-2 op/attribute changes. A one-hot Linear projection removes
cut router columns **before** softmax/top-k; expert banks and indexed biases are
compacted in the same ascending original-ID order. `AutoCutGraph::original_ids`
preserves the semantic-ID map; router tensors use compact local indices, while
OffloadBackend receives original `(layer, expert)` IDs. Shared/dense experts are
not touched. Cut counts below top-k, unknown/duplicate/conflicting IDs, refused
plans, fraction-only decisions and malformed weights fail closed.

Normalization remains the lowered family policy: Mixtral renormalizes selected
top-k mass; Qwen3-MoE obeys `norm_topk_prob` (when false, softmax covers all
**remaining** experts without top-k renormalization); gpt-oss retains its selected
softmax/renormalization policy. NumPy uses independent original-ID `-inf` masking,
not the C++ compaction algorithm. Fixtures remove expert 1 in layer 0 and experts
0/3 in layer 1, check full logits for M=7/M=1, and distinguish Qwen's policies.

Cold SwiGLU and gpt-oss paths bypass local gate/up computation and dispatch the
complete FFN via the proposed revision-3 `WeightsView` contract. Requests complete in
(token, top-k-slot) order before unchanged `ExpertCombine` weights/sums them.
The lease, weight views and activation/output storage survive Pending waits;
release follows terminal completion, and backend failures stop interpretation.
All-cold/mixed-hot, cut+cold, deterministic replay and lifecycle failures are
tested with a minimal asynchronous F32 fake (one Pending before terminal wait).
PR #8's concrete ring backend is absent from this worktree. This is **not** pinned
memory, quantized cold-kernel, performance or device evidence.

`planner/autocut.hpp::solve_autocut` shares the existing estimate solver. Explicit
capacity opt-in disables pruning and ranks a complete expert inventory by traffic
then original IDs. Whole-expert estimated bytes are rounded up and checked against
host RAM; nonexpert VRAM, quality and speed constraints still refuse. Public
`solve` behavior and Python parity fixtures remain unchanged. No readiness or
measured-quality flags are set; this mode waives no thresholds.

Contract gaps / exact next step: review a public capacity policy/result field,
source-bound score/identity metadata and GPU-visible compact-to-original mapping;
then wire real-file/schema-2 GPU lowering plus the VJ-208 backend. The frozen
revision-3 `WeightsView` proposal still needs contract-owner approval. Branch-only
gpt-oss cold execution now carries routed gate/up/down biases and alpha/limit;
CPU interpretation avoids adding the complete backend's down bias twice, while
resident/promoted rows retain ordinary Bias execution. The CPU cold helper accepts
`FfnOptions` and preserves default unbiased SwiGLU arithmetic. Tests cover a
synthetic cut+cold graph versus uncut CPU, non-default clamps, distinct expert
biases, all/mixed cold, promotion transitions, and bit-exact Qwen3-MoE/Mixtral
regressions. A decoded Q8_0 independent double oracle checks all eight bias-presence
masks and available scalar/SIMD paths; invalid options refuse.

Exact adapter integration after PR #8 merges: validate the new bias extents/dtypes
and activation descriptor, retain their borrowed storage through terminal wait,
and pass `FfnOptions{weights.gate_bias, weights.up_bias, weights.down_bias,
weights.activation}` to `cold::ffn` alongside the existing matrices/input/ISA.
Translate invalid/unsupported options into backend error statuses; do not silently
fall back to SwiGLU or add down bias after route weighting. The IR CPU view still
uses decoded F32 banks; a source-quantized cold-weight adapter is still needed. Aggregate bpw byte estimates
are not per-rank pack capacity proofs. Serving/scoring, measured strict 90/98,
waiver metadata and real-model qualification remain unimplemented here.
`ops/rig_jobs/VJ-209.sh` records the deferred Ornith/Qwen3 matrix, and MANUAL_RUN
explicitly skips it until schema-2 GPU binding exists.

## Done in branch — VJ-204 CPU pre-integration

This section records **branch-only implementation**, not VJ-104 approval, GPU
parity, production registration, or completion of all three opening PRs.
`ornith_gpu.cpp` remains untouched. `vj_ir` is a static CPU library registered in
`cmake/lanes/ir.cmake`; it does not link `vegajet_core` or the draft descriptor VM.

Implemented opening-PR subsets:

- `ir/graph.{hpp,cpp}`: schema-2 SSA values (F32, U32, opaque effect), explicit
  input/output tables, F32 weight bindings with checked byte extents, state
  descriptors/version dependencies, typed attrs, node/layer/role diagnostics,
  builder and fail-closed shape/dtype/SSA validator. Shapes are concrete, nonzero,
  contiguous row-major; no implicit broadcasts. Reuses the existing `Family`
  and `OpKind`; six kinds are appended without changing legacy ordinals or
  `Model`/`Op` layouts. No Registry/device backend implementation is implied.
- `ir/cpu.{hpp,cpp}`: ordered FP32 linear `[M,K] x [N,K]` (including GEMV), RMSNorm,
  partial/interleaved or split-half RoPE with explicit U32 positions, last-axis
  softmax, SiLU, SwiGLU (`ActMul`), residual add, stable top-k routing (lower ID
  breaks ties), optional selected-probability normalization, expert projections
  `[E,N,K]`, weighted route-slot combine, small causal/noncausal GQA, and explicit
  state read/write. Inputs/weights are owned, validated CPU tensors; state updates
  commit only after successful execution. FMA contraction is disabled; this is
  **not** the quantized Ornith arithmetic path or a GPU bit-exact reference.
- `ir/replay.{hpp,cpp}` and `vj_ir_replay`: strict raw dump loading, library replay
  of stateless graphs, mandatory goldens for every node output (including routing
  IDs), execution-order first mismatch with node/layer/role/index and error stats.
  F32 uses `abs(actual-expected) <= atol + rtol*abs(expected)` or exact IEEE bits;
  U32 always compares exactly. Invalid lengths, NaN/Inf, missing goldens and
  negative/nonfinite tolerances fail closed. CLI exit codes: 0 pass, 1 mismatch,
  2 malformed capture/unsupported generic execution. Dense mode builds the
  synthetic dense pre-norm FFN in `ir/layers.hpp`; the additional Ornith mode
  below returns 3 for unavailable boundaries, not a full Ornith layer.
- CPU tests compare tiny dense M=1/M=3 and routed MoE blocks against independent
  scalar references, plus GQA/RoPE/state and malformed graph/binding cases.
  Replay tests use synthetic files, never relabelled captured rig evidence.

### CPU commands and capture format

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-lane --target vj_ir_graph_test vj_ir_cpu_test vj_ir_replay_test vj_ir_replay -j2
ctest --test-dir build-lane -R '^vj_ir_' --output-on-failure
# Test-generated independent synthetic fixture, not a rig capture:
./build-lane/vj_ir_replay dense build-lane/ir-replay-cli exact
```

A dense capture directory has `capture.txt` containing exactly
`VJIR_DENSE_FFN 2 M D F EPSILON` (numeric dimensions and epsilon, whitespace
separated), and these headerless little-endian IEEE F32 files:

| Files | Logical shape |
|---|---|
| `input.bin`, `norm.bin`, `down.bin`, `output.bin` | `[M,D]` |
| `norm_weight.bin` | `[D]` |
| `gate_weight.bin`, `up_weight.bin` | `[F,D]` |
| `down_weight.bin` | `[D,F]` |
| `gate.bin`, `up.bin`, `act.bin` | `[M,F]` |

Every file must be exactly `4 * product(shape)` bytes; matrices are row-major
mathematical axes, **not** packed quantization planes. The generic library also
reads little-endian U32 route IDs with graph-declared shape; effect tokens are
not capture payloads. Captures/weights stay outside version control.

### Done in branch `p/vj204-capture` — captured Ornith CPU subgraphs

`ir/ornith_capture.{hpp,cpp}` reads the frozen `manifest.txt`,
`weights/<name>.bin` and `m<M>_<tag>.bin` directly. No renaming to the dense
format and no changes to `models/ornith/ornith_gpu.cpp`, graph contracts, or
`STATUS.md`. Registered in `cmake/lanes/ir_ornith.cmake`:

- Checked little-endian sizes, required manifest fields, duplicate/nonnumeric
  values, dimensions/strides, finite payloads and bounded allocations. Missing
  or promoted/nonresident source planes are errors; no identity fallback.
- Q4_A8 padded nibble/FP16 affine planes use the existing dequantizer; router
  F16 rows retain the writer's 3200-element stride at D=3072. Q8 float2 metadata
  includes the **original prequantization sum**: Q4 projections correct the
  affine offset term instead of incorrectly substituting sum(dequantized Q8).
- Merged gate/up IQ2_S is inverted into existing unpacker blocks: D=3072,
  12 x 82-byte blocks, 123 uint4 (1968 bytes) per row, 256 experts. Selected
  experts are streamed per token, never all dequantized into multi-GiB storage.
- Down DOT8 uses the IQ3 lookup decoder (including magnitude 62, not affine
  signed int4). Rank-zero ff=512 uses superblock scale words; other ff uses
  F32 sub32 scales, including the writer's aliased/embedded scale-plane view.
- L3 attention uses semantic Linear/RMSNorm/split-half RoPE/AttentionGQA
  subgraphs plus explicit host layout, sigmoid-gate and quantization barriers.
  Comparisons: `gqa_qkv`, `gqa_mid_dequant`, `gqa_mid_sum`, `gqa_partial_out`.
  The latter is the **rank-local pre-collective projection**, not layer output.
  The next stage restarts from the captured boundary only after the previous
  comparison passes. Uncaptured internal nodes are not counted as comparisons.
- L0 MoE uses router logits/top-eight routing, per-selected-expert Linear and
  SwiGLU, shared-expert sigmoid gating **before** its Q8 barrier, ExpertCombine
  and residual-add subgraphs. Comparisons: `moe_router_logits`, `moe_top_ids`,
  `moe_top_w`, `moe_partial_out` (rank-local shared+routed sum). Router consumes
  captured F32 `moe_xnorm`; expert projections consume captured Q8 planes.
- L3 FFN/MoE (`ffn`) is **unsupported**: no L3 expert weights or boundaries are
  emitted. GDN (`gdn`) is **unsupported** for IR recurrence/full-layer parity:
  the existing projection/mid/partial and incoming state dumps do not include
  complete outgoing recurrence/conv state or residual/collective boundaries.
  No fake graph, zero result, or PASS is produced for either request.

The attention reader preserves the hard-coded 8704-F32 QKV and 4096-byte Q8
mid **dump extents**; active rows are contiguous, not padded to those widths.
It supports the captured one-KV-head, 256-dimensional head, 64-dimensional
RoPE, at-most-16-Q-head layout. Warm K/V cache is 272 bytes per token:
16 FP16-scale bytes followed by 256 signed bytes. Other KV layouts explicitly
return unsupported because the writer's fixed cache extent is insufficient.

CPU verification uses temporary **independent synthetic captures**, not real
model or rig evidence: nonzero M=1/M=5, warm cache, QK norm, partial RoPE,
causal GQA, gate, affine original-sum correction, selected routing, shared and
routed branches; exact zero attention; mutations at each compared boundary;
malformed manifest/plane lengths, nonfinite values, invalid tolerances and
unsupported boundaries. NumPy constructs expected values without importing
adapter/interpreter code. A second C++ test checks the inverse IQ2 layout
against the existing disk unpacker across all 1024 grid indices, signs/scales
and both planes, and checks all 16 DOT8 lookup codes with both scale formats.
No generated weights/fixtures are committed. Only synthetic dimensions shrink;
the hard-coded plane formats above do not.

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-lane --target vj_ir_replay vj_ir_ornith_planes_test vj_ir_graph_test vj_ir_cpu_test vj_ir_replay_test -j2
ctest --test-dir build-lane -R '^vj_ir_(graph|cpu|replay_io|replay_cli|ornith_capture|ornith_planes)$' --output-on-failure
# The original COMPLETE capture directory is required, including weights:
./build-lane/vj_ir_replay ornith "$VEGAJET_GOLDEN_DIR" attention 1 tolerance 1e-5 1e-5
./build-lane/vj_ir_replay ornith "$VEGAJET_GOLDEN_DIR" moe 1 tolerance 1e-5 1e-5
# Repeat stages for M=5,16,128,512. Explicit strict diagnostic (may mismatch):
./build-lane/vj_ir_replay ornith "$VEGAJET_GOLDEN_DIR" attention 1 exact
# Deliberate exit 3, not a successful parity result:
./build-lane/vj_ir_replay ornith "$VEGAJET_GOLDEN_DIR" ffn 1 exact
./build-lane/vj_ir_replay ornith "$VEGAJET_GOLDEN_DIR" gdn 1 exact
```

Exit codes: 0 captured boundaries pass, 1 first mismatch (tensor/layer/index,
actual/expected/max-absolute/max-relative/RMS), 2 malformed/missing capture,
3 unsupported boundary/layout. Dense mode and its tests remain available.
Synthetic nonzero tolerance is 2e-4 absolute/relative; rig 1e-5 is an explicit
starting diagnostic, **not an observed passing threshold**. CPU F32 reductions,
exp/rsqrt/RoPE and host barriers do not reproduce GPU FMA/wave reduction order.
Even exact mode proves only the compared captured tensors; no GPU/TP/full-layer
or token/performance qualification follows. Large-M CPU runs are intentionally
slow diagnostics.

### Exact next step on the rig and owner decision

Run J0–J5 in `ops/rig_jobs/VJ-204.sh` without modifying the frozen writer;
then follow its J6 commands against the **original complete directory**. The
results tarball deliberately excludes `weights/*` and is not sufficient for
J6 by itself. Retain revision, model hash, rank/TP partition, position and
kernel settings alongside the capture. No actual rig capture has been run
in this CPU branch.

**Owner decision pending:** approve a separate default-OFF, flag-gated trace
hook in `ornith_gpu.cpp`, or keep the oracle frozen and accept only the above
captured-boundary diagnostics. Full-layer parity needs the following dumps,
with per-rank/per-layer/per-token or per-step identity, physical strides and
explicit named boundaries (not guessed reconstruction from existing outputs):

1. Versioned metadata: model/weight and executable/kernel hashes, capture
   revision, D/FFN/head dimensions, dtype/quant format, every plane byte extent
   and stride (including Q4 dm padding and in-place promotion), rank/TP count,
   expert/FFN/Q/KV offsets, selected kernels/fusion/quantization switches, M,
   absolute positions, warm token IDs, reset/speculative slot IDs, eps/RoPE
   parameters and norm/gate/router policy.
2. For **both L0 and L3**, raw layer input/residual, input norm weight and norm
   output before quantization, Q8 codes/scales/original sums, branch-local
   output before TP reduction, reduced attention/GDN output, residual-add
   output, post-attention norm weight and F32/Q8 outputs, FFN local output,
   reduced FFN output, final residual/layer output. Dump every rank's local
   contributions and reduced result, plus reduction order/transport metadata.
3. L3 attention: QKV projection output, split raw Q/K/V and attention gate,
   Q/K norm weights, normalized and rotated Q/K, positions, cache read views
   and cache append data (codes/scales plus logical token mapping) **before
   and after** the step; attention output before and after sigmoid gate,
   unquantized output and Q8 scales/original sums, output-projection weights
   and local F32 result. Preserve complete cache state, not just warm prefixes.
4. **L3 FFN/MoE (currently absent)** and L0 diagnostic interiors: router F16
   weights and strides, shared-gate weights/output, logits, selected IDs and
   normalized probabilities, routed IQ2 gate/up and IQ3/DOT8 down planes with
   actual resident/promotion formats, shared gate/up/down Q4 planes; gate/up
   projection outputs, SwiGLU outputs before/after shared gating and Q8
   barriers, per-slot down outputs, weighted route sum, shared down result and
   combined rank-local output. Include every expert needed by the trace (and
   explicit expert ID mapping if compacted), not an implicit dense-ID guess.
5. L0 GDN: existing projection/conv/A/dt/norm weights plus exact recurrence
   parameterization; QKV/gate/alpha/beta projection splits, convolution input
   and output, ring head/index and complete conv ring **before and after**;
   normalized Q/K, V, decay/update gates and per-token recurrence input/output
   SSM state, gated/normed recurrent output before Q8, Q8 codes/scales/sums and
   output projection. Record initial and final ring/SSM state with active
   speculative slot and commit/rollback disposition. A whole-state read/write
   op alone cannot claim these recurrence semantics.
6. For full VJ-204 (beyond layer diagnostics), final norm/head weights and
   complete logits/token IDs with all step metadata, followed by the existing
   129/129 parity and at-most-1%-performance-loss gates. Tracing must be OFF
   during performance measurement and proven inert when disabled.

Still open: owner-approved trace exporter and metadata hashes; full-layer
Ornith emitters; GDN semantics/stateful replay; GPU kernel bindings with the
oracle's numerical order, KV append/paging, TP/collectives and measured rig
parity. This branch neither changes those contracts nor closes VJ-204.

## Done in branch — VJ-205 CPU family lowering

Branch `p/vj205` adds `ir/lower/model.{hpp,cpp}` and `quant.cpp`, exposed as
`universal::lower::lower_model(ModelDesc, sequence)`. This is a **CPU reference
prefill path**, not a production registration or a completion claim for VJ-205.
The GGUF-like boundary uses GGUF tensor-role names, per-tensor GGML IDs, checked
byte extents, and explicit mathematical row-major axes (`[out,in]`,
`[expert,out,in]`). A caller must reverse GGUF `ne[]` axes and separate any fused
interleaved gate/up source tensors before constructing the description. Unknown
roles, wrong shapes/bytes, missing weights and unsupported RoPE scaling fail
closed; there is no raw-file layout adapter hidden in this API.

Implemented/tested semantics:

- Llama/Qwen2 dense GQA: token embedding, pre-norm residual blocks, split-half
  RoPE with explicit positions/theta, causal attention, SiLU-gated FFN, final
  norm and full-vocabulary tied/untied head. Qwen2 includes Q/K/V biases.
- Qwen3-MoE: per-head Q/K RMSNorm, softmax top-k experts, explicit configurable
  selected-probability normalization (fixture exercises **no renormalization**).
  Mixtral exercises selected-probability renormalization. Expert weights have
  non-square axes; routes are combined exactly once. Stable equal-logit ties
  use ascending expert ID, as in the existing IR router contract.
- GPT-OSS: source MXFP4 experts decoded losslessly to F32, expert/router/attention
  biases, attention sink logits, explicit full/sliding schedule, and the
  asymmetric-clamped `gate * sigmoid(1.702*gate) * (up+1)` activation. The tiny
  fixture uses default RoPE at theta 150000, **not production YaRN**.
- `decode_tensor` reuses existing unpackers (including Q8_0 and Q4_K). Its local
  MXFP4 decoder uses the reader's type 39 and 17-byte/32-element blocks; E8M0
  0 is a subnormal scale, 255 is rejected, signed zero is preserved, and
  nonfinite decoded results/unaligned rows/truncated or extra payloads fail.
- Approved additive shared edits append `Embed`, `View`, `Bias` after all old
  `OpKind` ordinals; extend `ir/graph.{hpp,cpp}` attrs/validation and `ir/cpu.cpp`
  semantics; and explicitly reject the new kinds in the legacy draft binder/
  opcode compatibility switches. No `include/vegajet` or frozen oracle edits.

`tools/ir_ref_gen.py` independently implements the HF modeling equations in
NumPy, with no C++ imports, torch, GPU or network dependency. Five deterministic
synthetic fixtures in `tests/fixtures/ir_ref` occupy **830736 bytes total**:
32 hidden, 64 intermediate, 2 layers, 4 query/2 KV heads, vocabulary 128,
7 tokens, 4 experts/top-2 where applicable. `config.json` records reference
configuration; `model.txt` is a checked text manifest of role/type/rank/shape/
byte counts; `weights.bin` concatenates sorted-role source payloads;
`tokens.bin`/`positions.bin` are LE U32 and `logits.bin` LE F32. These are random
synthetic test weights, not pretrained model assets.

Observed Release CPU gate (`-Werror`, `-j2`): all 10 `^vj_ir_` tests and all four
legacy `test_universal_compiler|universal_quant|universal_vm|plug_and_play_e2e`
tests pass. Full-vocabulary maximum absolute errors: Llama `7.77654e-7`,
Qwen2 `5.36442e-7`, Qwen3-MoE `6.55651e-7`, Mixtral `5.36442e-7`,
GPT-OSS `5.36442e-7`, all below `1e-4`. Tests also cover M=1, future-token
causality, malformed descriptions, every MXFP4 nibble/position and finite scale,
window/sink ablations, boundary masks and activation clamping. Qwen3-MoE also
compares a second NumPy golden (`logits_renorm.bin`) with renormalization on.
All 10 IR tests also pass with AddressSanitizer + UndefinedBehaviorSanitizer.
The full-history privacy audit still exits 1 on pre-existing history matches;
its working-tree section contains no findings.

```sh
python3 tools/ir_ref_gen.py --check
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON -DCMAKE_CXX_FLAGS=-Werror
cmake --build build-lane --target vj_ir_lower_families_test vj_ir_lower_quant_test vj_ir_graph_test vj_ir_cpu_test vj_ir_replay_test vj_ir_replay test_universal_compiler test_universal_quant test_universal_vm test_plug_and_play_e2e -j2
ctest --test-dir build-lane -R '^vj_ir_' --output-on-failure
ctest --test-dir build-lane -R '^test_(universal_compiler|universal_quant|universal_vm|plug_and_play_e2e)$' --output-on-failure
```

### Done in branch `p/vj205-gguf` — checked files and RoPE

The additive schema-2 `RopeAttrs::scaling` contract is in `docs/CONTRACTS.md`.
The CPU implements none, linear, YaRN, Llama3 and LongRoPE using HF v4.57.1
initialization equations. NumPy fixtures include absolute positions beyond the
original context, LongRoPE boundary transitions and YaRN amplitude variants.

`ir/lower/gguf_adapter.{hpp,cpp}` reuses `core/gguf_reader` for single-file
little-endian GGUF v2/v3 and returns an owning, validated `ModelDesc`. Supported
architecture IDs are `llama` (including Mixtral when expert_count is present),
`qwen2`, `qwen3moe`, and `gpt-oss`. The boundary reverses GGUF ne[] to mathematical
axes, undoes Llama/Mixtral adjacent-pair Q/K row permutations, normalizes GPT-OSS
post-attention norm and sink roles, and accepts split experts or GPT-OSS
interleaved fused gate/up rows (including source MXFP4; no lossy repacking).
Missing output weights explicitly select tied embeddings. Qwen3-MoE defaults
to normalized selected-expert weights; an explicit BOOL metadata value can
override this. GPT-OSS's source-architecture alternating sliding/full schedule
is materialized explicitly; BOOL-array or positive-integer window-pattern
metadata can override it. Unknown architecture-prefixed metadata and unconsumed
tensors fail closed rather than silently selecting approximate semantics.

RoPE metadata supports the five types, factor/original context, YaRN betas,
amplitude/truncation, and explicit Llama3/LongRoPE factors. Standard precomputed
`rope_freqs.weight` divisors are represented losslessly as equal short/long
LongRoPE vectors with amplitude 1 (not scaled twice). LongRoPE factor tensors
are accepted only with complete nonconflicting original-context/scaling
metadata. Unsupported partial rotary dimensions, multi-file models, conflicting
factors, duplicate keys/roles, overlapping/unaligned ranges, invalid extents,
nonfinite tensors and unsupported quant formats are diagnostic errors.
Default source/decoded weight bounds are 1 GiB per tensor and 2 GiB total;
these are weight budgets, not a process-RSS promise. CPU reference layers and
sequence length are capped at 4096. This is intentionally not a large-model
streaming/placement loader.

`vj_ir_run` is **stateless CPU prefill**, not a tokenizer, generation server,
KV-cache decode loop or GPU runner. It accepts explicit token/position IDs and
writes raw LE F32 `[tokens,vocab]` logits; `--expect` requires max absolute
full-logit error <=1e-4. Example (budget flags can be raised explicitly):

```sh
build-lane/vj_ir_run --model model.GGUF --tokens 1,2,3 --positions 128,129,130 --output logits.bin --expect reference.bin
ctest --test-dir build-lane -R '^vj_ir_' --output-on-failure
python3 tools/ir_ref_gen.py --check
VJ205_CPU_ONLY=1 bash ops/rig_jobs/VJ-205.sh
```

`vj_ir_gguf_cli` generates tiny files only in the build tree. Its independent
NumPy full-logit checks cover all five family fixtures at prefill and M=1,
tied heads, mixed per-tensor F16/BF16/Q8_0 (regardless of general.file_type),
MXFP4 split/fused experts, default/explicit routing and window policies, all
RoPE fixtures and precomputed factor tensors. It also checks malformed files,
resource limits and CLI refusal paths. Release and GCC ASan+UBSan IR suites
pass; no pretrained-weight or GPU result is inferred from this synthetic CPU
parity evidence.

**Exact next step:** implement schema-2 GPU binding and supply the three
executable real-model/legacy parity jobs required by `ops/rig_jobs/VJ-205.sh`.
The script now runs the tiny GGUF + RoPE CPU preflight and supports
`VJ205_CPU_ONLY=1`; GPU jobs still require explicit external executables and
fail closed when absent. No GPU job, real-model parity, KV-cache decode, GDN,
MLA, shared-expert branch, TP, performance or ECC qualification is claimed.

## 6. PR-sized integration sequence (each at most 600 changed lines)

Line budgets include implementation, tests, build edits and documentation; they
are **ceilings**, not permission to hide generated tests or imports. Inspect
`git diff --numstat` before review; if a row overruns, split at its stated seam.
No bulk migration of the draft or hand-splitting of `ornith_gpu.cpp`. The rows
below are merge units, not an assertion that the whole effort fits one sprint.
Each kernel family/format/transport seam gets another sub-PR if necessary.

| PR | Task / dependency | Exact files to add or change | Deliverable, check and ceiling |
|---|---|---|---|
| 01 | VJ-110, contracts/ownership first | `CMakeLists.txt`, `cli/bench.cpp`, `cli/serve_cmd.cpp`, `docs/plan/ORNITH_ORACLE.md`, `tests/test_ir_feature_flags.cpp` | Default-OFF flags, explicit backend rejection, oracle manifest/fixtures contract; no math edits; 350 lines |
| 02 | VJ-204, after 01 | `universal_draft/core/universal_ir.hpp`, new `compiler.hpp`, `lowered_plan.hpp`, `validate.cpp`, `tests/test_ir_validate.cpp`, `CMakeLists.txt` | Typed value/weight/state schema, checked SSA/shape validation and negative tests; 550 lines |
| 03 | VJ-204, after 02 | new `models/ornith/ornith_ir.hpp`, `ornith_ir.cpp`, `tests/test_ornith_ir_graph.cpp`, `CMakeLists.txt` | One GDN+MoE and one GQA layer graphs from actual roles, metadata-only; no generic fake post-norm; 550 lines |
| 04 | VJ-204, after 03 | new `universal_draft/core/cpu_interpreter.hpp`, `cpu_interpreter.cpp`, `tests/test_ir_cpu_dense.cpp`, `CMakeLists.txt` | Semantic F32 norm/linear/residual/activation/quant reference, ordered arithmetic; 500 lines |
| 05 | VJ-204, after 04 | same interpreter, new `tests/test_ir_cpu_state.cpp`, `tests/test_ir_cpu_moe.cpp` | Routing/state/attention reference extensions; split attention and GDN if needed; 550 lines per sub-PR |
| 06 | VJ-204, after 03 | new `kernel_registry.hpp`, `kernel_registry.cpp`, `tests/test_ir_binding.cpp`, `CMakeLists.txt` | Catalog and ABI validation for norm/projection; exact kernel choices; 500 lines |
| 07 | VJ-204, after 06 | new `executor.hpp`, `executor.cpp`, `tests/test_ir_layer_gpu.cpp`, `CMakeLists.txt` | Existing golden inputs/packed weights, M=1 norm/projection byte parity; 550 lines |
| 08 | VJ-204, after 07 | `kernel_registry.cpp`, `models/ornith/ornith_ir.cpp`, `tests/test_ir_layer_gpu.cpp` | GDN and GQA bindings as separate sub-PRs, state-inclusive exact layer results; 500 lines each |
| 09 | VJ-204, after 08 | same catalog/graph/test files | Router/shared/gate-up/activation/down bindings, preserve route order; separate front/back sub-PRs; 550 lines each |
| 10 | VJ-204 / VJ-110 | new `trace.hpp`, `trace.cpp`, `tools/ir_tensor_compare.py`; narrow trace hook in `models/ornith/ornith_gpu.cpp`; `tests/test_ir_trace.cpp` | Versioned all-layer capture/replay schema and byte comparer; hook and comparer split if needed; 500 lines per sub-PR |
| 11 | VJ-204, after 09 | new `specialize.cpp`, `lower.cpp`, `tests/test_ir_lower.cpp`; `workspace_packer.{hpp,cpp}` | Shard/effect lowering and exact lifetime requests in separate sub-PRs; 550 lines each |
| 12 | VJ-204, after 10–11 | new `models/universal/universal_model.{hpp,cpp}`, `universal_engine.{hpp,cpp}`; `core/engine_factory.cpp`, `cli/bench.cpp`, `cli/serve_cmd.cpp`, `CMakeLists.txt` | Plugin/load adapter, single-sequence engine, provider selection in separate sub-PRs; full TP1 stack, then TP and M variants; 550 lines each |
| 13 | VJ-204 gate | new `tools/ir_parity_gate.py`, `tests/test_ir_parity_gate.py`; `tools/regression_gate.py` if schema completeness needs support | Exact reference runner, non-skipping schema/perf/ECC assertions; 129/129 and ≤1% loss; 500 lines |
| 14 | VJ-205, only after VJ-204 gate | new `models/universal/family_schema.{hpp,cpp}`, `dense_ir.cpp`, `moe_ir.cpp`, `tests/test_ir_families.cpp` | Dense then pure-MoE adapters in separate PRs with independent numeric fixtures; 550 lines each |
| 15 | VJ-205 | new `core/quant_mxfp4.{hpp,cpp}`, `tests/test_mxfp4_reference.cpp`; `core/quant_registry.cpp`, `models/universal/gpt_oss_ir.cpp`, `CMakeLists.txt` | Decoder bridge/reference blocks first; model adapter second; 500 lines each |
| 16 | VJ-205 | new `models/universal/mla_ir.cpp`, `tests/test_ir_logits_gpu.cpp`, `tools/ir_logits_gate.py`, `agent/ONBOARD_MODEL.md`; catalog/VM files only as needed | MLA numeric path, full-logit gates and onboarding in separate PRs; four structural families plus gpt-oss; 550 lines each |
| 17 | VJ-204/205 VM follow-up | `fusion_pass.{hpp,cpp}`, `emit_bytecode.{hpp,cpp}`, `ops/vj_vm_desc.hpp`, `ops/vj_vm_cpu.cpp`, `ops/vj_universal_vm.hip` under `universal_draft/`, plus focused tests | One fusion/opcode at a time, independent resource and parity gates; 500 lines each; do not block first exact existing-kernel backend |
| 18 | VJ-201, VJ-200 API ready | new `core/autopack.{hpp,cpp}`, `tests/test_autopack_plan.cpp`; `core/sharder.cpp`, VJ-200 adapter | Heterogeneous exact-size plan, conservation/capacity tests and 50 prototype fixtures; 550 lines |
| 19 | VJ-201, after 18 | new `core/pack_cache.{hpp,cpp}`, `tests/test_pack_cache.cpp`, `CMakeLists.txt` | Writer/atomic publication first, reader/invalidation second; corruption/rank-permutation tests; 550 lines each |
| 20 | VJ-201, after 19 | `cli/serve_cmd.cpp`, `core/engine_factory.{hpp,cpp}`, `models/universal/universal_engine.cpp`, new `tests/test_pack_serve.cpp` | Plan/cache/upload/provider wiring, mock CPU seams then rig start/parity/perf; 550 lines |
| 21 | VJ-208, parallel after 02 | new `activation_ring.{hpp,cpp}`, `tests/test_activation_ring.cpp` under core/offload and tests; `CMakeLists.txt` | Bounded generation-tagged slot protocol, fake-copy cancellation/backpressure; 500 lines |
| 22 | VJ-208 | `core/offload/host.{hpp,cpp}`, new `tests/test_offload_vj_formats.cpp` | Complete scalar/AVX2 formats, then AVX-512 feature dispatch in a separate PR; 500 lines each |
| 23 | VJ-208 | new `core/offload/transport.{hpp,cpp}`, `tests/test_offload_copy.cpp`; `core/kfd_runtime.{hpp,cpp}` | Reviewed copy API, blocking backend first; real SDMA submission/completion split by seam; 550 lines each |
| 24 | VJ-208, after 21–23 | new `core/offload/cold_executor.{hpp,cpp}`, `tests/test_cold_executor.cpp`, `tests/test_cold_executor_gpu.cpp`; `core/offload/executor.{hpp,cpp}` | Full expert FFN/route slots, then schedule overlap/ordered combine; CPU-only policy; 550 lines each |
| 25 | VJ-209, VJ-206/207 and 24 ready | new `core/score_file.{hpp,cpp}`, `core/autocut.{hpp,cpp}`, `tests/test_autocut.cpp`, `tests/test_score_file.cpp` | Score validation, graph mask/placement and strict/capacity refusal as separate PRs; 550 lines each |
| 26 | VJ-209, after VJ-205 and 25 | `universal_draft/core/lower.cpp`, `executor.cpp`, `models/universal/universal_engine.cpp`, `cli/serve_cmd.cpp`, new `tests/test_autocut_gpu.cpp` | Generic scheduler integration; two-model/two-bandwidth measured gates and capacity metadata; 550 lines |

Rows 18–24 run beside the critical path after their contracts are ready. They
must not disturb its initial oracle-equivalent bindings. PR 17 is deliberately
incremental: compile-time and dynamic-VM optimization is not an excuse to delay
an exact model graph or to claim the final two-block brief is already delivered.

### First three PRs: review checklist

* **PR 01:** [ ] VJ-100/VJ-104 and ownership resolved; [ ] oracle commit/build/run
  manifest; [ ] existing fixtures captured; [ ] flags OFF and unsupported IR
  rejected; [ ] no oracle math/layout changes; [ ] default CI remains green.
* **PR 02:** [ ] typed values/weights/state and versioned debug schema;
  [ ] graph input/output IDs explicit; [ ] checked shapes/bytes;
  [ ] missing producers/state hazards rejected; [ ] CPU-only target has no KFD;
  [ ] independent malformed-graph tests; [ ] changed lines at most 600.
* **PR 03:** [ ] true Ornith GDN and GQA layer schedules;
  [ ] gate/up/down/shared weight roles and route outputs explicit;
  [ ] residual/quant boundaries match oracle; [ ] no weight reads in dry-run;
  [ ] deterministic graph snapshot; [ ] engineer can bind its first norm/projection
  directly to the captured fixture; [ ] changed lines at most 600.

## 7. Tests and exact commands

Run commands from the repository root. Artifacts below are repository-relative
examples; put real weights/dumps in operator-provided gitignored storage and never
commit them. The illustrative model name is `model.GGUF`. GPU jobs must use
`tools/rig_queue.sh`; never run a GPU binary directly outside a reserved job.
A nested wrapper may deadlock: reserve once around the complete job.

### 7.1 Existing CPU targets: runnable before implementation

```bash
cmake -S . -B build-cpu -DVEGAJET_CPU_ONLY=ON
cmake --build build-cpu --target test_universal_compiler test_universal_quant test_universal_vm test_plug_and_play_e2e test_quant_repacker test_sharder test_moe_lru_cache test_moe_offload test_offload_executor
ctest --test-dir build-cpu --output-on-failure -R '^(test_universal_compiler|test_universal_quant|test_universal_vm|test_plug_and_play_e2e|test_quant_repacker|test_sharder|test_moe_lru_cache|test_moe_offload|test_offload_executor)$'
python3 tools/regression_gate.py --self-test
bash tools/privacy_audit.sh
```

These prove existing CPU infrastructure, not the proposed plan's completion.
The draft targets are registered at `CMakeLists.txt:606-610`; offload targets at
`688-719`. Run all CPU CTest cases before merging; the regex is an inner loop.

### 7.2 Proposed CPU targets and deterministic fixture coverage

Each PR must register its target before using these commands. Proposed commands:

```bash
cmake --build build-cpu --target test_ir_validate test_ornith_ir_graph test_ir_cpu_dense test_ir_cpu_state test_ir_cpu_moe test_ir_binding test_ir_lower test_ir_trace
ctest --test-dir build-cpu --output-on-failure -R '^(test_ir_validate|test_ornith_ir_graph|test_ir_cpu_dense|test_ir_cpu_state|test_ir_cpu_moe|test_ir_binding|test_ir_lower|test_ir_trace)$'
cmake --build build-cpu --target test_autopack_plan test_pack_cache test_activation_ring test_offload_vj_formats test_cold_executor test_autocut test_score_file
ctest --test-dir build-cpu --output-on-failure -R '^(test_autopack_plan|test_pack_cache|test_activation_ring|test_offload_vj_formats|test_cold_executor|test_autocut|test_score_file)$'
```

CPU responsibilities, with no `/dev/kfd` access:

* Build graphs from tiny valid and malformed metadata; snapshot exact roles,
  tensor axes, layer schedule, weights, state versions and final logits shape.
* Independently interpret semantic ops using actual tiny weight payloads. Validate
  dense/MoE layers, causal masks, multi-step GDN/conv, rope, router ties and shared
  gate policy. Compare unfused/fused lowering at the approved numerical boundary.
* Check quant payload bytes/scales, MXFP4 reference vectors and all native cold
  formats. SIMD is byte/FP-bit exact to scalar where integer/scale-order contract
  requires it; approximate agreement must be explicitly classified separately.
* Verify every shard is conserved and capacity-safe under uneven BW/VRAM,
  zero-head ranks and legal quant/GQA/GDN group snapping. VJ-200 needs 50 fixtures
  against `tools/vegajet_plan.py`; fixed expected solver fields, not display text.
* Use a fake runtime/copy backend to delay/reorder completions and inject mapping
  failure, pin failure, full ring, CPU job failure, timeout, cancellation, stale
  generation and shutdown. Assert no freed/reused payload is accessed.
* Tamper cache manifest, source digest, blob bytes/size/offset, rank order,
  code/ABI/layout version, concurrent writer and atomic-publish boundary.
* Score-file mismatch, missing q(p), out-of-domain traffic, infeasible strict
  plan and explicit capacity mode; p=0/cold=0 must be identity on graph semantics.

Sanitizer lane (**proposed test filter**, ordinary CMake compiler flags):

```bash
cmake -S . -B build-ir-asan -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -ffp-contract=off' -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build build-ir-asan
ctest --test-dir build-ir-asan --output-on-failure -R '(ir_|autopack|pack_cache|activation_ring|cold_executor|autocut|score_file|mxfp4)'
```

Run ring synchronization tests separately under TSan; do not combine TSan and
ASan. Assert that matching tests exist (`ctest -N`) before accepting a regex run.
No CPU result qualifies real SDMA ordering, GPU bit parity, spill or performance.

### 7.3 Existing rig commands: capture, microtest and resources

A GPU compiler/toolchain must already be configured; it is build-time only.
These commands do not change clocks/power/firmware. Build is rig-free; execution
is queued. Validate the runtime's zero-private-segment load gate as well as ELF.

```bash
cmake -S . -B build-gpu -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_GFX_ARCH=gfx906
cmake --build build-gpu --target vegajet vegajet_layer_test test_universal_vm_gpu vj_universal_vm_hsaco vj_kfd_base_hsaco vj_hsaco_gate vj_isa_scan
./build-gpu/vj_hsaco_gate build-gpu/hsaco/vj_universal_vm.hsaco
./build-gpu/vj_isa_scan build-gpu/hsaco/vj_universal_vm.hsaco
tools/rig_queue.sh --cards 0 -- ./build-gpu/test_universal_vm_gpu build-gpu/hsaco/vj_universal_vm.hsaco build-gpu/hsaco/vj_kfd_base.hsaco
tools/rig_queue.sh --rig -- ./build-gpu/vegajet bench "$VEGAJET_MODEL_PATH" --dump-golden-layers "$VEGAJET_GOLDEN_DIR"
tools/rig_queue.sh --cards 0 -- ./build-gpu/vegajet_layer_test --golden-dir "$VEGAJET_GOLDEN_DIR" --stage all --m 1,5,16,128,512 --json
tools/rig_queue.sh --cards 0 -- tools/vj_dev.sh vj_ornith_moe_m1 --stage moe --m 1,5,16
```

`VEGAJET_MODEL_PATH` must name the operator's `model.GGUF`; the golden directory
must be initialized and gitignored. Existing capture can disable fusions, so
record its exact kernel mode and do not assume its perf equals production mode.
`vj_dev.sh:62-88` accepts a layer SKIP and converts it into an overall success;
for qualification inspect the layer result and require **actual PASS**. A missing
fixture or exit 77 is incomplete, not success. The direct VM binary also has skip
paths; capture its actual result. Resource checks must cover **every executed
module**, not only the generic VM artifact shown above.

### 7.4 Proposed exact-layer harness CLI (implement with PRs 07–13)

Contract for `test_ir_layer_gpu`: `--golden-dir`, `--backend oracle-kernels|vm`,
`--layer N`, `--stage norm|projection|gdn|gqa|moe|all`, `--m CSV`, `--exact`,
`--trace-dir`, `--json-out`. Require fixtures, return nonzero on missing stage,
shape mismatch or unequal bytes; no skip-success in qualification mode.

```bash
tools/rig_queue.sh --cards 0 -- ./build-gpu/test_ir_layer_gpu --golden-dir "$VEGAJET_GOLDEN_DIR" --backend oracle-kernels --layer 0 --stage all --m 1 --exact --trace-dir artifacts/ir/layer0 --json-out artifacts/ir/layer0.json
tools/rig_queue.sh --cards 0 -- ./build-gpu/test_ir_layer_gpu --golden-dir "$VEGAJET_GOLDEN_DIR" --backend oracle-kernels --layer 3 --stage all --m 1,5,16,128,512 --exact --trace-dir artifacts/ir/layer3 --json-out artifacts/ir/layer3.json
python3 tools/ir_tensor_compare.py --reference artifacts/oracle/manifest.json --candidate artifacts/ir/manifest.json --mode exact --first-mismatch --json-out artifacts/ir/compare.json
```

Layer 3 is the existing fixture's ordinary GQA example, not a universal frontend
rule; read the actual capture manifest's layer kind and fail if it differs.
The proposed comparer accepts typed manifests, verifies byte lengths/digests,
and reports node/layer/rank/shape/dtype/first unequal offset and numerical metrics.

Full-gate proposed wrapper `tools/ir_parity_gate.py`: takes a binary, reference
artifact directory, model, backend, expected token count, maximum perf drop and
output directory. It drives one bench run per variant, requires artifact schema
completeness, never invents missing metrics, and keeps raw outputs.

```bash
tools/rig_queue.sh --rig -- python3 tools/ir_parity_gate.py --binary build-gpu/vegajet --model "$VEGAJET_MODEL_PATH" --reference rig-results/golden --backend ir --expect-tokens 129 --max-drop 1.0 --output artifacts/ir/full
python3 tools/token_compare.py artifacts/ir/full/reference.tokens.json artifacts/ir/full/candidate.tokens.json --json
python3 tools/regression_gate.py artifacts/ir/full/reference.perf.json artifacts/ir/full/candidate.perf.json --max-drop 1.0 --json
```

Existing `token_compare.py:90-116` accepts two dump paths and `--json`; it compares
sequence equality, but equal short/empty dumps do not prove **129** tokens. The
wrapper must assert the declared and enumerated token count is exactly 129, IDs
are valid, no missing prompt/case, and both runs use the same reference input.
Do not generate an arbitrary prompt with 129 outputs and label it the reference set.
`regression_gate.py:24` reports absent metrics rather than inferring them; require
throughput, case coverage, spill and all six before/after ECC pairs explicitly.

The full-gate output must include layer/state exactness reports, token count,
logit diagnostics, module audits, perf baseline/candidate, actual device-profile
fingerprints (sanitized), timings and rig queue JSON. Golden baseline is VJ-105's
matched workload, not an unrelated historical tok/s quote.

### 7.5 Proposed VJ-205 / 208 / 209 / 201 rig checks

Proposed executable/CLI contracts introduced in their owning PRs:

```bash
tools/rig_queue.sh --cards 0 -- ./build-gpu/test_ir_logits_gpu --cases artifacts/ir/family_cases.json --cosine-min 0.9999 --require-families DenseGQA,PureMoE,HybridGDNMoE,SparseMLAMoE --require-case gpt-oss-mxfp4 --json-out artifacts/ir/families.json
tools/rig_queue.sh --cards 0 -- ./build-gpu/test_cold_executor_gpu --cases artifacts/cold/cases.json --force-cold --exact --require-transport sdma --json-out artifacts/cold/results.json
tools/rig_queue.sh --rig -- ./build-gpu/test_autocut_gpu --cases artifacts/cut/two_models_two_bandwidths.json --require-models 2 --max-prediction-error 0.10 --require-quality-ratio 0.98 --max-kld 0.02 --min-speed-ratio 0.90 --json-out artifacts/cut/results.json
tools/rig_queue.sh --rig -- ./build-gpu/test_pack_serve --model "$VEGAJET_MODEL_PATH" --cache artifacts/pack/model.vjpack --measure-miss-and-hit --max-startup-seconds 60 --min-tok-s 175 --max-prediction-error 0.10 --json-out artifacts/pack/results.json
```

Register a GPU-only `test_pack_serve` driver separately from the CPU fixture target
if the build cannot share the same executable; keep its command contract explicit.
Case files name model/reference digests, prompts/teacher-forced token positions,
profiles, cold/prune masks, bandwidth measurements and expected outcomes. Reject
missing model/bandwidth combinations; “at least two” is a parsed distinct model
count, not two runs of Ornith. Add all-hot/all-cold/mixed, top-k ties, M batching,
NUMA, input cancellation and long-run reuse. Audit 0 B spill, 0 UE/DE and matched
performance for every enabled combination. Warm-layer microbench latency does
not replace cold-start end-to-end measurement.

`tools/vj_commit_gate.sh` is a broad rig operation per the testing framework;
run only inside the reserved whole-rig job after inspecting its current behavior.
For this documentation change, run privacy/diff/reference checks, not unrequested
hardware jobs. No hardware qualification is claimed by this document.

## 8. Fast debugging loop and tolerance rules

### 8.1 Artifact contract

Proposed `trace.{hpp,cpp}` API:

```cpp
bool dump_tensor(const TensorView&, const TraceKey&, TraceWriter&, Diagnostic&);
bool capture_state(const StateView&, const TraceKey&, TraceWriter&, Diagnostic&);
```

`TraceKey` includes model/build/plan/graph/module digests, request, step, token
position, layer, node origin, rank, route slot and stage. Manifest entry includes
dtype/endian, logical shape, physical strides/layout/quant scales, valid byte
ranges, state pre/post, payload digest and source/candidate label. Store `.bin`
payloads plus JSON manifest in external gitignored artifacts. Exclude padding
from semantic comparisons unless its initialization is contractual; compare
packed payload and scale bytes separately. Never dump uninitialized padding or
private addresses into a public report. Tracing is OFF normally and completion-
ordered when enabled; don't measure traced runs as production throughput.

### 8.2 Iteration: bisect the first bad boundary, not the final token

1. Reproduce with fixed input IDs, sampling settings, source weights, pack/graph
   hashes, TP and kernel options. Disable pruning/cold/draft/cache changes first.
2. Compare embedding and layer-boundary outputs using oracle inputs and pre-state.
   Find the **earliest** unequal boundary. Binary-search layer prefixes only when
   intermediate agreement is checked: later layers can mask an earlier error.
3. Replay that layer in isolation from the captured input/KV/GDN pre-state.
   Split attention versus FFN, then norm/quant, projection, rope/KV or GDN,
   router, gate-up, activation, down, combine and residual. Use fusion-boundary
   outputs first; disable only the candidate fusion under investigation.
4. For TP: compare per-rank pre-reduction partials, rank ranges and collective
   flags/epochs before the reduced result. For MoE: compare IDs, probabilities,
   original-to-physical mapping and each selected slot before its weighted sum.
5. For cold work: force one known expert cold; compare payload/scales, CPU scalar
   versus SIMD, returned per-slot tensor, then GPU combine. Inspect ticket
   generations and copy completion before blaming arithmetic.
6. Print first offset, expected/actual bit patterns, absolute/relative error,
   ULP distance, finite counts and cosine. Archive the failing small fixture.
   Fix the earliest mismatch, run that target, then layer, then whole model.
7. Rebuild only the changed module/host target; reuse captured weights and
   activations. Re-run the exactness gate before perf, then nightly full parity.
   Hot reload is allowed only with runtime queue drain and re-audited modules
   (`docs/archive/TESTING_FRAMEWORK.md:51`); outstanding cold-copy tickets must drain too.

### 8.3 Tolerances are evidence categories, not escape hatches

| Comparison | Rule |
|---|---|
| IDs, shapes, routes, quant bytes, scale bytes, offsets, masks, state counters | Exact equality; no tolerance |
| Same Ornith kernel/layout/arithmetic policy replay | Bitwise F32/F16 equality at defined outputs/state; distinguish signed zero if the oracle does; reject unexpected NaN/Inf |
| Independent CPU semantic reference | Default diagnostic bound `abs <= 1e-5 + 1e-5 * abs(reference)` for ordinary F32 tiny layers; choose and document tighter/op-specific bounds before tests; this is **not** the VJ-204 release gate |
| Reductions/softmax/SiLU versus independent math library | Report ULP/max error and predeclared op-specific bound; preserve exact route IDs; do not promote tolerance pass to strict parity |
| VJ-205 independent model logits | Cosine at least 0.9999 for every required case/position, all values finite, full vocab and correct shape; report max/mean error too |
| VJ-204 final reference sequence | Exactly 129 valid IDs in order, 129/129; never accept “within tolerance” token IDs |
| VJ-208 SIMD versus scalar packed path | Exact integer dots and approved scale/accumulation contract; adversarial blocks and tails; CPU/GPU strictness proven separately |
| Pruned/changed-quant model quality | Measured score/KLD/per-task limits, not token parity against an unpruned model; retain exact parity for the p=0/no-change baseline |

The CPU interpreter must be numerically independent enough to catch lowering
mistakes: do not compare two invocations of the same binder. Keep the existing
tiny synthetic VM tests as additional regression tests, not the only oracle.

## 9. Risks, explicit fallback and handoff

| Risk / trigger | Response | What remains unproven |
|---|---|---|
| VJ-204 has no end-to-end exact PR by sprint Day 6 | Freeze new VM optimization; narrow to exact existing-kernel graph replay and per-pass reviews | No claim that VJ-205/VJ-209 are complete |
| IR parity slips | Ship AutoCut **Ornith-only on the legacy path**, default-disabled/preview, using the same solver/score validation and explicit CPU capability limits | General IR AutoCut moves to follow-up; at least-two-model gate stays open |
| Legacy fallback needs full CPU FFN but only Down-only adapter is proven | Keep full experts GPU-resident or refuse strict fit; do not advertise the Down adapter as general CPU expert execution | Full cold-expert speed/quality and overlap |
| New generic kernels exceed 1% regression or spill/resource limits | Keep the exact optimized binding selected; generic VM remains opt-in | Two-block/generic-kernel migration |
| CPU FP order differs or fused combine rounds differently | Preserve original quant boundaries, ordered slots; keep strict path on verified backend until corrected | CPU cold-path strict parity |
| SDMA/mapping/NUMA/pinning unsupported or memory lock limit too low | Fail clearly or use an explicitly labelled blocking experimental backend with a remeasured prediction | Async SDMA qualification and expected throughput |
| Measured RAM BW cannot meet 90% | Refuse strict plan; offer explicit capacity choice and concrete hardware alternatives | Never assert placeholder quality/speed as measured |
| Scores missing/stale or calibration distribution changed | Reject strict AutoCut, preserve original model, require rescore/full eval | Quality floor |
| Capacity pruning damages task behavior | Per-task reports, max four-point strict drop; capacity waiver visible; never disable safety gates | General quality guarantee in waived mode |
| Pack rank permutation/corruption/ABI drift | Validate before use; invalidate affected shards or rebuild explicitly | Cache-hit startup until rebuilt |
| Missing frozen contracts or lane ownership | Documentation can proceed; code work waits for VJ-100/VJ-104 review | Compatibility/ownership approval |

The Day-6 Ornith-only fallback is explicitly allowed by
`docs/archive/masterplan/03_ROADMAP_v3_SPRINT.md:79-86`; it must not be relabelled
“general AutoCut” or satisfy VJ-209. No new agent sessions are needed to follow
this plan. Parallel work is by independently reviewed PR seams, not concurrent
ownership of the same rig device.

Every PR handoff records base and patch commits, exact files, changed-line count,
flag defaults, contract dependency, CPU commands/results, captured fixture
fingerprints, rig queue result, byte/token parity, spill/ECC, before/after perf,
remaining unsupported modes and the next smallest failing case. An unrun gate
is marked **not run**, a missing fixture **blocked**, and a prepared design
**proposed**. Only observed results can close a task.
