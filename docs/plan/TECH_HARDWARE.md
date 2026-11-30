<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Hardware lane technical plan

Status: planning only; no GPU qualification is implied. VJ-104 remains a formal
integration gate; the owner authorized branch-only preparatory work before it.
Existing `hw::Profile` and `hw::Gpu` remain the inventory contract. Never expose
hardware identifiers or location in a community report; no card is supported
until its qualification evidence is reviewed.

## VJ-210: family detection

Add a small CPU-only `core/gpu_family.{hpp,cpp}` library and
`tests/test_gpu_family.cpp`, wired in `cmake/lanes/hwprof.cmake`. Probe KFD
`sys/class/kfd/kfd/topology/nodes/*/properties` and memory-bank properties
under a configurable root, and match the KFD render minor with the DRM
`sys/class/drm/renderD*/device` vendor, device and subsystem identifiers. Sort
nodes numerically. Match only AMD and require consistent ISA; ignore CPU nodes.
Expose actual CU count and local memory bytes separately from nominal SKU values;
peak bandwidth is an estimate, never the `hw::Gpu` calibrated streaming value.
Use existing `hw::Profile` / `CardCapabilities` for consumers, not a second
public inventory schema. Unknown missing, conflicting or ambiguous fields must
remain unknown, not guessed. PCI device ID alone cannot distinguish every SKU:
for example 0x66a1 is shared by MI50 and Radeon Pro VII; use validated subsystem
identifiers where available and explicitly report ambiguous identities otherwise.
Mixed-ISA cards cannot form one TP profile. Test one MI50-32, three mixed-size
MI50s, MI60, Radeon VII, Pro VII and MI100, plus unknown/missing/mismatched
properties and duplicate DRM entries. Fixtures contain synthetic values only.
Record nominal defaults (CU, memory, HBM peak BW, PCIe generation, XGMI, BAR
expectation and power cap) with provenance; a capability is not proof of an
actual link, available aperture or configured power cap.

## VJ-211: USERPTR staging, PR after VJ-210

`core/kfd_runtime.cpp::Runtime::setup_allreduce_mailbox()` already falls back
from BAR peer buffers to `alloc_userptr_pinned`; `Runtime::alloc_userptr_pinned`
already uses `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` with
`KFD_IOC_ALLOC_MEM_FLAGS_USERPTR`, WRITABLE, COHERENT and UNCACHED and maps via
`AMDKFD_IOC_MAP_MEMORY_TO_GPU`. Extend that existing path and
`include/vegajet/transport.hpp` adapter rather than adding a second allocator.
Select staging when actual aperture or peer mapping is insufficient, not merely
because a model is expected to lack large BAR. Distinguish payload and flag cache
policies; do not assume COHERENT|UNCACHED is verified write combining. Handle
`mlock` failure, allocation, partial map rollback, unmap/free, lifetime and
ordering explicitly, with no silent transport success on failure. `map_to_gpus`
currently requires `n_success == n_devices`, while `free_buffer` unmaps all IDs;
cover partial mapping and cleanup before relying on it. CPU-injected ioctl tests
exercise every failure boundary; rig parity and ordering require reserved cards
with peer BAR disabled. Do not modify the kernel driver or machine configuration.

## VJ-212: gfx908 build and port, separate PR

`CMakeLists.txt` already passes `--offload-arch=${VEGAJET_GFX_ARCH}` and has a
`gpu-gfx908` preset. Build each `ops/kernels/*` object for gfx908, retaining the
`vj_hsaco_gate` private-segment gate and `vj_isa_scan`; adjust their ISA-specific
rules in `core/hsaco_gate.*` and `core/hsaco_isa_scan.*` only with fixtures.
`core/kfd_runtime.cpp::enumerate` and `core/gpu_select.cpp::scan_topology`
currently filter for gfx906: add explicit per-device arch selection and refuse a
mixed-ISA TP group. Audit each inline instruction, wave64 assumption and resource
metadata against gfx908, build and test no-spill code before adding MFMA. gfx908
adds MFMA and accumulator registers; gfx906 dot kernels do not automatically
become matrix-core kernels. CPU fixture tests validate dispatch and mismatch
refusal; compilation alone is not numerical parity or qualification.

## VJ-213: community reports

Add a standalone CLI implementation dispatched with minimal `cli/main.cpp`
changes. `doctor --report` emits versioned JSON on stdout containing only
anonymized inventory and explicit estimate/unknown labels; document every field,
units and exit behavior. Do not publish raw UID, node, PCI location, hostname,
serial, firmware identifier or machine paths. If no secure hash with an explicit
privacy policy is available, omit the UID rather than use an unsalted guessable
hash. `qualify` writes a versioned results JSON to an explicit destination,
reports each GPU step as `needs rig` without `/dev/kfd`, and never claims parity,
soak or ECC passed without actual evidence. Validate output, error/overwrite
behavior and no-identifier guarantees using fixture roots and a JSON parser.
Upload is always an explicit user action. Qualification requires parity,
ten-minute soak and zero ECC delta; community verification requires three
independent accepted runs, not three reports from one run.

## VJ-300/301: XGMI transport and rig qualification

Build VJ-300 on VJ-211: parse topology I/O links and hive IDs, retaining unknown
and cross-hive distinctions. A shared hive or XGMI capability alone does not
prove peer mapping or bandwidth. Extend the existing `Runtime::map_to_gpus`
peer mapping with `AMDKFD_IOC_MAP_MEMORY_TO_GPU`, checked `n_success`, rollback
using `AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU`, and explicit transport selection;
reuse `hw::P2pLink` and the `transport::Transport` contract. Inject ioctl and
link probes for CPU tests, including no links, asymmetric links, partial map,
cleanup and same-ISA rejection. VJ-301 is a separate physical-bridge rig PR:
queue all participating cards, verify topology and peer accesses, compare
collective results to a CPU oracle and collect sanitized throughput and ECC logs.
The backlog's three-card raw throughput target is >205 tok/s; an absent bridge
is a skip, not a pass.

## VJ-307: MI100 MFMA prefill

After gfx908 correctness, add gfx908-specific MFMA prefill kernels beside
`ops/kernels/vj_prefill_gemm.hip` and select them through existing dispatch.
Handle accumulator layout, AGPR/VGPR pressure, tails, quantization and wave64
explicitly. CPU oracle tests cover dimensions and tails; code-object audit checks
ISA and zero private segment. Rig tests compare 129/129 reference outputs,
ECC and power/thermal safety, then measure prefill against MI50; target >=2x
prefill is measured, not inferred from matrix-core peak rates.

## VJ-312: gfx900 fallback

On a separate branch, add gfx900 code-object builds and fallback quant kernels
where gfx906 `v_dot4`/`v_dot8` are absent, using supported integer or FP16 unpack
operations. Add explicit ISA dispatch/refusal and CPU scalar oracles, then gated
no-spill builds. A reserved MI25 rig must prove parity and actual 30B MoE serving;
no timing or support claim follows from fixture tests alone.

## Fastest safe order and evidence

1. VJ-210 inventory and fixture tests; VJ-213 CPU report can follow immediately.
2. VJ-211 CPU-injected failure tests and staging path; in parallel, VJ-212
   gfx908 build/ISA audit; neither requires a GPU to begin.
3. VJ-300 CPU mapping/topology work after staging. Independently begin VJ-312
   scalar-oracle work. Complete VJ-104 approval before integration.
4. Reserve the appropriate hardware for VJ-211 parity, VJ-301 bridge tests,
   VJ-307 MI100 qualification/performance and VJ-312 MI25 serving. Capture each
   rig queue JSON and preserve zero-spill, exact parity and zero ECC-delta gates.

CPU iteration (replace targets and anchored test names with the actual lane PR's
registered names):

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-lane -j2 --target test_gpu_family vegajet
ctest --test-dir build-lane -R '^(hwprof_.*|vegajet_cli_help|vegajet_doctor_dry_run)$' --output-on-failure
bash tools/privacy_audit.sh
```

Run the existing tests of every modified target as well. On a suitable rig,
use the single-owner wrapper, for example `tools/rig_queue.sh --cards 0 --
<test-command>`; reserve the complete participating set for collectives. Choose
actual test commands and models from the then-current rig job, not fabricated
command lines. Iterate: reproduce with a synthetic CPU fixture, fix one boundary,
rebuild only affected targets at `-j2`, rerun scoped tests and audit the diff;
then queue the smallest hardware test and attach its observed evidence.

## Done in this branch

This document records the plan only. The VJ-210 and VJ-213 implementations,
CPU test results, privacy audit and commit status must be recorded from actual
execution; they are not established by this document. No GPU or bridge test,
remote CI, approval, qualification, parity or performance result is claimed.
