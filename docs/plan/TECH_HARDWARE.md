<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Hardware lane technical plan

Status: VJ-210 and the CPU part of VJ-213 done in branch; no GPU qualification
is implied. VJ-104 remains a formal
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

### VJ-211 done in branch (`p/vj211`, stacked on contract PR #6)

`core/transport/userptr_staging.{hpp,cpp}` implements the draft async
`Transport` without changing public headers or existing runtime paths. Explicit
`Config::enabled` defaults off. `initialize()` registers two page-sized-multiple
payload slots, each using anonymous page-aligned host VA as GPU VA, checked
pinning, USERPTR|WRITABLE|COHERENT|UNCACHED allocation, and mapping to the selected
KFD GPU ID. This is the existing runtime's USERPTR ioctl sequence isolated behind
`KfdOps`, not a replacement allocator for `Runtime`. No model-name/BAR-size guess
selects it; the caller must select it after its aperture/capability check.

One accepted H2D/D2H operation owns the ring; concurrent submission returns Busy.
Submit only copies descriptors. Wait drives two outstanding exact-byte copies,
retires a slot before reuse, and publishes D2H bytes only after copy-engine
completion. Out-of-order completion cannot overwrite a pending slot. Timeout
(including zero poll) retains work and registrations; failed work drains other
in-flight copies before returning Failed. Issuer-local monotonic tickets reject
foreign/unknown identities and retain repeatable terminal results. Rank count is
one; capabilities report USERPTR only for initialized host/selected-device pairs.
All contract dtypes pass through unchanged, without conversion. Packed dtypes
map explicitly to existing GGML block traits; extents, offsets and transfer sizes
must include complete blocks and metadata. Internal byte-copy chunks may split
blocks, but only the complete operation is published as terminal.

`KfdOps` injects ioctl, pin/unpin and a `CopyEngine`. CPU tests record and validate
VA/size/flags/device arrays and implement exact-byte GPU copies using memcpy.
They cover odd tails, both directions, out-of-order double buffering, EINVAL /
ENOMEM / EFAULT allocation and mapping failures, partial mapping rollback,
pinning failure, enqueue/poll failure draining, cleanup retry, dtype, descriptor
validation, ticket identity and finite/infinite waits. `close()` rejects live
work and retains registered/locked memory on unmap/free failure for explicit
retry. Destruction requires drained work and successful close; persistent cleanup
failure deliberately retains pages rather than risking DMA use-after-free.

The non-CPU `IoctlKfdOps` borrows a caller-owned `/dev/kfd` fd and delegates actual
GPU copies to a supplied queue engine. That engine must perform exact-byte copies,
be nonthrowing, reject enqueue without side effects, and report terminal completion
only after quiescence and system visibility. Neither adapter nor transport opens
a device or changes machine configuration. Payload cache flags match the existing
runtime, but are **not** a verified write-combining policy; no control flags share
the payload slots. Existing `Runtime::alloc_userptr_pinned` remains unchanged.

CPU verification:

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-lane -j2 --target test_userptr_staging test_userptr_staging_real_adapter vj211_real_adapter_syntax
ctest --test-dir build-lane -R '^test_userptr_staging(_real_adapter)?$' --output-on-failure
```

The fake suite also links and runs with the real ioctl adapter compiled in,
without opening a device. Cleanup tests cover both pinning boundaries, short
unmap results, successful unmap prefixes returned alongside errors, and retry
following failed initialization rollback; completed unmaps are not issued twice.
The syntax target compiles both real ioctl adapter and GPU diagnostic harness
without CPU stubs, even in a CPU-only build. GPU builds also expose `vj211_rig`
from the same test source, linked to the unchanged runtime. The diagnostic engine
uses existing `kfd_memcpy_u32` dispatch and intentionally serializes GPU copies;
it requires word-aligned transfers and does **not** qualify asynchronous overlap
or hardware byte tails. Production callers must supply an exact-byte queue engine.

**Exact next step:** owner approval of contract PR #6, then on a reserved rig
build `vj211_rig` and audited code objects in `build-gpu`, set
`VEGAJET_HSACO_DIR`, and run `ops/rig_jobs/VJ-211.sh userptr` on the small-BAR
host and `ops/rig_jobs/VJ-211.sh bar` for the BAR baseline. These jobs require explicit
owner-confirmed small-BAR and BAR-baseline preconditions, respectively; use
separate runs/hosts if needed, without changing firmware or driver settings.
The script does not itself prove aperture size. Its harness checks bit-exact
1 GiB H2D/D2H, measures directional GiB/s and refuses unavailable BAR mappings;
the job checks fresh kernel errors/faults/resets/timeouts and the queue's ECC
record must also be reviewed. No GPU execution, bandwidth, dmesg cleanliness,
byte-tail hardware correctness or support qualification is claimed by CPU tests.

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

### VJ-300 done in branch (`p/vj300`, rebased onto merged contract PR #6)

- `core/transport/xgmi_topology.*` reads numeric KFD nodes, decimal `gpu_id`,
  node `hive_id` and directional `io_links/*/properties`. Link constants and
  flags are verified against Linux `include/uapi/linux/kfd_sysfs.h`:
  <https://github.com/torvalds/linux/blob/master/include/uapi/linux/kfd_sysfs.h>
  (`HSA_IOLINK_TYPE_XGMI=11`, PCIEXPRESS=2, ENABLED=1,
  NO_PEER_TO_PEER_DMA=16). This detects an XGMI link, not its trained generation
  or XGMI 2.0 performance. SKU capability alone never creates an edge. Unknown,
  malformed, disabled, duplicate, no-peer-DMA and cross-hive links fail closed.
- `Peer` reuses `hw::P2pLink`; min/max bandwidth and weight remain raw sysfs
  inventory fields, not calibrated GB/s (`link.gbs` stays zero). Numeric-node
  ordering defines the supplied device inventory. Hives exclude unknown ID zero.
  Ring selection requires a homogeneous ISA and a directed Hamiltonian cycle
  over the complete supplied inventory (2–8 GPUs); maximizes minimum advertised
  bandwidth, then minimizes total weight, then lexicographic ordinal order.
  Larger inventories or a mixed/partial hive require caller-side group selection;
  the probe deliberately refuses to infer connectivity through CPU/PCIe hops.
- `core/transport/xgmi_peer.*` implements the unchanged `Transport` contract.
  One `PeerGroup` owns communicator progress, one `PeerTransport` per rank;
  descriptors are copied at submit, callbacks execute only during positive waits.
  One pending operation per rank returns Busy on saturation. Tickets have unique
  live-instance issuers and monotonically increasing IDs; terminal waits repeat.
  Collective participants submit matching f32/f16 counts/dtypes; incomplete
  participation blocks an infinite wait until another rank instance submits;
  finite waits return Pending/Timeout, never cancellation. Group state and backend
  callbacks are serialized internally. Zero timeout polls without side effects. Wait deadlines are
  checked between quiescent backend actions, not inside a callback; adapters must
  bound callback execution. Caller must drain every rank before destruction.
- Borrowed payload and equally sized disjoint scratch regions carry real KFD
  allocation handles. The local `KfdOps` seam maps each handle to the complete
  KFD GPU-ID vector and reports a successful prefix, including failure/throw.
  Partial mappings roll back only that prefix. `close()` rejects pending work,
  reports unmap failures for retry, and must be checked before freeing storage;
  after teardown starts, partially unmapped groups refuse new work and capabilities;
  destructor cleanup is best effort. Mapping callbacks acquire only mappings
  this group owns; do not pass an allocation with pre-existing borrowed mappings
  unless the future adapter preserves those registrations. A failed constructor
  rollback explicitly requires caller recovery before releasing allocations.
- Ring scheduling partitions uneven chunks without padding; each chunk travels
  along n-1 peer-copy/reduce hops then n-1 peer-copy broadcasts. `add` is a backend
  operation, not a CPU dereference of GPU memory. f16 accumulation rounds at each
  hop; no bit-exact equivalence to a different reduction order is asserted.
  Copy/add errors or exceptions become terminal ExecutionFailed on all collective
  tickets, only after backend accesses quiesce. No automatic retry or fallback.
  `preferred_link()` is a separate policy query; absent XGMI permits explicit
  Bar0P2p selection only with an observed PCIe cycle and successful peer mapping.
- Synthetic two-/four-card hive and PCIe fixtures have no device location strings.
  CPU fake tests exercise f32/f16 sums on 2/3/4 ranks, empty/short/uneven chunks,
  exact ring-edge schedule, asymmetric/invalid links, bounds, tickets, finite
  waits (including missing-rank infinite waits), copy/add failures and exceptions,
  partial mapping rollback on failure/throw, teardown retry and explicit PCIe selection.
  `cmake/lanes/vj300.cmake` builds only the standalone `vj_xgmi`, `test_xgmi`
  and read-only sanitized `vj_xgmi_links` inventory probe. The probe respects
  rig_queue's comma-separated ordinal card mask; fixtures verify subgroup selection.
  No runtime selection,
  public contract, legacy mailbox/kernel or frozen oracle path is changed.

Exact CPU checks:

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-lane --target test_xgmi vj_xgmi_links -j2
ctest --test-dir build-lane -R '^vj300_' --output-on-failure
```

**Exact next step:** reconcile the local `KfdOps` seam with merged VJ-211
(the CPU XGMI backend currently retains its own injectable seam), then implement the
real runtime map/copy/add adapter using checked `Runtime::map_to_gpus` semantics
and a no-spill reduction kernel. No hardware adapter or new live runtime dispatch
is claimed by this CPU lane. Once that adapter and the physical bridge exist,
install direct executable hardware runners specified by
`ops/rig_jobs/VJ-300.sh` and `VJ-301.sh`. They consume `PCIE_GOLDEN` and the queue's
`VEGAJET_CARD_MASK`, must propagate failures and produce sanitized artifacts;
no invented CLI switches or fake GPU results stand in for those runners. The job
lists fail closed if runner variables are absent; absent XGMI exits 77 (skip),
not success. Run them with bash from the repository root, supplying ascending
`RIG_CARDS` and `XGMI_CARD_COUNT`. Preserve queue JSON, six-block ECC deltas,
bandwidth, latency vs PCIe golden and 129/129 reference parity before any support
claim. GPU execution and VJ-301 qualification remain pending.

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
ctest --test-dir build-lane -R '^(test_gpu_family|test_hardware_report|vegajet_cli_help|vegajet_doctor_dry_run|test_cli_reference)$' --output-on-failure
```

Run the existing tests of every modified target as well. On a suitable rig,
use the single-owner wrapper, for example `tools/rig_queue.sh --cards 0 --
<test-command>`; reserve the complete participating set for collectives. Choose
actual test commands and models from the then-current rig job, not fabricated
command lines. Iterate: reproduce with a synthetic CPU fixture, fix one boundary,
rebuild only affected targets at `-j2`, rerun scoped tests and audit the diff;
then queue the smallest hardware test and attach its observed evidence.

## Done in this branch

VJ-210 and CPU VJ-213 are **done in branch**, not hardware-supported:

- `vj_gpu_family` is a standalone CPU static library (no `vegajet_core` link).
  `core/gpu_family.*` classifies six nominal variants, separates exact byte/CU
  inventory from SKU defaults, and keeps unknown/mixed-ISA cases explicit.
  Revision -1 means no validated revision selector; byte revisions are accepted
  but conflicting KFD/DRM revisions fail closed. Shared IDs use CU/memory and,
  for Pro VII, its AMD subsystem discriminator. Up to 256 MiB reserved VRAM below
  nominal is tolerated for SKU matching; actual bytes are never rounded in output.
- Seven synthetic fixture trees cover the five requested cases plus Pro VII and
  unknown. CPU tests cover malformed/missing properties, wrong vendor/device/ISA,
  revision mismatch, duplicate DRM mapping, numeric node sorting, local memory
  summation/overflow, exact reserved bytes, and mixed-ISA warnings.
- `doctor --report [--root DIR]` prints versioned anonymized JSON;
  `qualify [--root DIR] [--out FILE]` exclusively creates a CPU skeleton (default
  `qualification.json`). Absent KFD gives `needs-rig`, present KFD gives `not-run`:
  neither claims GPU execution. No GPU device is opened or selected. CLI tests
  parse both JSON outputs, check destination/symlink refusal and identifiers.
- `cmake/lanes/hwprof.cmake` adds only this lane's library/tests and CLI linkage.
  No public contract, runtime selection, calibrated profile or top-level CMake
  was modified. `release/docs/CLI_REFERENCE.md` documents all fields/units and
  the existing CLI reference test now includes `qualify`. Four previously
  undocumented sampler/loader environment variables were documented to repair
  the pre-existing reference drift observed in that test.
- Release Ninja configuration and the targeted `test_gpu_family vegajet -j2`
  build succeeded; the anchored five-test command above passed all five tests.
  The branch diff privacy scan is the required gate here; the full-history
  privacy audit is known to fail on history unrelated to this branch.

### Exact remaining rig sequence (not executed here)

1. On each SKU, first run the CPU-built inventory binary, inspect family/CU/exact
   bytes against local inventory, and ensure the exported JSON has no identity:
   `build-lane/vegajet doctor --report > inventory.json`.
   Run `build-lane/vegajet qualify --out qualification.json` once in a new results
   directory. With KFD present its steps must remain `not-run`, not passed.
2. The owner supplies a GPU-enabled binary (`RIG_BIN`), matching code objects
   (`HSACO_DIR`), an approved model (`MODEL`) and golden capture (`GOLDEN_DIR`).
   For each selected single card, use the following exact commands; card zero
   is an example selection, not an instruction to reserve all cards:

   ```sh
   tools/rig_queue.sh --cards 0 --timeout 1800 --label hwprof-soak -- \
     "$RIG_BIN" soak --gpu 0 --seconds 600 --gib 12 --hsaco-dir "$HSACO_DIR"
   VEGAJET_HSACO_DIR="$HSACO_DIR" python3 tools/golden_capture.py --model "$MODEL" --vegajet "$RIG_BIN" \
     --tp 1 --cards 0 --decode-tokens 129 --out rig-results/hwprof-candidate
   python3 tools/golden_compare.py "$GOLDEN_DIR" rig-results/hwprof-candidate \
     --max-drop-pct 1 --json
   python3 tools/token_compare.py "$GOLDEN_DIR/parity_code.tokens" \
     rig-results/hwprof-candidate/parity_code.tokens --json
   ```

   `golden_capture.py` reserves its own jobs through `rig_queue.sh`; do not nest
   the wrapper. A reference for the same SKU is required; do not waive hardware
   mismatch or missing artifacts. The explicit `--gpu 0` prevents multi-card
   initialization during soak. Twelve GiB fits the smallest 16 GiB SKU; this is
   a diagnostic subset, not full-capacity qualification. MI100 runtime/ISA gating
   remains VJ-212/VJ-307 work; do not bypass refusals to run these examples.
3. Capture before/after counters for all six RAS blocks under the same rig
   reservation, require 0 UE/DE delta and retain the queue JSON plus raw private
   rig evidence. The existing soak only observes UMC CE and cannot certify that
   gate alone. Require 129/129 exact reference parity, 0 B private segment/spill
   from the load/ISA gates, and no greater than 1% perf regression. Failed or
   unavailable gates stay pending; CPU JSON cannot set them to passed.
4. Review sanitized evidence before manually attaching any qualification record.
   No automatic GPU qualification runner or uploader is implemented here. Three
   independent accepted community runs remain necessary for community verified
   status. USERPTR, XGMI, MFMA performance, remote CI, owner contract approval
   and all actual support declarations are still open, not implied by this work.
