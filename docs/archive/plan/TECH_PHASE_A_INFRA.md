<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Phase A infrastructure: implementation and integration plan

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

Scope: VJ-101, VJ-102, VJ-105 through VJ-111. Source of acceptance is
`backlog/ISSUES_v3_SPRINT.csv`, supported by the sprint roadmap, audit, and
`docs/archive/briefs/A2_refactor_hardening.md` / `B8_easy_run_qol.md`.
The oracle stays frozen. CPU checks cannot certify GPU parity, throughput,
resource use, ECC, or the complete CI matrix.

## Status on this branch

| Ticket | Branch result | Remaining gate |
| --- | --- | --- |
| VJ-101 | `docs/archive/REPO_MAP.md`: integration map, build/test targets, 25 ranked file:line refactor items | Owner review; GPU/rig parity is not certified by a map |
| VJ-102 | In-repo artifacts: `METRICS_MANIFEST.md`, `DCO.md`, DCO section in `CONTRIBUTING.md`, `docs/HYGIENE_OWNER_CHECKLIST.md` | Owner actions (branches, releases, Discussions, DCO bot, branch protection, PolyForm wording, METRICS json generator) |
| VJ-105 | **Tooling done**: `tools/golden_capture.py` (one rig command per capture, every GPU step through `tools/rig_queue.sh`, `--dry-run` on CPU) and `tools/golden_compare.py` (parity / KLD / perf / hw gates, documented tolerances); CPU tests in `cmake/lanes/golden.cmake` | Publish actual rig artifacts under `rig-results/golden` (needs the rig) |
| VJ-106 | Shared config, stable errors and leveled logger; common CLI initialization and serve wiring; CPU tests | Incremental migration of legacy per-command diagnostics is intentionally not an oracle rewrite |
| VJ-107 | Existing telemetry, queue and code-object gates inspected, not changed | Actual 10,000-dispatch soak and deliberately bad code-object refusal on rig |
| VJ-108 | Advisory kernel-range rule, localhost default retained, explicit LAN opt-in, bearer authentication and live mock HTTP tests | Deployment / external-network exercise on rig; TLS belongs at a trusted proxy |
| VJ-109 | Four presets, scoped format/tidy target, `unit-cpu` and gfx906/gfx908 compile matrix | Remote CI execution and GPU toolchain compilation not observed on this CPU host |
| VJ-110 | Oracle file untouched; no feature defaults changed | Separate staged-sidecar inventory and default-OFF checks |
| VJ-111 | Not run; no release tag | All prerequisites, full-rig nightly and owner release approval |

## Configuration and security contract implemented here

`core/config.hpp`: `Config`, `ConfigEnv`, `load_config`; implementation in
`core/config.cpp`. Effective precedence is **environment > CLI > file >
defaults**. Default file is `vegajet.toml` in the current directory; an absent
implicit file is fine, an unreadable or missing explicit `--config FILE` is not.
The supported flat TOML subset contains `host`, `port`, `api_key`, `log_level`.
Strings use double quotes and JSON-compatible escapes; comments outside strings
are supported. Tables, single quotes and multiline TOML strings are not supported.

| Field | CLI | Environment | Default |
| --- | --- | --- | --- |
| host | `--host` | `VEGAJET_HOST` | `127.0.0.1` |
| port | `--port` | `VEGAJET_PORT` | 8080; zero allows ephemeral ports |
| api_key | `--api-key` | `VEGAJET_API_KEY` | empty: authentication disabled |
| log_level | `--log-level` | `VEGAJET_LOG_LEVEL` | info |

All operational CLI commands enter common configuration initialization in
`cli/main.cpp::run_cli`. Help/version remain config-independent. Serve uses the
same loader in `cli/serve_cmd.cpp::parse_serve_args` and inherits `Config` in
`ServeConfig`; command-specific engine/model options remain with existing parsers.
Common flags are removed before the other command parsers run. Existing GPU
selection errors and new configuration errors use the logger; existing engine
return types and legacy command diagnostics deliberately remain compatible.

`core/vj_error.hpp::Error` carries immutable numeric codes: Config=1001,
Usage=1002, Io=1003, Unauthorized=1004, Runtime=1005. Public symbolic names are
`VJ_CONFIG`, `VJ_USAGE`, `VJ_IO`, `VJ_UNAUTHORIZED`, `VJ_RUNTIME`.
`core/log.cpp::{parse_log_level,set_log_level,log}` provides atomic threshold
selection and serialized stderr output; debug/info/warn/error/off are accepted.
The loader never logs a configuration dump or secret.

Non-loopback serving requires **explicit `--host 0.0.0.0`**, even when a file or
environment requests it. Environment precedence still wins over that option.
`core/server.cpp::OpenAiServer::start` rejects empty listen addresses (which
otherwise mean wildcard to `getaddrinfo`). The existing IPv4/IPv6 resolver and
bind/listen code remain intact. `OpenAiServer::Impl::route` authenticates every route
before dispatch, including health, metrics and OPTIONS. Headers are already
normalized by the existing `parse_http`; duplicate authorization headers are
rejected. `core/api_auth.hpp::{constant_time_equal,api_key_authorized}` avoids
secret-prefix-dependent early exits. Wrong/missing bearer credentials receive a
401 JSON error with `VJ_UNAUTHORIZED` and `WWW-Authenticate: Bearer`. Lengths and
the fixed scheme are public; comparison work may depend on lengths, not contents.

Prefer the API-key environment variable over command-line arguments (process
list/history exposure); restrict config-file permissions. Empty env key explicitly
disables authentication. Never expose an unauthenticated listener on an untrusted
network. Bearer authentication is not encryption, rate limiting, or tenant isolation.

`core/doctor_rules.cpp::{kernel_range_check,run}` reuses the established
`core/host_preflight.cpp::{parse_kernel_release,kernel_check}` qualification rule.
Linux 6.12 through 7.0 is recognized; unqualified 6.x, out-of-range and unreadable
releases are WARN, never FAIL merely because of their release. Qualified 7.0 is
PASS. Existing device, permission and power failures are not weakened.

## Exact integration map and next implementation steps

### VJ-101 — repository map / bounded refactor list

Create `REPO_MAP.md` from `CMakeLists.txt` targets and these boundaries:
`cli/main.cpp::run_cli`, `core/kfd_runtime.cpp::Runtime`,
`core/engine_factory.cpp`, `models/registry.cpp`, `ops/layer_plan.cpp`,
`core/server.cpp::OpenAiServer`, and `tools/ci_regression.py`.
Record at most 25 PR-sized items with file:line references from the integration
revision. Separate extraction candidates from frozen code and note CPU vs rig
ownership. Do not equate this technical plan with that ticket's separate artifact.

**Done in this branch.** `docs/archive/REPO_MAP.md` maps all 30 top-level directories and
the named subsystems (with `cli/main.cpp:180`, `core/kfd_runtime.cpp`,
`core/engine_factory.cpp:8`, `models/registry.cpp:22`, `ops/layer_plan.cpp:213`,
`core/server.cpp:386`, `tools/ci_regression.py`), the principal build targets and
the ctest inventory per `cmake/lanes/*.cmake`, and ranks 25 refactor items with
`wc -l` or file:line evidence, marking the frozen Ornith oracle and every item
that needs a rig run. Exact next step: owner review; no code was refactored.

### VJ-102 — release hygiene, not bulk source churn

Inspect `LICENSE`, `README.md`, `.github/workflows/ci.yml`,
`.github/workflows/cpu-ci.yml`, `tools/privacy_audit.sh`, and
`tools/ci_regression.py::{stage_privacy,stage_selftests}`. Add
`METRICS_MANIFEST.json` and a generator for README counts (new tool) rather than
hand-updating benchmark claims. Check approved licensing decisions before
removing obsolete notices; preserve AGPL provenance. Add DCO checks independently
of runtime jobs. Branch cleanup, PR/Discussions changes and release policy require
owner review; no history rewriting or remote mutation in this lane.

**Done in this branch (in-repo artifacts only).** `METRICS_MANIFEST.md` lists the
bench scorecard, Prometheus, JSONL and golden-capture fields with units and
source line references. `DCO.md` carries the DCO 1.1 text and policy, and
`CONTRIBUTING.md` gained a short DCO section with the `git commit -s` rule and the
pre-`3362577` exception. `docs/HYGIENE_OWNER_CHECKLIST.md` lists the owner-only
actions with exact commands and observed state: branches, the AGPL release
cleanup, PolyForm wording, PR #1, Discussions, DCO CI/branch protection,
`METRICS_MANIFEST.json` generator and the history-scan decision. No branch,
release, tag, GitHub setting or workflow was changed. Exact next step: owner
runs the checklist in its stated order; the `METRICS_MANIFEST.json` generator is
a code/CI follow-up.

### VJ-105 — golden references before runtime hardening

Use `cli/bench.cpp::run_bench`, `models/ornith/ornith_gpu.cpp::run_ornith_gpu`
(read-only oracle), `core/bench_json.cpp::{parse_log,to_json,from_json}`, and
`tools/ci_regression.py::{gpu_matrix,evaluate}` to capture logits/parity vectors,
performance scorecards and hardware-profile snapshots. Publish sanitized inputs,
revision/toolchain/architecture, hashes and exact flags with artifacts in
`rig-results/golden`. Do not replace missing GPU measurements with CPU mocks.
The current benchmark outputs are not automatically a new golden reference.

**Done in this branch (tooling; the artifacts still need the rig).** One command
per capture, and one command to compare a later capture against it:

```bash
# 1. print the plan on any host (no GPU, no device node, no directory created)
python3 tools/golden_capture.py --model MODEL --dry-run

# 2. capture on the rig: every GPU step goes through tools/rig_queue.sh
python3 tools/golden_capture.py --model MODEL --cards 0,1,2 --vegajet build/vegajet
python3 tools/golden_capture.py --model MODEL --rig --priority 1 --timeout 5400   # whole rig

# 3. later capture, compared against the golden one
python3 tools/golden_compare.py rig-results/golden/2026-12-01 rig-results/golden/2026-12-04
python3 tools/golden_compare.py GOLDEN CANDIDATE --kld-max 0.02 --max-drop-pct 2 --json
```

Each capture directory holds `perf.json` (`vegajet bench --json-out`, schema
`vegajet.bench.v1`), `parity_code.tokens` (the 129-token greedy code-prompt
vector of `--dump-tokens`, the same vector the nightly gate compares),
`logits.vjlg` (full-vocabulary held-out logits, VJLG v1), a sanitized
`hw_profile.sanitized.json` and `doctor.json` (PCI addresses, unique ids,
firmware strings and command lines masked with `<masked>`), one `<step>.log` per
step, and `manifest.json`: SHA-256 and size of every artifact, git commit /
branch / dirty flag, toolchain (`cc --version`, `vegajet --version`), host shape,
and the exact argv and duration of every step. A failed step does not abort the
capture — the manifest is still written with `"ok": false` and the process exits 1,
so a partial set is never mistaken for a complete one.

`tools/golden_compare.py` gates, with the numbers documented in its docstring:
exact parity (0 tolerance), mean KLD ≤ 0.045 nats plus top-1 agreement ≥ 0.99 on
the full-vocabulary logits (`eval/kld.py` reads VJLG directly), no throughput
metric down more than 2% with spill 0 B / UE 0 / DE 0 / TMem < 75 °C (65 °C before 2026-12-11) (reuses
`tools/bench_compare.py`), and identical hardware identity (CUs, memory kind,
clocks, power cap; calibrated bandwidth may drift 3%). Blocked on the rig: a real
capture. CPU coverage is `golden_tools_cpu` and `test_sampler_logits_dump`
(`cmake/lanes/golden.cmake`).

### VJ-106 / VJ-108 — host-only integration, implemented above

Touch points are `core/config.{hpp,cpp}`, `core/vj_error.hpp`,
`core/log.{hpp,cpp}`, `core/api_auth.hpp`, `cli/main.cpp`,
`cli/serve_cmd.{hpp,cpp}`, `core/server.{hpp,cpp}`, and
`core/doctor_rules.{hpp,cpp}`. Keep the existing public request parser and runtime
error-return interfaces; migrate additional command-specific diagnostics one
small PR at a time. Tests live in `tests/test_infra_config.cpp` and
`tests/test_infra_http_auth.py`, registered only by `cmake/lanes/infra.cmake`.
That lane also adds the new sources to `vegajet_core`; top-level CMake is untouched.

### VJ-107 — three independent safety changes, then one soak

**CPU zero-spill preflight done in branch `w2/cold-unpack`.**
`load_hsaco_staged` (shared by initial load and reload) now calls
`gate::validate_load_no_spill` before GPU allocation. It reuses the bounded
ELF64/AMDGPU MessagePack reader in `grid_planner`, requires per-kernel private
segment metadata, and rejects nonzero private segment, SGPR spill or VGPR spill
counts. Missing/truncated metadata, overflowing ELF note/section bounds and
non-AMDGPU objects fail closed. Only exact `VJ_ALLOW_SPILLS=1` waives spill
counts/size, with a warning; it never waives malformed metadata, code-size,
VGPR/occupancy or other ISA gates. It is a **load-only diagnostic override**:
dispatch still refuses scratch kernels and this change adds no scratch backing.
Synthetic ELF CPU tests cover clean, each spill field, strict override values,
missing metadata, wrong machine, malformed/truncated notes and wrapping offsets.
Power/clock settings and telemetry collectors are untouched.

**Exact rig step (not run here):** with the existing GPU build and owner-provided
`CLEAN_VM_HSACO`, `SPILL_VM_HSACO` (a valid deliberately spilling VM object), and
`BASE_HSACO` paths, execute:

```sh
tools/rig_queue.sh --cards 0 -- env -u VJ_ALLOW_SPILLS build-gpu/test_universal_vm_gpu "$CLEAN_VM_HSACO" "$BASE_HSACO"
tools/rig_queue.sh --cards 0 -- env -u VJ_ALLOW_SPILLS build-gpu/test_universal_vm_gpu "$SPILL_VM_HSACO" "$BASE_HSACO"
```

Require clean load/parity PASS (not SKIP), and spilling load exit 1 with
`zero-spill preflight` before module publication. Also exercise staged reload of
that spilling object while retaining the prior module, then the existing 10,000
dispatch soak and 129/129 oracle parity; attach queue JSON, zero scratch and zero
ECC deltas. The earlier ELF-only work did not supply a live-reload/soak harness.
The timestamp-weighted power/T-25 logic and ring-full forced publication were
already present at the VJ-107 continuation baseline; they are not new fixes in
this branch. The continuation adds shared publication/completion primitives and
CPU regression coverage (including those existing fixes). Whole-rig acceptance
below is not marked complete.

* Power/T-25: `core/power_telemetry.hpp::PowerWindow::{add,avg_w}` and
  `Card::{observe,verdict}`, `summarize`, `report`; retain timestamp-weighted
  windows, cutoff clipping, missing/incomplete telemetry and cap-drift failures.
  Extend `tests/test_power_telemetry.cpp` and `tests/test_bench_json.cpp`, then
  `core/bench_json.cpp::{parse_line,to_json,from_json}` only if schema changes.
  The actual collector is `models/ornith/ornith_gpu.cpp::HwmonSampler::{sample,stop}`
  and the final check in `run_ornith_gpu`; these are frozen inspection references,
  **not authorized edit sites**. Fix shared policy outside the oracle; any needed
  collector change must be a new sidecar/adapter behind an approved default-OFF
  path, not a hand-split or silent edit of the oracle.
* AQL: `core/kfd_runtime.cpp::aql_wait_space`, `Runtime::{create_aql_queue,
  enqueue_kernel,submit_batch,ring_doorbell,wait_idle}` and
  `core/kfd_runtime.hpp::KfdAqlQueue`. Preserve release/acquire publication,
  doorbell progress while waiting for ring space, spare barrier space and bounded
  waits. Extend `tests/test_aql_ring_deadlock.cpp` with full-ring, wraparound,
  early-doorbell and timeout cases before changing the implementation.
* Code-object rejection: `core/kfd_runtime.cpp::Runtime::{load_hsaco,
  load_hsaco_staged,reload_hsaco}`. Reuse
  `core/hsaco_gate.cpp::{evaluate,check_code_object_file,elf_function_sizes}`,
  `core/hsaco_isa_scan.cpp::{scan_code_object,scan_code_object_file}`, and
  `ops/kernels/hsaco_gates.txt`. Assert private segment zero, expected ISA,
  VGPR/LDS bounds and valid ELF metadata before allocation/publication; failed
  reloads must retain the old module. Reuse fixture-based gate/ISA tests and
  reject deliberately malformed or spilling objects on the rig.

Existing implementations already contain hardening; verify their coverage before
adding parallel mechanisms. Acceptance still requires 10,000 real dispatches
without a hang, resource-refusal evidence and unchanged oracle outputs.

**Done in branch (VJ-107 host continuation):**

* `core/kfd_aql.hpp` supplies the exact header-last release store,
  write-index-before-doorbell publication and bounded completion wait used by
  the real `Device` path and the CPU mock. Negative signals are failures, not
  successful completion. Failed waits retain kernarg ownership. Publication
  handles the sequence counter wrapping through zero; malformed ring/free-space
  requests fail closed instead of unsigned underflow or null dereference.
* `test_kfd_vj107` holds a CP asleep behind an unnotified doorbell with six
  staged packets in an eight-slot ring, demonstrates no progress, then calls the
  live space guard and verifies 10,000 ordered payloads. Repeat across sequence
  zero for 20,000 total, plus a paused header-last reader, no-consumer timeouts,
  negative signal and no kernarg retirement from read-index progress alone.
* T-25 was already timestamp-weighted in the shared policy; explicit positive
  150 W observations from 1 ms through 25 s remain 150 W in reports, including
  short windows. The existing N-aware cap thresholds remain read-only: 200 W
  passes for two cards but fails for three. No GPU clock/cap writes or frozen
  oracle edits are required or made.
* `ops/rig_jobs/VJ-107.sh` and the VJ-107 step after J2 in `MANUAL_RUN.sh`
  run `vj107_aql_soak`: 10,000 real memset dispatches in batches of at most
  2047, forcing the reserved ring boundary before submission, checking every
  output and bounding completion waits. CPU builds compile the harness but do
  not execute device work. This harness covers AQL, not bad-object reload.
* CPU checks: `cmake --build build-lane --target test_kfd_vj107 -j2` and
  `ctest --test-dir build-lane -R '^test_kfd_vj107$' --output-on-failure`;
  compile the same test and runtime with Clang `-fsanitize=thread` and run with
  `TSAN_OPTIONS=halt_on_error=1`. Keep existing power/report, ring, arena and
  ELF tests in the regression gate.

**Exact next step:** owner runs `MANUAL_RUN.sh`, including the new AQL soak,
then deliberately spilling-object refusal/reload and 129/129 parity, zero
scratch, positive under-load per-card power, zero UE/DE and <=1% performance
regression. None of those GPU observations are supplied by these CPU mocks.

### VJ-109 — repeatable build / reference checks, implemented here

`CMakePresets.json` supplies `cpu-release`, `cpu-asan`, `gpu-gfx906`, `gpu-gfx908`;
CMake 3.21+ is required for preset schema 3. CPU ASan also enables UBSan; GPU
presets select their architecture and require an installed HIP compilation toolchain.
`.clang-format` keeps four-space indentation / attached braces / left pointer
alignment. `.clang-tidy` checks bugprone/performance/portability categories with
swappable-parameter and enum-size style warnings excluded. The `lint` target in
`cmake/lanes/infra.cmake` checks new infrastructure rather than reformatting the
legacy engine. It is available when clang-format and clang-tidy are installed;
CI installs version 18 explicitly. New infrastructure files must stay in the list.

`.github/workflows/ci.yml::unit-cpu` runs CPU CTest, lint and the existing privacy /
regression checks. `build-gpu` uses a gfx906/gfx908 include matrix and compiles
both host CLI and `vegajet_hsacos` in a ROCm toolchain container without device
access. gfx908 is allowed to fail until qualified. The existing sanitizer workflow
`.github/workflows/cpu-ci.yml` remains untouched. Remote CI is a separate gate,
not implied by local CPU success.

### VJ-110 — freeze / flag integration

Leave `models/ornith/ornith_gpu.cpp` byte-identical to the base. Inventory staged
paths against `core/offload/host.cpp::Switches::environment`,
`core/engine_factory.cpp::EngineRegistry::{add,create}`, the provider registration
in `models/ornith/ornith_runner.cpp`, and
`CMakeLists.txt` feature options. Wire only reviewed sidecars through factories /
adapters, verify their environment and CMake defaults OFF, and add CPU tests for
selection/default behavior. Never migrate the oracle by hand; the universal IR
lane replaces it after its own parity gate.

### VJ-111 — nightly gate / release

Run `tools/ci_regression.py::gpu_matrix` and `evaluate` against VJ-105 goldens
using the whole reserved rig; enforce 175.6 tok/s ±1%, 129/129 exact parity,
zero spill and zero ECC delta. Set the throughput tolerance explicitly to 1%
(the helper's default is not the sprint acceptance). Check power/thermal limits
and all prerequisite ticket evidence. Archive sanitized logs and manifests before
the owner approves tagging `v0.1.3`; this branch does not create that tag.

## Fastest safe integration order

1. Approve contracts / ownership (VJ-104), freeze oracle, start VJ-101 inventory.
2. Start golden capture (VJ-105) immediately on the rig, in parallel with hygiene
   and host-only presets/config/auth work. Do not serialize host work on GPU access.
3. Integrate VJ-106 and VJ-108 together with scoped tests; then VJ-109 CI wiring.
4. Review VJ-107 power policy, ELF gates and AQL separately; use one short rig
   smoke after each, then one 10k-dispatch soak after all three.
5. Integrate default-OFF sidecars (VJ-110), rerun CPU tests and privacy checks.
6. Run the full VJ-111 nightly once prerequisites are evidenced; owner tags only
   after the exact parity/performance/resource gates pass.

## CPU / rig verification and iteration loop

On this constrained CPU lane, build only touched targets, always with at most two
jobs (build directories are ignored and never committed):

```sh
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-lane -j2 --target test_infra_config vegajet test_serve_cli test_platform_doctor test_doctor_mock_sysfs test_host_preflight test_server_sse test_server_tools
ctest --test-dir build-lane -R 'infra_|vegajet_cli_help|vegajet_doctor_dry_run' --output-on-failure
ctest --test-dir build-lane -R 'test_(serve_cli|platform_doctor|doctor_mock_sysfs|host_preflight|server_sse|server_tools)$' --output-on-failure
cmake --build build-lane -j2 --target lint
cmake --list-presets
bash tools/privacy_audit.sh
```

The infrastructure unit test covers file/CLI/env precedence, invalid values,
stable errors, logger filtering, constant-time comparison behavior, loopback
option defaults and fake uname strings. The HTTP test starts the actual CLI with
`--mock`, observes its loopback listener, and checks missing/wrong/duplicate keys,
case-insensitive header names, config vs env keys, authenticated generation and
no-key compatibility. No GPU device is touched.

Full CPU CI additionally builds the existing reference targets and runs all
CTest entries, including tool and CLI reference cases; that is broader than this
lane's explicitly scoped local build. Preset ASan/UBSan validation runs in CI or a
separate bounded build, not a claim about the optimized Release run.

Iteration: inspect failing evidence → add the smallest synthetic regression →
change one shared boundary → rebuild its targets → run scoped CTest and lint →
check diff/privacy/oracle unchanged → integrate. Escalate only hardware-dependent
failures to the reserved rig; return actual logs, not inferred passes. After the
last edit rerun the tests. Keep golden artifacts immutable, publish a new manifest
for each run, and document skips, unavailable toolchains and remote-CI status.
## Local verification record

Release Ninja configuration and the eight scoped build targets succeeded with
`-j2`. Infrastructure + help/dry-run CTest: **4/4 passed**. Existing serve,
platform-doctor, mock-sysfs doctor, host-preflight, server SSE/tools and CLI
reference tests: **7/7 passed**. Version-18 format/tidy checks passed for the
scoped infrastructure; unrelated-header diagnostics were suppressed by the
configured header filter. All four configure presets are listed by CMake.
The configured ROCm container tag resolves to an image manifest; its remote build
jobs have not run here.

The repository-wide privacy script stops on the **pre-existing `CLAUDE.md`
symlink** (`unexpected non-file`), before its full scan completes. This is a
release-hygiene blocker, not evidence that the full-history audit is clean.
The lane does not alter that shared file or weaken the audit. Review modified
and added files separately, keep build/lint tooling untracked, and let VJ-102
resolve the baseline audit behavior.

## VJ-114 — io_uring prefetch test flake (P3)

- **Done in branch `p/vj114` (CPU):** fixed premature reaper termination in
  `tests/test_async_table_prefetch.cpp`; removed its quarantine entry and unused
  retry script, preserving the independent privacy self-test in the lane file.
  The original CTest registration is enabled exactly once.
- **Root cause:** the two concurrent reapers counted 20,000 polls, not elapsed
  time. `IoUringBackend::reap()` returns immediately on an idle ring, even with
  `wait_ms > 0`, so both could exit while a submitter was still descheduled.
  This was not a hit-rate assertion, missing CQE, or slot reuse after a resubmit.
  The failing fixture does not register fixed buffers; `33 resubmits` belongs
  to an earlier, passing check.
- **Evidence:** baseline failed 22/500 runs, and 3/500 on CPU 0. Instrumented
  polling failed early in 12/500 runs (for example 326/326 completed/submitted
  at reaper exit); after joining producers, a diagnostic drain recovered all
  1,000 unique completions with byte-exact results in every case. A 100 ms
  delayed producer forced 20/20 old-loop failures, versus 0/20 after the fix.
  Inspection confirmed CQ harvest, resubmit, and pending-operation lifetime
  are serialized by the backend mutex; no backend change was warranted.
- **Fix / regression:** replace the poll budget with a 30-second steady-clock
  deadline and yield after empty reaps. Check both immediate and delayed
  producers, preserving the 1,000-completion, no-duplicates, byte-exact checks.
- **Verification:** target-only Release and TSan builds with `-j2`; 0/500 direct
  failures; 0/500 with `taskset -c 0`; 0/504 under genuine `ctest -j8` stress
  (eight temporary registrations, each repeated 63 times). TSan: 20/20 clean
  runs, including both producer schedules, with real io_uring. GCC TSan needed
  process-local ASLR disabling (`setarch -R`) to avoid its pre-main unexpected
  memory mapping error. No race suppressions. Reproduction commands are in
  `docs/archive/TESTING_FRAMEWORK.md`.
- **Exact next step:** merge the branch and run the integration CPU suite;
  update the parent-owned STATUS entry. No GPU work or rig job is needed.
