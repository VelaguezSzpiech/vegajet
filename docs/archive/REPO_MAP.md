<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VegaJet repository map (VJ-101)

> Historical snapshot; see the [root repo map](../../REPO_MAP.md) for current information.

Revision mapped: `74d343c` (branch `p/vj101`, integration base `sprint/v0.2-base`).
Scope: a static map of the integration tree, derived from the build files and the
source itself. Every line number and size below was read from that revision; this
document makes no claim about GPU behaviour, parity, throughput or qualification.

How the tree is wired: the top-level `CMakeLists.txt` includes every
`cmake/lanes/*.cmake` through a `file(GLOB ... CONFIGURE_DEPENDS)` at
`CMakeLists.txt:728`, so a lane registers its targets and tests in its own file
without editing the shared target list. `add_test` appears 109 times across the
top-level file and the lanes; 79 of those registrations live in `cmake/lanes/`.

## 1. Top-level directories

| Directory | What it is | Key files | Lane / owner | Entry point |
| --- | --- | --- | --- | --- |
| `abi/` | Frozen C ABI description for `libvegajet-kfd` | `vegajet_kfd.abixml` (193 lines), `.map`, `.symbols` | VJ-403 | `test_kfd_abi_gate`, `vj_kfd_devices` |
| `agent/` | Model-onboarding template and verifier | `ONBOARD_MODEL.md`, `MODEL_TEMPLATE/declarative_model.cpp`, `verify_model.py` | model plugins | `python3 agent/verify_model.py` |
| `backends/` | Alternative compute backends; only Vulkan exists | `vulkan/vk_backend.cpp`, `vk_api.cpp`, `vk_shaders/*.comp` | VJ-213 | `vj_vk`, `test_vk_ops` |
| `backlog/` | Sprint issue lists and checklists (data, not code) | `ISSUES_v3_SPRINT.csv`, `ISSUES.csv`, `WEEK1_CHECKLIST.md` | planning | none |
| `benchmarks/` | Example benchmark-matrix manifest | `v011_matrix_manifest.example.json` | VJ-109 / VJ-105 | `tools/v011_bench_matrix.py` |
| `catalog/` | Signed model-family catalog and schema | `families.json`, `schema.json`, `keys/`, `tools/` | VJ-214 | `test_catalog_sign` |
| `cli/` | Command-line front end and subcommands | `main.cpp`, `serve_cmd.cpp`, `bench.cpp`, `chat_repl.cpp`, `http_mini.cpp` | VJ-106, VJ-215 | `cli/main.cpp:180 run_cli`, `:261 main` |
| `client/` | Native Windows client (WinHTTP/SSE) | `win/client_main.cpp`, `win/http.cpp`, `win/net_win.cpp` | VJ-222 | `client/win/CMakeLists.txt` |
| `clients/` | Language SDK sample | `python/vegajet_client/client.py` | VJ-203 | imported by Python tests |
| `cmake/` | Build glue: lane files, toolchains, UI asset step | `lanes/*.cmake` (43 files), `toolchains/`, `generate_ui_assets.cmake` | build | included by `CMakeLists.txt:728` |
| `contrib/` | Operator hardware/OS helpers, not engine code | `hardware/`, `os/` | owner/operators | shell scripts |
| `core/` | Engine: runtime, server, tokenizer, planner inputs, telemetry | `kfd_runtime.cpp`, `server.cpp`, `engine_factory.cpp`, `chat_template.cpp` | VJ-100/106/107/108 | `Runtime`, `OpenAiServer`, `EngineRegistry` |
| `docs/` | Contracts, plans, briefs, API/spec documents | `CONTRACTS.md`, `plan/TECH_*.md`, `plan/STATUS.md`, `contracts.openapi.json` | owner + lanes | none |
| `eval/` | Evaluation suite, KLD and scoring | `kld.py`, `score.py`, `suite.py`, `tasks.py`, `vj_eval.py` | VJ-202/206 | `python3 -m eval` |
| `hardware/` | Host/rig qualification scripts | `check_gfx906.sh`, `check_p2p_ecc.sh` | VJ-210 / rig | shell scripts |
| `include/` | Frozen public headers | `vegajet/{planner,ir,transport,autocut,autopack,offload,error,c_api,kfd}.h*` | VJ-100 contract | consumed by `vj_contract_headers_test` |
| `ir/` | Universal IR: graph, CPU interpreter, lowering, replay, capture | `graph.cpp`, `cpu.cpp`, `replay.cpp`, `lower/`, `gpu/`, `ornith_capture.cpp` | VJ-204/205 | `vj_ir_run`, `vj_ir_replay` |
| `live/` | Bootable appliance recipe (mkosi) | `mkosi.conf`, `mkosi.conf.d/`, `mkosi.repart/`, `README.md` | VJ-308 | `tools/live_build.sh`, test `live_config` |
| `models/` | Model plugins and the frozen Ornith oracle | `registry.cpp`, `builtin_models.cpp`, `ornith/ornith_gpu.cpp` (9,667 lines), `qwen4exp/` | VJ-110/204 | `ModelRegistry::create_for` |
| `ops/` | Kernel launch descriptors, op graph building, HIP kernels, gate baselines | `layer_plan.cpp`, `kernels/*.hip*` (48 files), `hsaco_upstream_baseline.json` | VJ-107 / kernels | `StepPlan::graph` (`ops/layer_plan.cpp:213`) |
| `packaging/` | Systemd unit, AppImage, OCI notes | `systemd/vegajet.service`, `appimage/build-appimage.sh`, `oci/README.md` | VJ-217 | `cmake/lanes/packaging.cmake` |
| `planner/` | Public planner implementation and catalog | `planner.cpp`, `catalog.cpp`, `autocut.hpp` | VJ-100/200 | `vj_planner`, `planner_test.cpp` |
| `release/` | Release notes and shipped CLI/docs reference | `ALPHA_NOTES.md`, `docs/CLI_REFERENCE.md`, `linux/` | VJ-111 | read by `test_docs_commands` |
| `scripts/` | Older ad-hoc host/bench scripts | `fast_bench.sh`, `full_telemetry.py`, `sysfs_sampler.py`, `isa_audit.py` | pre-lane | shell/python, not built |
| `sdk/` | C SDK example | `examples/kfd_devices.c` | VJ-403 | built by `vj_kfd_devices` |
| `tests/` | C++ and Python tests, fixtures, mock server | 162 `test_*.cpp`, 28 Python tests, `test_common.hpp`, `fixtures/` | all lanes | `ctest`, `python3 -m unittest` |
| `third_party/` | Vendored build-only headers | `hip_shim/include/hip/*.h` | build | include path only |
| `tools/` | Bench/gate/capture/ops tooling | `ci_regression.py`, `golden_capture.py`, `golden_compare.py`, `rig_queue.sh`, `privacy_audit.sh` | VJ-105/109 | scripts and small C++ benches |
| `ui/` | Static web UI (no build step) | `index.html`, `app.js`, `style.css` | VJ-215/216 | served by the binary; `test_ui_static` |
| `universal_draft/` | Draft universal-IR schema, bytecode emitter and tiny VM | `core/universal_ir.hpp`, `core/emit_bytecode.cpp`, `ops/vj_universal_vm.hip` | VJ-204 | included by `ir/graph.hpp:3` |

Top-level files: `CMakeLists.txt` (target list), `CMakePresets.json` (cpu-release,
unit-cpu, plus the gfx906/gfx908 compile presets added by VJ-109), `Dockerfile`,
`LICENSE` (AGPL-3.0), `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`,
`THIRD_PARTY_NOTICES.md`, `AGENTS.md` plus the `CLAUDE.md` / `GEMINI.md` one-line
pointers, and `test_eval_api.py`.

## 2. Major subsystems

### 2.1 `core/` — engine and serving (57,147 lines of C++)

| Area | Files | Notes |
| --- | --- | --- |
| KFD runtime | `kfd_runtime.cpp` (1,608), `kfd_execute.cpp`, `kfd_capi.cpp`, `kfd_device.hpp` | Raw AQL queues, allocation, ELF load; `Runtime` lives here |
| HTTP/OpenAI server | `server.cpp` (1,180), `api_auth.hpp`, `anthropic_shim.cpp`, `swarm_router.cpp` | `parse_http` at `server.cpp:149`, `OpenAiServer::Impl` at `:386`, `start` at `:1070` |
| Serving scheduler | `request_scheduler.cpp`, `cont_batch.cpp`, `prefill_planner.cpp`, `prefill_sched.cpp` | Admission, batching, prefill chunking |
| Model plumbing | `engine_factory.cpp` (97), `weight_loader.cpp`, `gguf_reader.cpp`, `gguf_arch_detect.cpp` | `EngineRegistry` at `engine_factory.cpp:8`; `GgufFile` at `gguf_reader.hpp:54` |
| Tokenization/templates | `tokenizer.cpp`, `bpe_tokenizer.cpp`, `pretok_families.cpp`, `chat_template.cpp` (1,708) | |
| Quantization | `quant_repacker.cpp` (1,400), `quant_unpackers.cpp`, `q4_dot8_repack.cpp`, `quant_registry.cpp` | |
| KV / MoE / speculative | `kv_cache.cpp`, `paged_kv.cpp`, `moe_*.cpp` (7 files), `spec_*.cpp`, `suffix_*.cpp` | |
| Observability | `metrics.cpp` (Prometheus + JSONL), `bench_json.cpp` (816), `warm_bench.cpp`, `doctor*.cpp` | |
| Transport | `transport/tcp_transport.cpp` (1,095), `roce_transport.cpp` (1,093), `verbs.cpp` (868), `userptr_staging.cpp`, `xgmi_*.cpp` | VJ-401/402 |

### 2.2 `ir/` — universal intermediate representation (4,335 lines)

Entry points: `vj_ir_run` (`tools/vj_ir_run.cpp`), `vj_ir_replay` (`ir/replay_main.cpp`).
Key files: `graph.cpp`, `cpu.cpp` (reference interpreter), `lower/gguf_adapter.cpp`
(`load_gguf`), `lower/model.cpp`, `lower/quant.cpp`, `gpu/` bindings,
`ornith_capture.cpp`, `promoter.cpp`, `autocut.cpp`. Tests: `vj_ir_graph`, `vj_ir_cpu`,
`vj_ir_replay_io`, `vj_ir_replay_cli`, `vj_ir_gguf_cli`, `vj_ir_lower_*`,
`vj_ir_ornith_*`, `vj_ir_reference_*`.

### 2.3 `ops/` — kernels and launch plans (2,387 lines of headers/sources, 1.5 MB kernels)

`layer_plan.cpp` builds `StepPlan`/`OpGraph` (`StepPlan::graph` at `:213`);
`op_desc.cpp` describes ops; `kernels/` holds 48 `.hip`/`.hiph` kernels and
`hsaco_gates.txt`; launch headers (`*_launch.hpp`) encode grid/lds choices.
Build targets: `vj_hsaco_gate`, `vj_isa_scan`; tests `test_wire_normal`,
`test_offload_*`, `test_sub4_isa`.

### 2.4 `models/` — model plugins (12,326 lines)

`registry.cpp:22 ModelRegistry::create_for` selects an architecture;
`builtin_models.cpp` registers Ornith and Qwen4Exp; `ornith/` contains the
loader, runner, tree verifier and `ornith_gpu.cpp` (9,667 lines, frozen parity
oracle — never hand-split, VJ-204 replaces it). Tests: `test_vegajet_models`,
`test_ornith_*`, `vj_ir_ornith_*`.

### 2.5 `planner/` — placement/capacity planning (285 lines)

`planner.cpp`, `catalog.cpp`, `autocut.hpp`. Shared headers are frozen in
`include/vegajet/planner.hpp`. Tests: `planner_unit`, `planner_python_parity`,
`test_vegajet_fit`.

### 2.6 `cli/` — command surface (3,215 lines)

`main.cpp:180 run_cli` dispatches; `serve_cmd.cpp` wires the server;
`bench.cpp` produces the scorecard (`--json-out`, `--report`, `--compare`);
`chat_repl.cpp` + `http_mini.cpp` (200 lines) are the interactive client;
`inspect.cpp`, `plan_rig.cpp`, `reference_plan.cpp`, `soak.cpp`, `ui_api.cpp`,
`hardware_report.cpp` are the remaining subcommand modules. Build target `vegajet`
(`CMakeLists.txt:299`); tests `vegajet_cli_help`, `vegajet_doctor_dry_run`,
`test_cli_e2e`, `test_cli_reference`.

### 2.7 `ui/`, `client/`, `clients/`

`ui/` is plain HTML/CSS/JS, embedded/served with no asset build; `test_ui_static`
checks it, `test_server_ui` exercises delivery. `client/win/` is a separate
CMake project for the Windows client. `clients/python/` is a small SDK sample.

### 2.8 `tools/` — tooling (11,933 lines)

Grouped by job: CI/gates (`ci_regression.py` 407, `privacy_audit.sh`,
`vj_commit_gate.sh`), golden capture/compare (`golden_capture.py`,
`golden_compare.py`), scorecards (`scorecard.py` 417, `regression_gate.py` 314,
`bench_compare.py` 284, `bench_diff.py` 110), rig queue (`rig_queue.sh`),
packaging/live (`live_build.sh`, `docs_distro_test.sh`), and C++ bench mains
(`vj_sub4_bench.cpp` 79, `vj_kvq_bench.cpp` 90, `vj_offload_bench.cpp` 53,
`vj_cold_bench.cpp`, `vj_loader_bench.cpp`, `vj_roce_ar_bench.cpp`,
`suffix_decoding_bench.cpp` 86).

### 2.9 `tests/` — 162 C++ tests and 11 Python test modules

C++ tests are registered as one executable per file (`CMakeLists.txt:315` adds
`add_executable(${name} tests/${name}.cpp)` in the loop over `VJ_*_TESTS`), or
explicitly in a lane. Python test modules live under `tests/python/` (11
`test_*.py`) and are run by `add_test(NAME test_docs_commands ...)`,
`test_ui_static`, `test_cli_reference`, and the eval/planner parity tests; the
top-level `tests/*.py` files are shared helpers and fixtures. Shared C++ fixtures:
`tests/test_common.hpp`, `tests/fake_verbs.hpp`, `tests/ir_gpu_fixture.hpp`,
`tests/fixtures/`.

### 2.10 `cmake/lanes/` — build ownership

45 lane files register all lane targets and 79 ctest entries. Mapping (lane file
→ ctest names) is in §3.2. No `add_subdirectory` is used; everything is included
from the top-level file, so a lane cannot hide a target from the global target list.

### 2.11 `packaging/` and `live/`

`packaging/` holds the systemd unit, AppImage recipe and OCI notes;
`cmake/lanes/packaging.cmake` installs the binary, service and `.hsaco` payload
and registers `test_packaging_hsaco_manifest`, `test_packaging_setup_wizard`,
`test_packaging_cpack_config`. `live/` is the mkosi recipe for the bootable
appliance (VJ-308); `live_config` validates the recipe, `tools/live_build.sh`
builds it. Both are CPU-checkable recipes; the images themselves need a build host.

## 3. Build and test targets

### 3.1 Principal build targets

| Target | Type | Defined at | Sources / purpose |
| --- | --- | --- | --- |
| `vegajet_core` | static library | `CMakeLists.txt:59` | Engine, server, tokenizer, planner glue; extended by lanes |
| `vegajet_models` | static library | `CMakeLists.txt:288` | `models/` plugins |
| `vegajet_cli` | static library | `CMakeLists.txt:295` | `cli/serve_cmd.cpp`, `http_mini.cpp`, `chat_repl.cpp`, `tui_top.cpp` |
| `vegajet` | executable | `CMakeLists.txt:299` | The product binary |
| `vj_hsaco_gate` | executable | `CMakeLists.txt:119` | Code-object gate |
| `vj_isa_scan` | executable | `CMakeLists.txt:123` | ISA scanner |
| `vj_mock_serve` | executable | `CMakeLists.txt:127` | Mock OpenAI server for tests |
| `vj_mini_gguf` | executable | `CMakeLists.txt:466` | Synthetic GGUF fixture writer |
| `vegajet_layer_test` | executable | `CMakeLists.txt:471` | Layer-level CPU test |
| `vj_sub4_bench`, `vj_kvq_bench`, `vj_offload_bench`, `vj_sub4_quality` | executables | `CMakeLists.txt:650,660,694,707` | Format/offload benches |
| `vj_planner` | static library | `cmake/lanes/planner.cmake:3` | `planner/` |
| `vj_ir` | static library | `cmake/lanes/ir.cmake:3` | `ir/graph.cpp`, `ir/cpu.cpp`, `ir/replay.cpp` |
| `vj_ir_gguf`, `vj_ir_lower`, `vj_ir_ornith`, `vj_ir_gpu_bind` | static libraries | `ir_gguf.cmake:9`, `ir_lower.cmake:3`, `ir_ornith.cmake:3`, `ir_gpu_bind.cmake:3` | IR loading/lowering/capture/bindings |
| `vj_suffix`, `vj_placement`, `vj_pack_materialize`, `vj_userptr_staging` | static libraries | `suffix.cmake:4`, `vj201.cmake:2`, `vj201_materialize.cmake:3`, `vj211.cmake:2` | Speculative/placement/pack/USERPTR |
| `vj_xgmi`, `vj_pp`, `vj401_roce`, `vj_kvship` | static libraries | `vj300.cmake:2`, `vj311.cmake:4`, `vj401.cmake:5`, `vj402.cmake:4` | Multi-GPU/transport/KV ship |
| `vj400_cpu`, `vj305_moe_persistent`, `vj306_cpu`, `vj_gpu_family`, `vjpack`, `vj_vk`, `vj_userptr_staging` | static libraries | lane files | Phase C/D CPU-side units and the Vulkan backend |
| `libvegajet-kfd` variants | shared libraries | `cmake/lanes/vj403.cmake:7` | C ABI library per configuration |

### 3.2 ctest inventory by lane

| Lane file | ctest names |
| --- | --- |
| `ci_green` | `vj_ir_reference_comparison_contract` |
| `cold_unpack` | `test_<t>` (one per unpack case) |
| `contract` | `vj_contract_headers_test` |
| `eval_api` | `vj_eval_cpu`, `vj_eval_client_cpu` |
| `fit` | `test_vegajet_fit` |
| `golden` | `test_sampler_logits_dump`, `golden_tools_cpu` |
| `hwprof` | `test_gpu_family`, `test_qualify`, `test_hardware_report`, `test_qualify_report` |
| `infra` | `infra_config`, `infra_http_auth` |
| `ir` | `vj_ir_graph`, `vj_ir_cpu`, `vj_ir_replay_io`, `vj_ir_replay_cli` |
| `ir_gguf` | `vj_ir_rope_scaling`, `vj_ir_gguf_cli` |
| `ir_gpu_bind` | `ir_gpu_bind_cpu`, `ir_gpu_bind_host_syntax`, `ir_gpu_bind` |
| `ir_lower` | `vj_ir_lower_<family>`, `vj_ir_lower_quant` |
| `ir_ornith` | `vj_ir_ornith_planes`, `vj_ir_ornith_capture` |
| `packaging` | `test_packaging_hsaco_manifest`, `test_packaging_setup_wizard`, `test_packaging_cpack_config` |
| `planner` | `planner_unit`, `planner_python_parity` |
| `quarantine` | `privacy_audit_selftest` |
| `suffix` | `test_suffix_pool`, `test_suffix_governor`, `test_spec_suffix_wire` |
| `ui` / `ui_embed` | `test_ui_static` / `test_server_ui`, `test_server_vj_api` |
| `vj201` / `vj201_materialize` | `test_autopack_placement` / `test_pack_materialize` |
| `vj206` | `vj_score_cpu` |
| `vj209` | `vj_ir_autocut_<family>`, `vj_ir_reference_reproducibility` |
| `vj211` | `test_userptr_staging`, `test_userptr_staging_real_adapter` |
| `vj212` | `test_hsaco_upstream` |
| `vj214` | `test_catalog_sign` |
| `vj218` | `test_doctor_fix`, `test_vegajet_models` |
| `vj219` | `test_error_catalog` |
| `vj220` | `test_docs_commands` (discover `tests/python/test_docs_commands*.py`) |
| `vj221` | `router_recipes_cpu` |
| `vj300` | `vj300_xgmi`, `vj300_links`, `vj300_links_pcie`, `vj300_links_mask` |
| `vj304` | `vj_test_sub4_quality_cpu`, `vj_test_sub4_autopack_cpu` |
| `vj305` | `test_moe_persistent_plan` |
| `vj306` | `test_autocut_promoter`, `test_promoter_cli` |
| `vj308` | `live_config` |
| `vj311` | `test_pp_transport`, `test_pp_pipeline` |
| `vj400` | `test_vj400_loader`, `test_vj400_uring`, `test_vj400_capacity` |
| `vj401` | `test_transport_roce` |
| `vj403` | `test_kfd_cabi`, `test_kfd_capi_mock`, `test_kfd_abi_gate`, `test_kfd_abi_symbols`, `test_kfd_device_header`, `test_kfd_devices_stub` |
| `vjpack` | `test_vjpack`, `test_vjpack_cli` |
| `vulkan` | `test_vk_ops`, `test_vk_spirv_val_<shader>` |
| top-level | `test_tools`, `test_swarm_router`, `test_regression_gate`, `test_cli_e2e`, `test_cli_reference`, `api_stress_test`, `test_v011_bench_matrix_selftest`, `test_bench_compare_selftest`, `test_guard_latch`, `test_contrib_hardware`, `test_tp3_preflight`, `test_vj_dev_selftest`, `test_vj_bench_warm_selftest`, `test_vj_commit_gate_selftest`, `test_apply_handoff_selftest`, `vegajet_cli_help`, `vegajet_doctor_dry_run`, `test_token_compare`, `test_bench_json_roundtrip`, `test_wire_normal`, `test_sub4_isa`, `test_offload_<t>`, `test_sub4_quality`, `test_ar_fused`, `test_vj_onboard_audit` |

## 4. Ranked refactor list (maximum 25 items)

Ranking is by (a) risk of divergence or inconsistency, (b) review cost per
change, (c) extraction cost. Every item is PR-sized and has file:line or measured
size evidence. `frozen` means do not touch without the owner and VJ-204; `rig`
means the change needs a GPU run to certify behaviour.

| # | Item | Evidence | Kind | Owner / lane | CPU or rig |
| --- | --- | --- | --- | --- | --- |
| 1 | Keep the Ornith oracle whole; replace, never split | `models/ornith/ornith_gpu.cpp` — 9,667 lines (`wc -l`) | frozen | VJ-110/204 | rig |
| 2 | Split `chat_template.cpp` into template parser and renderer | `core/chat_template.cpp` — 1,708 lines | extraction | VJ-215 | CPU |
| 3 | Split `kfd_runtime.cpp` into queue, memory and ELF-load units | `core/kfd_runtime.cpp` — 1,608 lines; ELF load at `:1117` | extraction | VJ-107 | rig |
| 4 | Split `quant_repacker.cpp` by native format | `core/quant_repacker.cpp` — 1,400 lines | extraction | kernels | CPU |
| 5 | Split `grammar.cpp` into parser and matcher | `core/grammar.cpp` — 1,231 lines | extraction | VJ-106 | CPU |
| 6 | Split `moe_offload.cpp` into slot planning and transfer | `core/moe_offload.cpp` — 1,225 lines | extraction | VJ-305 | rig |
| 7 | Split `server.cpp`: HTTP framing (`:149`), routes/`Impl` (`:386`), SSE | `core/server.cpp` — 1,180 lines | extraction | VJ-108 | CPU |
| 8 | Remove the second GGUF reader embedded in the tokenizer | `core/tokenizer.cpp:71` `struct GgufReader` duplicates `core/gguf_reader.hpp:54` `class GgufFile` (354 lines) | dead/duplicate | VJ-110 | CPU |
| 9 | Centralize `trim` (9 definitions) | `core/config.cpp:12`, `core/server.cpp:126`, `core/doctor.cpp:31`, `core/doctor_rules.cpp:43`, `core/gpu_select.cpp:14`, `core/metrics.cpp:92`, `core/warm_bench.cpp:24`, `core/tool_parser.cpp:34`, `core/tool_call_parser.cpp:22` | duplicate | core | CPU |
| 10 | Centralize JSON string escaping (5 definitions) | `core/doctor.cpp:152`, `core/doctor_rules.cpp:136`, `core/doctor_fix.cpp:148`, `core/warm_bench.cpp:237`, declaration `core/warm_bench.hpp:110` | duplicate | core | CPU |
| 11 | Centralize `align_up` (6 definitions) | `core/kfd_runtime.cpp:42`, `core/launch_planner.cpp:12`, `core/moe_slot_budget.cpp:17`, `core/gdn_treewy_launch.hpp:79`, `core/grid_planner.cpp:231`, `ops/flash_decode_splitkv_launch.hpp:189` | duplicate | core/ops | CPU |
| 12 | Centralize file slurp helper (4 definitions) | `core/hw_preflight.cpp:21`, `core/doctor_rules.cpp:50`, `core/doctor_fix.cpp:61`, `core/metrics.cpp:75` | duplicate | core | CPU |
| 13 | Share one UTF-8 chunker | `core/server.cpp:365` and `core/anthropic_shim.cpp:70` both define `utf8_pieces` | duplicate | VJ-108 | CPU |
| 14 | Split `bench_json.cpp` into parse / serialize / merge / compare | `core/bench_json.cpp` — 816 lines; `parse_line:143`, `to_json:270`, `from_json:361`, `merge:496`, `Comparison::to_json:798` | extraction | VJ-105 | CPU |
| 15 | Give the seven bench binaries one argument/JSON harness | `tools/vj_sub4_bench.cpp` 79, `vj_kvq_bench.cpp` 90, `vj_offload_bench.cpp` 53, `suffix_decoding_bench.cpp` 86, plus cold/loader/roce benches; 14 `tools/*.cpp` each define `main` | duplicate | VJ-105 | mixed |
| 16 | Unify the four `[BENCH ...]` line parsers | `tools/regression_gate.py` 314, `tools/scorecard.py` 417, `tools/bench_compare.py` 284, `tools/bench_diff.py` 110 all re-parse the same log grammar | duplicate | VJ-105/109 | CPU |
| 17 | Move or delete unreferenced `scripts/` helpers | `scripts/full_telemetry.py` 557, `audit_mega_isa.py` 192, `raw_diag_table.py` 162, `verify_roofline.py` 82, `gdn_vshard_cost.py` 51, `x399_decode_audit.sh` 41, `fast_check.sh` 15 — no reference by name outside themselves | dead code | owner | CPU |
| 18 | Split the three oversized test files by case | `tests/test_gdn_treewy_engine.cpp` 1,415; `test_prefill_moe_iq_lds.cpp` 1,165; `test_grammar_api_swarm.cpp` 1,119 | extraction | lanes | CPU |
| 19 | Move the remaining tests onto the shared harness | 167 test files define `main`; 126 include `tests/test_common.hpp`, 41 do not, and 6 define a local `CHECK` macro instead of `VJ_CHECK` | inconsistency | all | CPU |
| 20 | Extract shared transport lifecycle/frame plumbing | `core/transport/tcp_transport.cpp` 1,095 and `roce_transport.cpp` 1,093 have the same `start`/`stop`/`register_buffer`/`capabilities`/`connected` surface (`tcp:594-677`, `roce:963-993`); `verbs.cpp` 868; one conformance test covers both | duplicate | VJ-401 | rig |
| 21 | Collapse the three ELF64 views into one helper | `core/hsaco_gate.cpp:16` defines local ELF64 layouts, `core/kfd_runtime.cpp:19` uses `<elf.h>`, `core/hsaco_bundle.cpp:599` walks note sections by hand | duplicate | VJ-107 | CPU |
| 22 | Split `eval/score.py` into metrics, scoring and CLI | `eval/score.py` — 939 lines | extraction | VJ-206 | CPU |
| 23 | Fold the draft IR schema into `ir/` | `ir/graph.hpp:3` includes `universal_draft/core/universal_ir.hpp`; two trees, one schema (`docs/CONTRACTS.md:143` calls the draft tree canonical) | coupling | VJ-204 | CPU |
| 24 | Unify the three-file doctor implementation | `core/doctor.cpp` 873, `core/doctor_rules.cpp` 527, `core/doctor_fix.cpp` 404; each has its own `to_json` (`doctor_rules.cpp:516`, `doctor_fix.cpp:379`) and escape helper | extraction | VJ-218 | CPU |
| 25 | Consolidate the two VJ-102 state descriptions | `docs/archive/plan/TECH_PHASE_A_INFRA.md:91` and `docs/archive/plan/TECH_PHASE_D.md:1190` both describe the same hygiene item with different remaining actions | docs drift | owner | CPU |

Not on this list: `models/ornith/ornith_gpu.cpp` is deliberately frozen (item 1
only says do not split it); `include/vegajet/*` is a frozen contract and is not a
refactor target; anything that would change numeric behaviour, kernel launch
parameters or on-disk formats is out of scope for a docs-only lane and needs its
own parity run.

## 5. What this map is not

- It is not a qualification record: no statement here certifies GPU execution,
  parity, throughput, ECC or the CI matrix.
- It is not an ownership transfer: `CODEOWNERS` keeps human approval on contracts.
- It is not a build inventory of conditional targets. GPU-only targets appear in
  CMake branches that a CPU-only configure does not evaluate; the lane file is the
  authoritative place to read them.
