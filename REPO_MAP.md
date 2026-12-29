# VegaJet repository map

For agent rules and workflow, start with [AGENTS.md](AGENTS.md). For current project status, see [docs/plan/STATUS.md](docs/plan/STATUS.md); the [original VJ-101 map](docs/archive/REPO_MAP.md) is historical.

## Key entry points

| Area | First files to open |
| --- | --- |
| Unified 3-layer CLI & engine packs | [vegajet-run](vegajet-run), [engines/engines.json](engines/engines.json), [tools/q4/](tools/q4/), [tools/hy41/](tools/hy41/), [tools/m5n/](tools/m5n/), [engines/deepseek/](engines/deepseek/) |
| Layer 1+2 Shared C++20 Spine | [include/vegajet/spine/](include/vegajet/spine/), [core/spine/](core/spine/), [ops/kernels/spine/](ops/kernels/spine/), [cmake/lanes/spine.cmake](cmake/lanes/spine.cmake), [tests/test_spine.cpp](tests/test_spine.cpp) |
| Build and test registration | [CMakeLists.txt](CMakeLists.txt), [CMakePresets.json](CMakePresets.json), [cmake/lanes/](cmake/lanes/), [tests/](tests/) |
| CLI, universal execution and serving | [cli/main.cpp](cli/main.cpp), [cli/universal_cmd.cpp](cli/universal_cmd.cpp), [core/universal_executor.hpp](core/universal_executor.hpp), [core/server.cpp](core/server.cpp) |
| VM descriptors, dispatch and GPU execution | [core/vm_layer_program.hpp](core/vm_layer_program.hpp), [core/vm_layer_program.cpp](core/vm_layer_program.cpp), [core/vm_engine.cpp](core/vm_engine.cpp), [ops/kernels/vj_universal_vm.hip](ops/kernels/vj_universal_vm.hip) |
| Model discovery, interpreter and quantization | [models/model_blueprints.cpp](models/model_blueprints.cpp), [core/vm_interp.cpp](core/vm_interp.cpp), [core/gguf_reader.cpp](core/gguf_reader.cpp), [core/quant_repacker.cpp](core/quant_repacker.cpp) |
| API and SDK | [OpenAPI](docs/api/openapi.yaml), [router recipes](docs/api/recipes/README.md), [public headers](include/vegajet/) |
| Optimization and verification | [tools/vj_judge.py](tools/vj_judge.py), [tools/vj_loop.py](tools/vj_loop.py), [optimization KB](docs/kb/README.md), [tools/privacy_audit.sh](tools/privacy_audit.sh) |
| Distribution | [Linux bundle guide](release/linux/README.md), [CLI reference](release/docs/CLI_REFERENCE.md), [release gates](docs/release/GATES.md) |

## Tracked tree

Snapshot from `git ls-files` in the Phase 1 cleanup (based on `5953c07`, after the docs migration). Counts include hidden tracked files and exclude ignored files and build output.

| Top-level path | Tracked files | Purpose |
| --- | ---: | --- |
| Root files | 21 | Main build definitions, agent pointers, readme, license and contribution guides |
| [`.github/`](.github/) | 7 | CI workflows and ownership configuration |
| [`.hermes/`](.hermes/) | 5 | Tracked pipeline snapshots and stop hook |
| [`abi/`](abi/) | 3 | KFD ABI export and compatibility baselines |
| [`agent/`](agent/) | 6 | Model-onboarding guide, templates and verification |
| [`backends/`](backends/) | 21 | Vulkan backend and compute shaders |
| [`backlog/`](backlog/) | 3 | Historical sprint issues and checklists |
| [`benchmarks/`](benchmarks/) | 1 | Example benchmark matrix manifest |
| [`catalog/`](catalog/) | 6 | Model/hardware catalog, schema, keys and tooling |
| [`cli/`](cli/) | 24 | Command dispatch, subcommands and UI endpoints |
| [`client/`](client/) | 8 | Native remote client and networking for Windows |
| [`clients/`](clients/) | 3 | Python API client |
| [`cmake/`](cmake/) | 91 | Build modules, lane/target registration and toolchains |
| [`contrib/`](contrib/) | 8 | Optional OS and hardware integration helpers |
| [`core/`](core/) | 356 | Runtime, model I/O, VM, transport, scheduling and serving |
| [`docs/`](docs/) | 125 | Guides, policy, specs, test evidence, KB and archive |
| [`eval/`](eval/) | 7 | Evaluation, logit divergence and scoring |
| [`hardware/`](hardware/) | 3 | Host compatibility and topology checks |
| [`include/`](include/) | 16 | Public C and C++ interfaces |
| [`ir/`](ir/) | 41 | Graph IR, reference execution and GPU lowering/binding |
| [`live/`](live/) | 15 | Bootable Linux appliance configuration and startup scripts |
| [`models/`](models/) | 23 | Model backends, blueprints and runtime adapters |
| [`ops/`](ops/) | 137 | Operation descriptors, HIP kernels, ISA gates and rig jobs |
| [`packaging/`](packaging/) | 5 | Package metadata, service templates and install checks |
| [`planner/`](planner/) | 4 | Placement/capacity planner, catalog and quality data |
| [`release/`](release/) | 11 | Shipped docs, release notes and Linux bundle tooling |
| [`scripts/`](scripts/) | 13 | Profiling, ISA and benchmark utilities |
| [`sdk/`](sdk/) | 1 | SDK usage examples |
| [`tests/`](tests/) | 545 | Unit/integration suites, fixtures and operator benchmarks |
| [`third_party/`](third_party/) | 2 | Vendored HIP header shim |
| [`tools/`](tools/) | 107 | Optimization, verification, release and operator tooling |
| [`ui/`](ui/) | 3 | Embedded web interface assets |
| [`universal_draft/`](universal_draft/) | 25 | Experimental universal IR/VM prototype and tests |
| **Total** | **1646** | |
