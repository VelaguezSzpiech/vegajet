# VegaJet universal engine: starting points

Start with `.hermes/pipeline_state.json` for the queue and `AGENTS.md` for ownership, test and GPU rules. Check `git status --short --branch`; preserve another writer's work and use a sidecar when the writer lock is held.

| Work | First files to open |
| --- | --- |
| VM descriptors, dispatch and lowering | `core/vm_layer_program.hpp`, `core/vm_layer_program.cpp`, `core/vm_engine.cpp`, `ops/kernels/vj_universal_vm.hip` |
| Model discovery, interpreter and quantization | `models/model_blueprints.cpp`, `core/vm_interp.cpp`, `core/gguf_reader.cpp`, `core/quant_repacker.cpp` |
| Universal entry points and serving | `cli/universal_cmd.cpp`, `core/universal_executor.hpp`, `core/server.cpp` |
| Test and HSACO target registration | `CMakeLists.txt`, `cmake/lanes/`, matching `tests/test_*.cpp` |
| Milestone verification | [`tools/vj_judge.py`](docs/kb/README.md), `tools/privacy_audit.sh` |

During edits, build the affected target and run its test. Grade milestones with the appropriate judge tier. Code-object compilation and ISA inspection are offline; live runs require the GPU broker.
