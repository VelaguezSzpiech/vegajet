# VegaJet universal engine: starting points

Start with `.hermes/pipeline_state.json` for the queue and `AGENTS.md` for ownership, test and GPU rules. Check `git status --short --branch`; preserve another writer's work and use a sidecar when the writer lock is held.

| Work | First files to open |
| --- | --- |
| VM descriptors, dispatch and lowering | `core/vm_layer_program.hpp`, `core/vm_layer_program.cpp`, `core/vm_engine.cpp`, `ops/kernels/vj_universal_vm.hip` |
| Model discovery, interpreter and quantization | `models/model_blueprints.cpp`, `core/vm_interp.cpp`, `core/gguf_reader.cpp`, `core/quant_repacker.cpp` |
| Universal entry points and serving | `cli/universal_cmd.cpp`, `core/universal_executor.hpp`, `core/server.cpp` |
| Test and HSACO target registration | `CMakeLists.txt`, `cmake/lanes/`, matching `tests/test_*.cpp` |
| Milestone verification | `tools/fast_gate.sh`, `tools/privacy_audit.sh`, `.hermes/hooks/stop_gate.sh` |

During edits: build just the affected target and run its test. At milestones, use `tools/fast_gate.sh --target test_hsaco_isa_scan --test test_hsaco_isa_scan` (substitute the affected test). `--gpu-build` and `--hsaco` compile and inspect code objects only; live runs are separate and require the broker. Keep pipeline items pending until their real acceptance checks pass.
