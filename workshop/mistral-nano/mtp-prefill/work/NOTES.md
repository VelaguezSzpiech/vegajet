# mtp-prefill notes (resume here after reboot)
DONE (all committed on m5n/mtp-prefill; `git log de084e9..HEAD`):
- ceiling (redone for Q8_0+MXFP4 GGUF) + ranking + backend contract + commands in ../INTERFACES.md
- work/math_engine: sealed model+plan nemochonk_nano_tp3 (from safetensors headers; no baseline, nothing measured)
- src/core/m5n_spec.hpp + tests/test_m5n_spec.cpp (PASS incl. ASan/UBSan; CMake registered, not built via CMake)
- src/tools/vj_m5n_bench.py + tools/m5n/ref_ids_llamacpp.py (bench tests PASS; no real engine/server yet)
BLOCKED: MTP draft kernel path and prefill execution need engine Backend + gdp/moe-attn kernels; GPU jobs forbidden.
NEXT: implement Backend::mtp_draft/verify/rollback on engine kernels; re-run ceiling on real GGUF tensor types;
generate ref ids with llama.cpp once GGUF verified; first bench + MRI when GPU is allowed; then NemoChonk baseline for Iron Rule.

## 2026-12-22 00:47 (round 2)
- State: M-row forward, MTP draft (--spec mtp), chunked prefill (--chunk, GEMM >= 12 rows) committed on m5n/mtp-prefill.
- GPU STOPPED: gpuq safety hold since 00:45:36 (RAS UE on <pci-45> during work/t3.sh chunk-64 step). Not cleared.
- Also 00:37:12: chunk-1 512-token prefill run hung, KFD reset the queues on <pci-45> (work/t2.log).
- Next: merge newer m5n/engine (it has uncommitted M=1 step4/hnorm edits), verify chunk 64, prefill on the real GGUF.
