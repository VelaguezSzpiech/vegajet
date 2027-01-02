---
name: vegajet-offline-kernel-gating
description: "How to gate-check new gfx906 kernels offline in genesis-exp work packages (local vj_hsaco_gate, readelf path, CPU emu parity)"
metadata:
  node_type: memory
  type: reference
  originSessionId: <uuid>
  modified: 2026-12-14T18:20:52.078Z
---

For offline VegaJet genesis-v2 kernel packages (`.../continuation24/neon/genesis-exp/genesis-v2/<pkg>`):
- `vj_hsaco_gate` has the manifest compiled in → rebuild locally from a package-local `hsaco_gates.txt` (awk → `hsaco_gates.inc`, link `../../src/core/hsaco_gate.cpp` + `../../build/libvegajet_core.a libvj_planner.a -ldl -fopenmp`). Template: `genesis-v2/codex-h-ffn-pre-bf16/gate.sh`, or `opus-ling-kda-and-router-kernels/build.sh`.
- TheRock 7.12 (`/srv/dev/opt/therock-7.12`) has hipcc/objdump/offload-bundler but **no llvm-readelf** → use `/opt/rocm/llvm/bin/llvm-readelf`.
- `vj_isa_scan` is at `genesis-exp/build/vj_isa_scan`.
- Kernarg rule: single by-value struct, size % 8 == 0 → `hidden_block_count_x` at sizeof; kernels that use no hidden args have no hidden block (segment == struct size), which is also accepted.
- `vj_vm_plan_probe` does NOT see the live format decision by default: `vegajet run|serve --universal` exports `VEGAJET_FAST_DOT8=1` (promotes K-quant experts to lossy VJ_Q4_DOT8), and an explicit budget zeroes the KV/scratch reserve. Live-equivalent probe: `VEGAJET_FAST_DOT8=1 vj_vm_plan_probe <gguf> --tp 3 --ctx N --budget-gib 0` (found 2026-12-14, Ling r2 ran lossy live while the probe said IQ_PACKED).
- Live runs load EVERY object in the hsaco dir; `$EXP/hsaco` held orphan objects (e.g. vj_prefill_gemm_q8) that fail the code-object gate → deploy a self-consistent build-tree hsaco dir.
- CPU parity without GPU: `opus-ling-kda-and-router-kernels/vj_cpu_emu.hpp` (ucontext fibers, wave64 lockstep shuffles) compiles the same .hip with g++ -DVJ_CPU_EMU. For a .hip that includes `<hip/hip_runtime.h>` directly, `opus-ling-fuse-kq/parity/emu_include/hip/hip_runtime.h` is a drop-in shim (2-D grid, `__shfl_xor(v,m,width)`, sdot4) — no source edit needed.
- Toolchain trap (found 2026-12-14): work orders often say `/opt/rocm/bin/hipcc ... -mllvm -disable-machine-licm`, but /opt/rocm is ROCm 6.4.1 and the deployed `$EXP/hsaco` objects are built by TheRock 7.12 (`/srv/dev/opt/therock-7.12/bin/hipcc`) with per-object flags from `cmake/hsaco_manifest.cmake` (vj_ling_kq_moe: none). With the brief's command the UNPATCHED vj_ling_kq_moe already spills (gu_1214/1414/0808). Always first rebuild the baseline and `cmp` it against `$EXP/hsaco/<obj>.hsaco` to find the real recipe; check `.comment` via llvm-readelf -p.
- `$EXP/src` gets edited concurrently by other sessions: snapshot-diff before making the patch, rebase onto the current upstream, and do a CLEAN rebuild after swapping trees (`cp -a` keeps old mtimes -> ninja links stale objects -> spurious segfaults).
- Baseline ctest on CPU-only build has 7 pre-existing failures (test_model_blueprints, test_cli_reference, test_interp_dense_qwen3, test_offline_ref_hy4_tp3, test_universal_e2e, test_vm_layer_program, test_hsaco_manifest) as of 2026-12-14.
- `vj_vm_plan_probe` parses `--x value` in fixed pairs: bare flags (`--launches`, `--weights`) must come LAST or the next pair is mis-read (e.g. `--dump-dispatches` silently ignored). Found 2026-12-14.
- `$EXP/src` is edited concurrently by other workers during a package: snapshot the base (or record mtimes) before editing, and regenerate patches with a `patch -p1 --dry-run` self-check at the end.
- `/opt/rocm/bin/hipcc` is ROCm 6.4.1 and rejects even pristine `vj_vm_straight.hip` (`alignas` on `__shared__`); compile with `/srv/dev/opt/therock-7.12/bin/hipcc` (project's VEGAJET_ROCM_PATH) using the same flags (found 2026-12-14).
- Straight-line M=1 rewrite in vm_engine.cpp only runs when `be_->name()=="kfd"` AND inside `if (be_->computes())`; the plain probe (MockBackend) never shows it. The Ling LM-head patch (opus-ling-straight-lmhead) adds `vj_vm_plan_probe --straight` for that.
- `$EXP/src` gets edited by concurrent workers mid-session: snapshot it at start, re-diff at the end, rebase patches; it tracks `core/vm_engine.cpp.orig`, so apply patches with `--no-backup-if-mismatch`.
- Sharing a kernel body between two entry points (found 2026-12-15): moving it into a `__forceinline__` function/template changes LLVM's codegen (kernarg pointer selects); a textual `#include` inside the kernel with hook macros keeps the old object byte-identical.
- The Ling GGUF is mounted again (2026-12-15), so `vj_vm_plan_probe <shard1> ... --straight --launches` binds the real model on MockBackend (~2.5 min per config). Scripts incl. an LD_PRELOAD `/dev/kfd` guard: `/srv/dev-bulk/vj-swarm-v2/opus-w4-fusions/verify/`.
