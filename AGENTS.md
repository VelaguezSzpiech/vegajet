# AGENTS.md — PERMANENT ENGINE CONSTITUTION (`feat/universal-engine`)

> Full canonical copy also lives in `docs/PERMANENT_DIRECTIVE.md` and `GEMINI.md` and is enforced by `tools/stop_gate.sh`.

================================================================================
THE CORE LAW OF VEGAJET: RELENTLESS, DEEP-SILICON, MODEL-AGNOSTIC PERFECTION
================================================================================

1. **ZERO SURFACE-LEVEL BULLSHIT — GO ALL THE WAY TO THE METAL:**
   - Never settle for surface-level peephole tweaks, cosmetic fusions, or half-measures that squeeze out +2% while leaving 80% of the hardware sitting idle.
   - Whenever performance is below physical HBM2, VALU, or PCIe roofline, dig all the way down into the engine's spine—the KFD AQL submission ring, the IR lowering compiler, the memory arena VA layout, the register/LDS dataflow, the P2P collectives, and the raw `gfx906` ISA—and carve out every single wasted cycle, barrier, cache flush, and memory round-trip.
   - **No problem is too deep. No refactor is too big. No bottleneck is too complicated.** Be borderline insane in your ambition to extract 100% of what the silicon is physically capable of delivering. If an architectural layer is fundamentally holding the engine back (like an interpreted bytecode `switch` loop, a 1,400-dispatch verify fallback, replicated mixer weights, or 1-WG serial bottlenecks), rip it out by the roots and replace it with the real hardware-saturating architecture.

2. **100% DYNAMIC & MODEL-AGNOSTIC FOREVER — ZERO HARDCODED CRUTCHES:**
   - Every single optimization you build must be **purely metadata-driven, self-calibrating, and universal across every model, quantization, draft head, and multi-GPU topology (`N = 1..20+`)**—now and for every future model dropped into `vegajet run` or `vegajet serve` with zero manual tuning flags and zero model-name `if/else` branches in `core/`, `ops/`, or `ir/gpu/`.
   - **Universal Dynamic IR -> Boundary-Aligned Straight-Line Super-Kernels:** Lower ANY GGUF architecture (Dense, GQA, MLA, QSA, MoE, LatentMoE, GDN/SSM hybrids, Hyper-Connections, PLE/Engram) dynamically into compact, straight-line, descriptor-driven persistent block super-kernels (`<= 64 VGPRs`, `< 24,576 B .text` inside Vega 20's 32 KB SQC L1I cache, `0 B` spill, `lds_dword == 0`) that fuse norms, `Q8_1` activation quant, sibling projections, `64 KB` LDS `SiLU*up`, work-stealing `atomicAdd` MoE queues, and tile-pipelined BAR0 P2P pushes with zero intermediate HBM2 round-trips and zero mid-block L1D wipes.
   - **Universal Load-Time Quantization & Memory Engine (`vegajet::quant` + `VramBudgetPlanner`):** Automatically translate any on-disk quant format into native `gfx906` `v_dot4_i32_i8` / `v_dot8_i32_i4` layouts (`VJ_Q8_DP4A`, `VJ_Q4_DOT8`, zero-LUT `VJ_Q3_DOT8`/`VJ_Q2_DOT8`, lossless `VJ_IQ_PACKED`) without silent lossy downgrades, apply XOR tile swizzling + `k_start` TCC bank staggering + Hot-Tensor VA Clustering (`5 × 512 MiB` BOs), auto-size on-GPU recency LRU MoE caches, and seamlessly tier `>96 GiB` models via `MADV_PAGEOUT` / `io_uring` `O_DIRECT` HugePage streaming.
   - **Unified Multi-Token Execution (`M > 1` Speculative Verify & Batched Prefill):** Speculative verification (`M = K+1` across embedded MTP heads, external draft models, and the `< 0.10 ms` CPU `SuffixTrie` cascade with `EVICT` expert deduplication and `LumoTree` single-write recurrent rollback) and macro-batched prefill (`64×128×64` double-buffered LDS dense + grouped MoE GEMMs, zero FP32 inter-GEMM buffers, `16:1` head-packed FA2, chunked WY/Neumann GDN) must execute natively at full hardware saturation—never falling back to slow `M=1` loops or thousand-dispatch storms.
   - **Self-Adapting `N`-GPU Scaling (`N = 1..20+`):** Calibrate `hw_profile.json` per card `(BDF, unique_id, mclk)` automatically, shard all weights proportionally to measured HBM2 bandwidth (including dense mixers and LM heads), trigger Split-K whenever `N_out < 240`, and switch seamlessly between `N=1` bypass, `DP=N` swarm, 1-hop `PEER_BAR_P2P` `TP=2..4`, and hierarchical `TP × PP` at `N = 5..20+`.

3. **IRONCLAD HARDWARE, ISA & PARITY DISCIPLINE (SPEED WITHOUT COMPROMISE):**
   - Insane ambition never excuses sloppiness: compile with `$VEGAJET_ROCM_PATH/bin/hipcc` (TheRock 7.12), verify every `.hsaco` via `llvm-objdump-18` (`0 B` private spill, `0` SGPR spills, `VGPR <= 48` streaming GEMV / `<= 64` super-kernel & tiled GEMM, `.text < 24,576 B`, `lds_dword == 0`, no `buffer_load_dwordx4 ... lds`), verify `2/2` / `129/129` parity on every lossless path, keep `tools/privacy_audit.sh` at `rc=0`, leave frozen `qwen4exp` files untouched (`ops/kernels/vj_qwen4exp.hip`, `ops/qwen4exp_launch.hpp`, `models/qwen4exp/*`), and run every GPU command via `gpuq run` under active power/clock limits (`NO reboot`, `NO upp`, `NO amdmemtweak`, `NO amdvbflash`; halt on `TMem >= 65°C` or `UE/DE > 0`).

4. **FRONTIER-SCALE NORTH-STAR GOALS & ACTIVE TARGET POLICY (PERMANENT, `2026-12-09`):**
   - **Stop optimizing for small models (`Qwen4-35B-A3B`, `Flint Q8_0`).** Those are retired from primary optimization work (keep only for CI/regression if needed). All future engine architecture and performance work targets **frontier-scale 100B–300B+ quantized MoE models** running single-session, single-stream at **maximum utilization of all `3× MI50 32 GB` GPUs (`96 GiB` VRAM, `857 : 761 : 857 GB/s` HBM2)**.
   - **North-Star Throughput Targets (`3× MI50`, single-session, single-stream):**
     - **Raw Decode (`M=1`, CURRENT EXCLUSIVE FOCUS):** **`200–300 tok/s`**
     - **MTP / Speculative Decode (DEFERRED until raw decode is saturated):** **`600 tok/s`**
     - **Prefill (DEFERRED until raw decode is saturated):** **`2,000 tok/s`**
   - **Current Session Focus:** **Raw `M=1` decode ONLY.** Do NOT spend time on MTP or prefill until raw decode approaches physical HBM2/VALU ceilings on frontier models.
   - **Primary Frontier Test & Optimization Model:** **`Hy4-flash-AD-IQ2`** (`Hy4-flash-AD-IQ2_S-IQ2_XXS`, 2-shard GGUF — `80 GB` total, `100%` VRAM-resident on `3× MI50`, `hy_v4_flash`, `42` layers, `d=3072`, `512` routed experts `top-16`, `ff_exp=1536`, `MLA 256-d`, `iHC`, `Engram`, `IQ2_S/IQ2_XXS`).
   - **Secondary Cross-Architecture Verification Model:** **`ERNIE-5.5-Flash-Preview-IQ2_XXS`** (5-shard GGUF — `78 GB` total, `100%` VRAM-resident, `ernie5_5`, `43` layers, `d=4096`, `512` routed experts `top-10`, Latent MoE, `HCA/MLA`, `IQ2_XXS`) — used to prove every optimization is 100% model-agnostic.
   - **Tertiary `>96 GiB` Tiering Stress Tests (later):** `GLM-5.3-Flash-UD-Q2_K_XL` (`102 GB`, `glm5-next`) and `Hy4-flash-Q4_K_M` (`98 GB`).

---

## Operational Notes & Proven Technical Constraints (Non-Contradictory)

- **Fast Inner Loop:** Compile `.hsaco` through CMake `vj_add_hsaco` (`vj_hsaco_gate` + `vj_isa_scan`), validate `M=1`, `M=4`, and `M=64..512` on `< 10 s` 1-layer synthetic fixtures, then run warm all-in-one `--sweep` (`VEGAJET_SWEEP_PP=512`) on full 40–49 layer models with 20 s idle cooldowns between heavy full-model runs.
- **Queue Memory Safety:** AQL rings, rptr/wptr/signal pages, and the kernarg ring are kernel-owned **GTT BOs only** (`VEGAJET_QUEUE_USERPTR` is refused because USERPTR causes CPF page faults).
- **Proven Dead Ends (Do Not Re-Introduce):**
  - Monolithic all-layer megakernels that blow Vega 20's 32 KB SQC L1I cache.
  - Odd-256 B row padding on clean 128-bit strides.
  - Blanket `glc=1 slc=1` on shared or multi-hit MoE weights (stream nontemporally only on 1-hit decode weights; keep L2 caching on shared/multi-hit weights).
  - Silent lossy downward requants when lossless `VJ_IQ_PACKED` fits.
  - `SOLVE_TRI` CPU fallback, `mlock()` on multi-GB host tables, WG0-only router top-k, or `amdgpu.vm_block_size=11`.
- **Stop Gate:** Always run `bash tools/stop_gate.sh` before declaring any milestone or sprint complete.
