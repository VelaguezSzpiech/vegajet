# Combine → attention HC pre/RMS/Q8 (offline prototype)

**Partial target.** The opt-in patch fuses the actual consecutive pair in one launch. It removes one packet per eligible boundary (at most 39 ordinary next-layer transitions in a 40-layer trunk), not 80+. No GPU run, token parity, observed match count or timing claim. This is not a demonstrated 1.2–1.5 ms win.

## Why the profile totals cannot be added

- `ops/kernels/vj_ds41_verify_ar_post_v5.hip` and `.hpp`: seven MoE planes are combined in order, rounded once to FP16 on the three-rank wire, reduced to FP32 and applied to **four** FP32 HC streams in place. `ar.out` alone is not the next layer's norm input.
- `core/vm_lower_ds41.cpp` (`emit_hc_pre_fused`, QKV and WO lowering), `core/vm_engine.cpp` (HC binding), `core/ds41_dispatch_hot.cpp` (batched packet expansion): next attention HC pre already includes `$fpre` collapse, RMS, optional gamma and Q8+scales, alongside the 24 mix dots and Sinkhorn. Q/KV projections consume that Q8 pair. `vj_ds41_micro_rms` in `vj_ds41_verify_micro_batch.hip` operates on separate rows such as the **projection outputs**; `vj_verify_dense_v5_quant` in `vj_ds41_verify_dense_v5.hip` handles raw dense inputs such as WO-A output, potentially W4A4 rather than Q8. Neither packet is safe to delete here.

## Patch

Apply `lane.patch` and set `VJ_DS41_VERIFY_COMBINE_RQ_FUSE=1` on a TP3 verify configuration already emitting V5 AR_OPT combine and SOL/PMC attention pre, M=2..6. Default off. After per-layer expansion and before full-template capture, the pass requires matching adjacent packets on all ranks, same HC VA, Q8-only pre, supported shapes and no intervening cut/patch. Keeps the AR prefix, epoch, tile count, SYSTEM scope, and remaps subsequent patches and Engram cuts. Missing symbols or unsupported packet shapes leave the pair alone. The terminal head is not attention pre.

`vj_ds41_verify_combine_rq` reuses V5's 40×256 BAR0 protocol. Five tiles with identical tile index modulo eight supply exactly one half-wave's columns of each original 256-lane dot. Last-arrival elections (no new spin loop) select eight stripe workers, then one finisher per token. The original ordered-eight reduction, Sinkhorn, collapse, RMS and Q8 emitter are retained. The final cache line of the 256-byte arrivals allocation is zeroed for private self-resetting counters. The kernel writes the FP32 residual and Q8 image together, **not** a new BF16 residual format. It still rereads HC and uses global collapse scratch. Reduced tail parallelism, atomic fences and scratch traffic may outweigh the launch saving. See `DIAGNOSIS.md`.

## Checks

- `git apply --check` passed against a clean clone of `5ab7ef2c80967c752005e499c8020fc588815d0d` and the shared checkout. Applied and tested only in the isolated clone. `clang++ -std=c++17 -I. -Iinclude -Iops/kernels -fsyntax-only core/vm_engine.cpp core/ds41_dispatch_hot.cpp` and `bash tools/privacy_audit.sh` passed there.
- From the patched clone: `clang++ -std=c++17 -O2 -ffp-contract=off -I. -Iinclude tests/test_ds41_verify_combine_rq_cpu.cpp -o ../oracle && ../oracle`. PASS: 80 rows, M=2..6, shuffled tile order, gamma present/absorbed, random and zero collapse. Byte-equal FP32 AR output and four-stream residuals, all 25 inputs to unchanged Sinkhorn, collapsed values, inverse RMS, Q8 bytes and scales; deliberate bit flip rejected. Synthetic TP3 rewrite, fallback and remap checks passed. This is CPU algorithm parity, not a test of GPU synchronization or device arithmetic.
- `../fast_lab/compile_hsaco.sh src/ops/kernels/vj_ds41_verify_combine_rq.hip hsaco/vj_ds41_verify_combine_rq.hsaco --max-vgpr 40 --kernarg-map src/ops/kernels/vj_ds41_verify_combine_rq.kernargs -- -mllvm -disable-machine-licm` (TheRock gfx906). `python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/vj_ds41_verify_combine_rq.hsaco`: PASS. 37 VGPR, 63 SGPR, 1008 B LDS, 7104 B text, 0 scratch/spills/FLAT/BFE64. ELF hidden_block_count_x offset 280 matches explicit ABI. Diagnostic audit flags low x4/wait (0.76); drain OK, 0 hazards. `hsaco/SHA256SUMS` verified. No CMake build or GPU access.

Artifacts: `lane.patch`, `hsaco/vj_ds41_verify_combine_rq.hsaco`, `hsaco/SHA256SUMS`, `build.log`. Before enabling beyond experiments, measure actual folded counts and compare per-layer outputs, tokens and step times on the coordinator's rig.
