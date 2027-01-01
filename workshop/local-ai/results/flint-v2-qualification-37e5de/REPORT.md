# Flint v2 optimized-engine qualification — FINAL REPORT (session 37e5de, 2026-11-15)

## Measured comparison (identical GGUF flint-UD-Q4_K_XL sha 63c2ecc4, c=32768, f16 KV,
## temp 0, 500-token decode, 150 W cap, 170 s runs, guards active, parity exact everywhere)

| Configuration | Decode t/s | Prefill t/s | Verdict |
|---|---|---|---|
| v1 baseline (20261115T095627Z-tp-633272) | 57.45–58.26 | 38.8 (12 tok) | prior best |
| v2 REPACK=1 (20261115T111658Z-gfx906-optimized) | 57.46–57.51 | 0.48 first-prompt (25 s repack scratch spike), then normal | correct but slower |
| **v2 REPACK=0** | **59.04–59.21** | 38.76 | **BEST — recommended** |
| v2 dual-tp + peer flags (fallback) | 44.20 | — | parity exact; host staging retained (P2P blocked) |

## GPU validation (host tests alone were NOT sufficient — all below ran on the MI50s)
- test-backend-ops (GPU): 4,790 ops OK. Single crash: CONV_1D GEMM → rocBLAS
  hipErrorInvalidKernelFile — IDENTICAL in the v1 baseline (pre-existing rocBLAS/gfx906
  gap; op unused by Flint). Not a v2 regression.
- FA selected-KV-row gather: 46/46 in-envelope cases OK, 0 FAIL (20 outside-envelope
  cases — hs=512 / q8_0 KV — take the documented graceful fallback).
- Repack host tests: PASS (err 4.3e-8) + real-weight REPACK=1 parity exact (the GPU
  execution of the repack kernels is proven by the exact-output arm).
- Full-Flint output parity: EXACT string on every arm ('MI50 dual-layer integration check').
- Repacked-prefill scratch regression: CONFIRMED — 25 s first-prompt spike (REPACK=1);
  REPACK=0 avoids it entirely.

## Additional options
- P2P: hipDeviceCanAccessPeer = 0 BOTH directions on this X399 (kit peer_probe).
  Driver does not allow the peer path → firmware/kernel gate. BRANCH STOPPED per user
  instruction; no BIOS/firmware/kernel changes made. Engine's graceful fallback
  verified from logs: "peer capability=0; retaining host staging", parity exact,
  44.20 t/s (matches the host-staged 43.96 baseline).
- Tuned Tensile (~/gfx906-tensile-63): REJECTED — first prompt parity exact (58.92 t/s)
  but SIGSEGV on the second prompt's prefill. The tuned lib (xnack, ROCm 6.3-era) is
  incompatible with the v2 runtime's rocBLAS generation. Working configuration retained.

## Source fixes made
NONE required — the v2 package built clean (exit 0) and all changes validated as shipped.
Integration-level notes: none. (Session's earlier port work and its fixes are in the
prior v1 package lineage.)

## Best verified configuration + exact launch command

Release: $HOME/local-ai/mi50-native-engine/releases/20261115T111658Z-gfx906-optimized-706619

    MI50_CONFIG=~/local-ai/mi50-native-engine/releases/20261115T111658Z-gfx906-optimized-706619/native.env \
    GGML_CUDA_AR_BF16_THRESHOLD=0 GGML_CUDA_REPACK=0 \
    bash /tmp/flint-mi50-engine-v2-37e5de/flint-mi50-engine/kit/flint.sh single

(59.04–59.21 t/s decode, parity exact, single card. The launcher enforces guard/lock/
heartbeat/150 W/170 s itself.)

## Still untested (separated from measured)
- Q5_K/Q6_K Flint GGUFs on the v2 (no such GGUF was validated this session; Q5 staged
  at 8K cap earlier — unmeasured on v2).
- RCCL build variant (RCCL=OFF per instructions; RCCL link/runtime untested in the
  pinned builder — matches the package's own validation.json).
- Sustained >170 s runs (policy-gated), multi-slot concurrency, and long-context depth
  curves on the v2.
- Real OMP coding acceptance on the v2 (only exact-response parity measured).
