# CPU-Only AVX2 MXFP4 Expert Kernel (`cpumass::one_expert`)

Offline CPU-only implementation and bitwise scalar-oracle verification under `VJ_ALLOW_GPU=0`. No GPU access, no `gpuq`, no network, no subagents, no live edits, and no model/GPU performance claims.

## Deliverables

All created files live under `/srv/dev-bulk/builds/m5n/fast/agents/turbocpu`:

- [`expert.hpp`](/srv/dev-bulk/builds/m5n/fast/agents/turbocpu/expert.hpp) (`sha256: 0b007bb6bbc56652d3379cc3b1fe54f3aefc87cf2cf6313c4ee84bf86bba0486`):
  - C++20 header implementing `void cpumass::one_expert(const uint8_t* w1, const uint8_t* w2, const float* z, int n, float* out)`.
  - Zero OpenMP nesting, zero heap allocations, zero weight copies (reads contiguous GGUF type-39 MXFP4 blocks directly in place).
  - Exact rounding and accumulation matching `P/ops/kernels/m5n` (`quant_store64` with `amax * (1.0f / 127.0f)`, `127.0f / amax`, `rintf`/nearest-even; `crelu2` `16.0f * tanhf(x * 0.0625f)` squared; `expert_scale` UE8M0 decode; 4-accumulator `fmaf` / `_mm256_fmadd_ps` in `k % 4` order with `(v[0] + v[1]) + (v[2] + v[3])` reduction).
  - Published TP=3 hidden split `{1376, 1376, 1344}` (`43, 43, 42` 32-element blocks) producing `out[n][3][768]` before routing weights and fp16 exchange.
  - Specialized AVX2/FMA kernels: 4-row parallel path for `n == 1` and templated `TM in {4, 8}` token-batched path for `n >= 2` (`n = 1..640`).
- [`test_expert.cpp`](/srv/dev-bulk/builds/m5n/fast/agents/turbocpu/test_expert.cpp) (`sha256: 3e729f792e3ab352701d8154cc599733d7dcccf9dc7c2a69139526b97cd1a973`):
  - Independent CPU scalar oracle (`oracle::one_expert_scalar`) matching `P/ops/kernels/m5n`, `B/joint/csafe/probe.cpp`, and `B/agents/latentprobe/probe.cpp` (`split_src`, `ldexpf`, `fmaf`, `rintf`, `tanhf`, TP split).
  - Verifies TP split via `vegajet::m5n::make_plan` on `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`.
  - Runs adversarial checks (`-0.0f`, zero-scale blocks `0` and `1`, `crelu2` saturation, guard bands), real-capture `blk10.bin` activations (`blk.10`), heldout MoE layers (`blk.3`, `blk.20`, `blk.37`, `blk.40`), concurrent caller thread safety, and multi-`n` parity + single-core timing (`n = 1, 2, 3, 4, 5, 7, 8, 12, 16, 32, 64, 128, 640`).
- [`build`](/srv/dev-bulk/builds/m5n/fast/agents/turbocpu/build) (`sha256: 28f792735ccea34429f1df4a5567fa79e590f3ab125a6cfcc7797fde88aaeb35`):
  - Runs compiles through `bash "$B/verified-build"` (`turbocpu-test-off` with `-ffp-contract=off` and `turbocpu-test-fast` with `-ffp-contract=fast`) and verifies active `vfmadd` instructions remain in the `-ffp-contract=off` binary.
- [`test_expert`](/srv/dev-bulk/builds/m5n/fast/agents/turbocpu/test_expert) (`sha256: 234b7ac1ef58979815f121d6bc6a0989be8679ac53cca3b35c474c7fbee59783`)
- [`build.log`](/srv/dev-bulk/builds/m5n/fast/agents/turbocpu/build.log) (`sha256: 1dd224fd0a872c4cb140556f23034f1b56c17241bd3a548418c47f588e6ff39b`)
- [`test.log`](/srv/dev-bulk/builds/m5n/fast/agents/turbocpu/test.log) (`sha256: 9ec880f063f5289af6e0729f74c605e2c9524fd17783c0f9c073761f7033db60`)

## Observed Verification

1. **Build & FMA Verification (`bash build`, `rc=0`)**:
   - `turbocpu-test-off`: `g++ -std=c++20 -O3 -Wall -Wextra -Werror -mavx2 -mfma -mf16c -ffp-contract=off` -> `rc=0`, `1737/1737` `PROTECTED.sha256` intact.
   - `turbocpu-test-fast`: `g++ -std=c++20 -O3 -Wall -Wextra -Werror -mavx2 -mfma -mf16c -ffp-contract=fast` -> `rc=0`, `1737/1737` `PROTECTED.sha256` intact.
   - `objdump -d test_expert | grep -c -E 'vfmadd.*ps|vfmadd.*ss'`: `14` active fused instructions in the `-ffp-contract=off` binary.

2. **CPU Scalar Oracle Bit-Accuracy & Single-Core Timing (`VJ_ALLOW_GPU=0 taskset -c 0 ./test_expert ...`, `rc=0`)**:
   - Model: `/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`
   - Capture: `/srv/dev-bulk/builds/m5n/release/work/ten100.xSt4H2/blk10.bin` (`136` tokens, `102` unique experts)
   - TP split verified: `rank0=1376 rank1=1376 rank2=1344 (sum=4096)`
   - Adversarial (`n=9`), `blk.10` real-capture probes (`n=1, 4, 12, 64`), heldout layer probes (`blk.3 exp=0 n=8`, `blk.20 exp=255 n=8`, `blk.37 exp=511 n=8`, `blk.40 exp=17 n=5`), and concurrent caller threads: `max_abs=0.000e+00`, `max_rel=0.000e+00`, `bit_mismatches=0`.
   - Multi-`n` parity and single-core timing (`test.log`, `-ffp-contract=off` binary):
     - `n=  1`: `0.551 ms`, `11.411 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=  2`: `1.991 ms`, ` 6.321 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=  3`: `2.011 ms`, ` 9.384 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=  4`: `2.019 ms`, `12.465 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=  5`: `3.709 ms`, ` 8.481 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=  7`: `3.707 ms`, `11.881 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=  8`: `3.690 ms`, `13.639 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n= 12`: `5.765 ms`, `13.097 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n= 16`: `7.247 ms`, `13.890 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n= 32`: `14.260 ms`, `14.118 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n= 64`: `29.068 ms`, `13.852 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=128`: `57.074 ms`, `14.110 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
     - `n=640`: `288.590 ms`, `13.952 GMAC/s`, `max_abs=0.000e+00`, `bit_mismatches=0`
   - `-ffp-contract=fast` build (`./tmp/test_expert_fast`): `0` bit mismatches across all probes and `n=1..640` (`10.651` to `14.467 GMAC/s`).
   - `sha256sum --quiet -c /srv/dev-bulk/builds/m5n/fast/PROTECTED.sha256`: PASS (`rc=0`).
