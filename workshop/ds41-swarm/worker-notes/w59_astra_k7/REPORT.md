# Raw K7 — offline gfx906 candidates

Try **`lean.hsaco` first** as `vj_ds41_raw_k7.hsaco`: it shares both Q8 halves across two rows and starts arithmetic before the second stripe fully retires. `combined.hsaco` trades that reuse for three-deep per-row loads. `down.hsaco` uses the same down path as combined with only address arithmetic changed in GU, for a GU A/B. No GPU measurements or end-to-end token parity; ranking is a hypothesis.

| Object | raw_down X4 / vmcnt(0) | down VGPR | raw_gu X4 / vmcnt(0) | ELF .text B |
|---|---:|---:|---:|---:|
| Reference | 7/24 = 0.29 | 40 | 13/7 = 1.86 | — |
| lean | 50/30 = 1.67 | 36 | 15/7 = 2.14 | 19,868 |
| combined | 46/30 = 1.53 | 37 | 15/7 = 2.14 | 18,968 |
| down | 46/30 = 1.53 | 37 | 13/7 = 1.86 | 18,968 |

**Interpretation:** static whole-function ratios, not fewer waits. 28 X4 sites come from four disjoint activation staging waves issuing seven slot reads each, not extra weight traffic. The audit still flags ratios below 2.5. For inter=768, lean issues four weight X4s then two per row pair (partial waits Q3 `vmcnt(1)`, W4 `vmcnt(4)` before full wait); combined/down issue three per row. One wave owns each slot across both stripes, wave 7 joins barriers. The pairing, publication, last-arrival atomics and six down barriers are retained. Lean's compute-only entry uses generic staging to fit .text; benchmark the actual raw_down entry.

GU retains shared-first interleaving (168 WGs at 768, 512 threads), preloads 2–3 cacheable X vectors/thread in lean/combined and splits weight dependencies. No SLC on Q8/X; mutable HC and BAR0 bypasses retained. GU uses scalar wave base plus half-wave offset; down uses the 5120-row, 2 GiB SRD address bound. No reduction tree, rounding helper or slot order changes.

**Verification:** `VJ_ALLOW_GPU=0`. Manifest `vj_ds41_k7_v3.hip` flags `VJ_DS41_K7_V2_BUILD=1`, `VJ_DS41_RAW_K7=1` embedded. Raw launches are in `core/vm_ds41_dispatch.cpp:2103,2162`, not the batched helpers in `ds41_dispatch_hot.cpp`. `bash build.sh <stem>` invokes the requested compiler/gate. All pass, including the ABI-header gate: same ELF symbol names/types/bindings and AMDHSA argument layouts as reference (offset 0, GU 112 B, both down 256 B); code sizes/addresses and register counts differ. GU 40 VGPR/7808 B LDS, down 13304 B LDS, compute 13296 B. Zero scratch, spills, flat loads, v_mul_lo_u32 or s_bfe_i64. Privacy audit passed.

`VJ_ALLOW_GPU=0 TMPDIR=$PWD python3 check.py` checks binaries and compiles extracted reference/candidate lane math with host load and sdot4 emulation. 644,224 FP32 lane results matched bitwise on synthetic inputs, including 16 down widths; staging, row coverage and bit-flip negative control passed. This does not execute GPU swizzles, synchronization, BAR0 or model tokens. Require live bit parity and timing before adoption. See `check.log`, `*.log`, `*.isa`, `SHA256SUMS`.
