# W47A — single-pass DS4.1 verify, gfx906

**Offline implementation; no silicon results.** Set `VEGAJET_DS41_VERIFY=7` through `12`, or `VJ_DS41_VERIFY_M12=1` for 12 if the width is unset. An explicit width wins. M includes the root: M12 verifies up to **11 drafts**. Short windows retain the M4/M6 symbols. The fallback chained cascade remains available without wide verification.

## Implementation

`core/vm_engine.cpp` binds separate wide objects and expands one verify window. Dense consumes each weight stripe across two six-row banks. Compact GU and down use 240 persistent workgroups, skipping repeated expert IDs without dropping duplicate output slots. `ops/kernels/vj_ds41_verify_m12.hpp` contains the host/device ownership and ordering helpers. The wide path requires Q3/W4 MoE and preserves all six routes; it does not implement wide Q2 screening or pruning.

The path includes wide WoA, HC collapse/pre, BF16 router, head, split AR, CSA ring/undo and micro-row support. Unpromotable descriptors retain scalar steps within the window. See `DIAGNOSIS_W47A.md` for limits and follow-up checks.

## Offline gfx906 evidence

Release build in excluded `build_w47a`, `MAKEFLAGS=-j2`. The 16 focused CTests and the pack-backed M12 fit CTest passed. Strict resource checks passed for 50 kernels in 26 objects, including 12 wide symbols in 7 objects. Hard gate and diagnostic audit ran separately (`--audit` alone does not enforce the resource checks). Wide ELF notes also checked for one inline by-value argument at offset 0 matching `vj_ds41_verify_m12.abi`, zero private bytes, zero VGPR/SGPR spills, and disassembly free of `s_bfe_i64`.

| Wide object | Max VGPR | Max LDS B | Whole .text B |
|---|---:|---:|---:|
| dense v5 | 42 | 7,712 | 11,224 |
| GU compact + prep | 30 | 10,752 | 17,896 |
| down v5 | 41 | 13,904 | 6,296 |
| HC collapse + pre | 28 | 72 | 11,428 |
| WoA v3 + prep | 40 | 0 | 6,932 |
| router onepass | 45 | 4 | 16,776 |
| head batch | 47 | 12,304 | 11,672 |

`tests/test_ds41_verify_m12_cpu.cpp` checks M7–12 dense stripes against one-row replay, a negative control, expert schedule coverage, representative GU/down arithmetic and quantization, HC/FP16 wire indexing, router outputs and cache cuts. Companion attention, head and micro tests cover wide numerical replay and dispatch. These are CPU checks, not a demonstration of bit equality on MI50.

## 40-layer fit

`VJ_FIT_M12=1 VJ_FIT_CTX=2048 build_w47a/test_ds41_40l_vram_fit "$VJ_DS41_PACK"` uses the real pack metadata, promoted defaults, TP3 and a 60-CU mock backend with a 30.5 GiB arena. All ranks armed 12 rows and 1,720,320 B of reusable verifier scratch. Scratch aliasing was enabled but the alias counter reported zero savings. No additional Engram KV sharding was required.

| Context / sizing mode | Rank 0 B | Rank 1 B | Rank 2 B |
|---|---:|---:|---:|
| 256 | 30,452,441,856 | 30,651,997,184 | 30,437,598,720 |
| 2,048 | 30,539,183,616 | 30,738,738,944 | 30,524,340,480 |
| 8,192 | 30,836,583,936 | 31,036,139,264 | 30,821,740,800 |
| 2,048 + DSpark sizing | 31,476,003,840 | 31,673,791,488 | 31,459,393,024 |

Peak was **29.499 GiB** including DSpark weights/state, below 30.2 GiB. DSpark sizing filters proposal launches. These are arena offsets, not runtime device memory readings.

Local evidence: `build_w47a/{check-tests,fit-ctest,gates-final,elf-check,privacy}.log`. The privacy audit passed.

## Benchmark handoff

`tools/vj_bench_verify_m12.cpp` builds as `vj_bench_verify_m12`. It selects visible device 0, rotates more than 32 MiB per weight family, compares all output images byte-for-byte before timing, and alternates arms for at least one second each. It measures **2×M6 vs 1×M12** for dense + GU + down/combine + HC. Only the coordinator may run it under a Card-0 lease. GPU parity, timing, TP3 throughput and absence of a hardware regression are unverified.
