# Independent research supplement • Hy4 M=1 TP3 • 2026-12-13 14:57 UTC

Information only. No GPU clearance, restart, retry, or campaign direction. All new experiments below were offline. Trial paths relative to `/srv/dev-bulk/builds/vj-raw-1212-230606/continuation24/neon/trials`. No live trial files modified.

## Independent incident finding

Before the reset I saw a narrowing conversion in the Wave 4 type-16 code objects. The installed TheRock 7.12 AMD clang 22 C++ probe in `offline-check.py` emitted readfirstlane.i64 followed by shl 32 and arithmetic shift right 32 before inttoptr for the direct cast. That is sign extension of the *low half*, not preservation of the full address. The two unsigned halves control optimized back to a plain i64 readfirstlane → inttoptr. The simplest reference is the original unmodified 64-bit pointer arithmetic without the builtin on pointers; first-lane promotion is meaningful only for truly uniform inputs.

Observed before quarantine: `opt-wave4a/vj_vm_moe_iq.hip:188–191` scale/sign/index/gx4, `opt-wave4b-2row/vj_vm_moe_iq.hip:159–162,265–268`. The disassembled `vj_vm_moe_iq_16` of Wave4A-IQ16 and Wave4C-ALL (SHA prefix b83e81aaa5d7) and Wave4B-2ROW (e5d6415edbc1) contained four s_bfe_i64 … 0x200000 operations. Ordinary Wave4A used cce1868997df, the same IQ binary as Wave2; the earlier ordinary Wave4A comparison did not test the new IQ code. Source directory names alone are misleading. The suspect binaries have since been removed, so this is a historical observation, not a byte-for-byte replay. A gate based only on opcode counts would be unsound; the discriminant is narrowing on a path feeding a memory address. Independent offline negative control: inputs with identical low halves and differing high halves, including low bit 31 set. No GPU reproduction is necessary.

`hy4-opt-wave4-bakeoff/job.log` swapped to Wave4A-IQ16 arm 1, then disconnected. At 14:54:32 UTC the kernel attributes faults on all three GPUs to vegajet PID 1730621. All five distinct logged page addresses match 32→48-bit sign extension. Strong convergence with the compiler probe; no instruction PC captured. At 14:54:36 the driver began resets and gpuq-safety failed reading telemetry (EBUSY), after the faults. 0c/45 reported reset success, 48 reported -5. Broker c6560dfa444942678936a690a6bacfea drained, safety latch closed. No evidence that this was a performance limit. No admission implied by code repair.

## New low-scope experiment: stable expert ownership, no grid change

Across the captured shapes, the selected experts are 16 slots, with 240 workgroups × 4 waves. Current flat stride is 960 rows (`r6/I1-LDS-GRID-DIRECT/src/ops/kernels/vj_vm_moe_iq.hip:145–154`). In the 1,536-output × 512-input down projection, there are 14,400 slot transitions across the per-wave row loops per launch. The 512-output × 1,536-input pair changes slot on every successive row of a wave. This is unnecessary for correctness.

A competing layout partitions the *same* 240 groups into 15 per selected slot. For block g, slot = g / 15, local = g % 15. Wave w owns rows 4×local+w, +60, … within that slot. Destination remains slot×rows+row, including repeated expert IDs. No cross-slot arithmetic, altered summation order or additional launches. The generic eligibility condition is nonzero selected count dividing actual grid size with uniform row count; the current mapping remains the control otherwise. CPU enumeration proved exactly-once coverage of all 8,192 and 24,576 outputs and the same 8–9 / 25–26 iteration distributions, including missing-row negative controls. It does not prove a performance win.

What changes: slot ID, expert plane bases and selected activation base can remain invariant outside the row loop. The short down vector needs only **eight FP32 values per lane** (two float4s). A one-time load per wave changes source-level activation demand across 41 down launches from 2,063,597,568 to 80,609,280 bytes/rank/token. These are repeated logical operands, not compulsory HBM reads. One shared 2 KiB vector per workgroup is an alternative if register lifetimes cross the existing occupancy gate; its LDS and synchronization cost count. For the long type-16 input, 24 floats per lane may be too costly; stable metadata only is a separate comparison. Exact output offsets, invalid ID behavior, alignment, register thresholds and fallback are material. Loss of cache locality across waves or already-cached inputs could erase the gain.

## Evidence for choosing comparisons

All four raw X-Ray captures in the scoped inventory were parsed. Three include detailed shapes (60,750 records); the first lacks shapes. Serialized host dispatch totals in ms, steps 1 / 9 — *not* ordinary uninstrumented savings:

|Snapshot|MLA block|FFN block|IQ16|IQ22|Aux|
|---|---:|---:|---:|---:|---:|
|Direct/X-Ray|34.56 / 35.70|15.61 / 15.54|9.81 / 9.79|7.67 / 7.67|0.76 / 0.76|
|Wave 2|22.98 / 24.19|12.50 / 12.54|9.40 / 9.73|4.98 / 5.18|0.95 / 1.04|
|Wave 3, different tokens|13.46 / 14.31|12.33 / 12.27|9.21 / 9.17|4.82 / 4.81|0.87 / 0.87|

**Highest remaining isolated expert time is IQ16.** Type 22 is the smaller, cheaper reuse test. Gate and up share x, so a descriptor-proven paired implementation is a different experiment from stable slot ownership. The entire saved Aux time alone would be under ~1.1 ms in these samples. The roughly 14 ms outside-program number has strong evidence of real expert work; treating it as avoidable launch overhead is unjustified. The FFN interval includes multiple buckets; adding routing, barriers and norm to it double-counts. No proven instant multi-fold win.

**Secondary indexing idea:** In the captured type-16 shape `rows=512`, quotient and remainder can be a shift/mask guarded by a power-of-two check. This removes the row-index division rationale without any pointer narrowing. The 1,536-row type-22 shape is not a power of two. This alternative competes with rather than stacks with stable slot ownership. Final ISA, not source counts, decides whether the compiler already removes the cost.

## Why Wave 3 is not a result yet

Wave 2 logged 20.61 tok/s, eight identical 48-ID sequences across four arms. The first Wave 3 sequence began 79,2651,1258. The next six FAST_DOT8-off/on and ordinary Wave4A sequences all began 198,63,20937, not Wave 2's 198,3061,1265. The later sinks-fixed control begins 70,747,198. Repetition within one variant is not cross-variant correctness. Matched prompt IDs and sampling settings are prerequisites to localizing divergence. No matched evidence here for 25.7–25.9 as a valid replacement.

Two concrete ownership observations: (1) Wave 3 initial K-B ledger reports 905,969,664 B on every rank, but local FP32 head geometry implies 311,427,072 / 299,630,592 / 294,912,000 B. Applied to the reported 132.7% anomaly, rank 0's shape implies roughly 45.6%, not above peak. Geometry alone cannot establish that the correct rows were bound. (2) In the earlier sliced-sinks version, `vm_split_policy.cpp:399–409` sliced the vector, `vm_engine.cpp:494–502,979–991` copied local pieces and `:1513–1514` added q0 again. Later `vm_lower_hy4.cpp` restored whole sinks, appropriate for that offset. A matched replicated-control versus sharded image with the *same* code object set separates the remaining placement question from kernel arithmetic. The first differing intermediate, not a whole-token aggregate, is the useful discriminator. `VJ_VM_DUMP` and `VJ_VM_TRACE` hooks exist in the source; no new run is authorized by this brief.

## Scope and reproducibility

`scan.py` scanned 4,029 files (2,598 unique contents, including copied source docs, fixtures, and 3,651 .log/.err paths) in the raw and Rescue roots. 22 kernel.log records; 12 distinct Neon IQ binaries at initial inspection. Scope is the extensions in the script and regular non-symlink files, not a claim about all past workstation files. `scan-index.json` pins that inventory; rescanning changing trials is not a frozen replay. The system kernel journal was examined separately. Prior fault strings in test logs are not live incidents. `offline-check.py` replays the pointer probe and schedule tests; `kernel-145432.log` and `supervisor-145432.log` are selected UTC journal evidence. `wave2.py` is the prior hash-pinned baseline comparison. No GPU jobs, host changes, queue changes or controller edits by this analysis.
