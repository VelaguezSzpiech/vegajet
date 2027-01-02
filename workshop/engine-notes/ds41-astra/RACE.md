DERIVED: The source exposes substantial decoding and scheduling work, but does not prove which resource causes the measured bandwidth. My concrete candidate below does **not** justify a 1 ms plain-step gain. Exact machine-instruction counts, waits and register allocation require the compiled ISA; source-level counts must not be presented as those measurements.

DERIVED: Recounting your CSV corrects Down to **26 IQ1_S and four IQ1_M**, not 27 and three. There are **five formats overall**, four of them IQ formats.

| Format | Gate/up layers | Gate/up total µs | Down layers | Down total µs |
|---|---:|---:|---:|---:|
| Q1_0 | 24 | 522.4 | 4 | 95.4 |
| IQ1_S | 14 | 595.7 | 26 | 582.9 |
| IQ1_M | 0 | 0 | 4 | 80.6 |
| IQ2_XS | 2 | 128.3 | 4 | 103.8 |
| IQ2_XXS | 0 | 0 | 2 | 79.8 |
| Total | 40 | 1,246.4 | 40 | 942.5 |

DERIVED: Total reported launch work is **2,188.9 µs**, carrying **508.94 MB/card**. This is not a three-card critical-path measurement.

DERIVED: Counts below assume the source defaults, hidden=5120, inter=768, six separate one-token experts. “Block” means a quantization block; “WG” means a workgroup. Instruction counts are wave-issued operations unless explicitly described as lane operations.

DERIVED — IQ1_S gate/up:
- `kThreads = 320u` and `blk = tid >> 4`: five waves/WG, four 256-weight blocks/wave, 16 weights/lane. `VJ_ROW1_WAVES=4` is a launch-bound argument, **not four waves/WG**.
- `kDefaultRpg ... : 20u`: 39 WGs/expert, 234 WGs and 1,170 waves/launch. Each full WG computes 20 gate/up row pairs; its final counterpart computes eight.
- `WStream::load`, the three `raw_buffer_load_b16` lines: three weight instructions/lane evaluation. Six for one gate/up row pair.
- Per 256-weight block and matrix: 16 lanes request 96 bytes for 50 unique bytes. This duplication consumes load-path work; it does not imply 96 HBM bytes.
- `eval_one16`, `read_goff` twice followed by four `read_h4`: six dependent LDS reads/lane evaluation, returning 40 bytes. Gate/up doubles that.
- `dh = dot2_f16...; dl = dot2_f16...`: 16 dot instructions/evaluation, forming two ordered eight-instruction chains.
- `finish_dot16`: one FP16 conversion, integer scale extraction/conversion, one FP32 FMA and two FP32 multiplies.
- A full 20-row WG therefore issues **600 useful weight loads, 1,200 logical LDS reads, 3,200 dot instructions and 800 DPP adds**, before addressing, decoding, scaling and control.
- `g_next = gs.load(..., soff)` adds one unused gate prefetch on the even-row ending: another **15 wave-issued load instructions/WG**. Its buffer bounds prevent a useful next-row fetch.
- `init_lds`: 8,848 bytes copied/WG. Activation initialization reads 20,480 bytes/WG and constructs 16 stationary packed activation registers plus `sx8`.
- Across 234 WGs, that is approximately **2.07 MB of table initialization and 4.79 MB of activation requests**, in addition to weights; caches determine HBM traffic.
- `sum16_quad_to_lane15`: 16 DPP adds per two rows, with an initial `s_nop 1`. “ZERO s_nop” in its comment means no intervening nops, not literally none.
- Lane 15 writes partials. After `__syncthreads()`, only `tid < cur_n` performs the epilogue: 40 partial reads and 40 sequential FP32 additions/output row.
- Thus five waves cooperate on the dot work, but only part of one wave performs the final block sum and SwiGLU. The other waves cannot begin another WG’s work until resources are released.
- There are two WG barriers for the default tile. `__builtin_amdgcn_sched_barrier(0)` is a compiler scheduling boundary, not a hardware barrier or independently chargeable stall.
- The table has lane-dependent addresses. Bank conflicts and two-stage lookup latency are plausible costs; their magnitude is not derivable from these declarations.

DERIVED — Q1_0 gate/up:
- Defaults select 1,024 threads, 16 waves/WG and three output row pairs/wave. There are 96 WGs and 1,536 waves/launch.
- `cb += kChunkBlks`: three chunks, containing 16, 16 and eight quantization blocks.
- `Q1Stream::load`: two weight instructions/evaluation; `eval_q1_step`: eight LDS reads, seven balanced additions, one half conversion and one multiplication.
- `acc_g[r] += ...` adds another ordered addition/evaluation.
- A full WG issues **576 weight loads, 2,304 logical LDS reads, 2,304 accumulation/tree adds, 288 scale multiplies and 288 half conversions**.
- Its final reduction adds **384 DPP adds, 384 readlane operations and 288 cross-quarter adds**, plus the explicitly written nops.
- `build_chunk`: each chunk writes all 32 KiB of the activation-product table, including zero entries for the final half-empty chunk. Total: **96 KiB/WG**, or 9.44 MB/launch.
- Construction performs 512 × three sets of four base additions/subtractions and 16 table-result additions, plus sign operations and addressing.
- Five WG barriers occur per default tile: three after construction and two before reuse.
- `active_blk ? voff_d : 0u` redirects inactive final-chunk lanes to valid weights; it does not suppress their weight or LDS instructions. One sixth of chunk lane capacity is padding.
- Table addressing avoids additional data-dependent bank collisions within each 32-lane half. That does not make eight LDS instructions free.
- Unlike IQ1_S, each wave finishes its own rows without a cross-wave epilogue barrier. Different bytes/weight, arithmetic and synchronization explain why comparing GB/s alone is misleading.

DERIVED — Down IQ1_S:
- The supplied specialized `down_row1` is fundamentally different from `down6`. Its declaration explicitly requests **64 VGPRs**, already above your new-design ceiling.
- `tab[4096]` occupies **64 KiB**: one WG/CU regardless of reducing VGPRs alone.
- Grid 60 × 1,024 means **960 waves**, 16/CU under an even placement. Twelve waves handle six complete expert pairs; four handle the shared strips.
- `fetch`, for each of three blocks: one b128, one b64 and one b16 load. That is **nine weight instructions/lane**, or **144/WG**, requesting 78 bytes/half versus 75 unique bytes.
- Each lane computes one output’s half contribution: 16 octets × three blocks. Each octet uses eight FP32 FMAs, followed by one scale FMA.
- Therefore: **432 FMAs and 384 half-to-float conversions/lane**, plus scaling and 15 additions for the half’s balanced reduction.
- `wn[n] = look(0u,n)` and the rolling `look(...)`: **51 b128 LDS lookups/lane**, 48 useful and three unused at the end.
- That is **816 wave-issued b128 reads/WG**, about **50.1 MB of lane-requested LDS data/launch**, plus 3.93 MB of table writes.
- `inputs` similarly requests 51 eight-float vectors/wave. These addresses are wave-uniform; actual scalar-load lowering and cache service require ISA inspection.
- Three WG barriers precede completion: after table construction, before reusing its storage, and after writing partials.
- `if (wave > 1u) return`: only two waves/WG finish. Shared-strip completion additionally uses scratch writes, an atomic counter and six ordered expert reads/FMAs.
- The header’s “32 rows/WG” description of `down6` does not match its shown body: `base = blockIdx.x * 16u` processes 16 outputs/WG.
- Its one-token branch instead uses, per lane/block iteration, six weight loads, two activation b128 loads, six logical LDS reads and 18 FMAs for two outputs.
- Do not assign both kernels’ costs to the 21 µs measurement. Dispatch identification is required.

DERIVED: These counts identify expensive paths. They cannot establish exact `s_waitcnt` counts, bank-conflict cycles, cache-line transactions or the dominant bottleneck without ISA and counters.

ESTIMATE — One concrete candidate: replace IQ1_S indices with directly stored two-bit grid entries; retain the existing arithmetic and logical ownership.
This is the strongest simple way here to remove both IQ1_S lookup stages entirely. It costs capacity, so it is a candidate to reject quickly, not a promised deployment.

DERIVED: An IQ1_S block becomes **70 bytes**: 64 bytes of decoded two-bit grid entries, four bytes of scale/sign nibbles and the original two-byte scale. Original size is 50 bytes.
Store separate contiguous code, nibble and scale planes, packing across blocks without per-block cache-line padding.
For gate/up, adjacent lanes load adjacent four-byte code words; for Down, store each octet position across consecutive output rows.
These are different tensor-specific layouts, each replacing its original representation. No second resident copy exists.

ESTIMATE: Keep gate/up at 320 threads, five waves and 20 rows/WG; retain the two-row unroll.
Keep Down’s 60-WG ownership and expert-combination protocol initially, but replace its 64 KiB table with the partial-sum storage.
Stream Down’s octet codes instead of retaining all original index arrays. Keep activation loads wave-uniform.
Target **40–48 VGPRs** by decoding one packed pair at a time and limiting prefetch to one next code set.
This is a register budget, not proof: reject any binary exceeding 48 or using scratch.

DERIVED: The packed-half construction can use the existing `pair`/`less` idea:
`pair(q,k)` constructs exact half values `128 + trit`; packed subtraction produces the desired small values.
For gate/up, preserve `trit_f16_hi_byte`’s mapping, including its treatment of code 3; canonicalize that code while loading.
For Down, preserve the original numeric code and subtract 128.875 or 129.125 according to the sign.
Do not replace either path with a mathematically equivalent FP32 expression.

```text
// DERIVED structural pseudocode; packed-half operations require ISA verification.
gate_up_eval(code16, d_bits, scale_sign):
    dh = old_init_delta_sx(scale_sign, sx8); dl = +0.0f
    for j = 0..7, in today's order:
        p = packed_half_sub(pair(code16, j), half2(129.0))
        dh = old_dot2(p, xh[j], dh)
        dl = old_dot2(p, xl[j], dl)
    return old_finish_dot16(d_bits, reconstructed_h, dh, dl)

// Down: same logical t, b and expert ownership as today's row1 kernel.
for each pass c, then t = 0..7:
    acc = +0.0f
    for b = 0..2:
        code8 = load_octet_plane(output_row, half, c, t, b)
        dot = +0.0f
        for j = 0..3:
            p = packed_half_sub(pair(code8,j), old_sign_constant)
            dot = fma(float(low_half(p)),  old_x[2*j],   dot)
            dot = fma(float(high_half(p)), old_x[2*j+1], dot)
        acc = fma(old_dl[b], dot, acc)
    old_level0_level1_level2_tree(acc)
old_half_join_and_six_expert_fmas()
```

DERIVED: Arithmetic equivalence is conditional on exact decoded half bits and unchanged machine arithmetic.
Gate/up preserves each lane’s two dot chains, delta initialization, finishing operations, DPP tree and sequential block sum.
Down preserves each logical octet’s eight FMAs, three block FMAs, half tree, half join and six expert FMAs.
It must not adopt a new dot instruction or reassociate scales. The current row1 mapping already implements logical reduction lanes temporally; preserve that mapping.

| DERIVED hot-path count | Old | Candidate |
|---|---:|---:|
| Gate/up full WG weight loads | 615 including final prefetch | 600 useful; omit final prefetch |
| Gate/up grid LDS reads | 1,200 | 0 |
| Gate/up dot instructions / DPP adds | 3,200 / 800 | unchanged |
| Down WG weight loads | 144 upfront | 768 octet loads, plus metadata |
| Down WG grid LDS reads | 816 | 0 |
| Down FMAs/lane | 432 | 432 |

ESTIMATE: Direct pair construction costs roughly **5–7 vector instructions/pair**, depending on constant folding and shifts.
That adds approximately 16,000–22,400 pair-construction instructions/full gate/up WG, before crediting removed index/address instructions.
Down adds approximately 960–1,344 pair-construction instructions/lane, before those credits.
These are substantial replacement costs. Eliminating LDS is not automatically a win, especially with Down’s increased VMEM instruction count.

DERIVED: Q1_0 stays on its existing exact table kernel. IQ2_XS and IQ1_M retain their current decoders; IQ2_XXS and Down Q1_0 source are absent, so claim no change or saving there.
Cold IQ1_S experts must be converted before publication, with the original task order preserved. Missing experts must still be supplied; skipping them changes the result.
The 40% IQ1_S expansion can evict resident experts. Conversion, transfers and extra misses count against the result. Without an acceptable residency replay, do not ship this layout.

ESTIMATE: Optimistic screening forecasts, not instruction-calibrated predictions: **gate/up IQ1_S 27 µs; gate/up Q1_0 21.1 µs; Down IQ1_S 15 µs**.
Using every CSV timing, unchanged other formats give **426.6 µs local savings**. Using ordinary 41/21/21.1 µs baselines gives only **352 µs**.
Neither figure subtracts overlap or cold-expert penalties; neither establishes the slowest card’s improvement.

DERIVED: There is a stronger rejection bound for this candidate.
Affected IQ1_S bytes become `(14×9.22 + 26×4.61)×1.4 = 348.516 MB`.
Even at 862 GB/s, their streaming floor is **404.3 µs**, against **1,178.6 µs** old work: at most **774.3 µs saved**, with Q1_0 unchanged, before arithmetic, overlap or misses.
Thus this design cannot reach 1 ms under the stated HBM-streaming model. That does not prove all exact designs impossible.

DERIVED: The simulator must first reproduce baseline dispatch, emitted ISA, VGPR allocation, scalar-cache requests, LDS service, partial-line traffic and final-wave timing.
It must exhaustively compare decoded grid entries and validate intermediate accumulator bits, reduction operands, all tails, missing-expert publication and shared-strip completion.
Refute the candidate on spills, >48 VGPRs, any bit mismatch, residency regressions, or lack of a measured launch win.
Finally replay all three cards’ dependencies and recompute the longest path. **No supplied evidence supports a qualifying exact 1 ms design yet.**