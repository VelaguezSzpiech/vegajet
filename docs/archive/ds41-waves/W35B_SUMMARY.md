# W35B — verify GU v6 (offline candidate)

`VJ_DS41_VERIFY_GU_V6=1` selects v6 ahead of v5/v4, without changing defaults or selecting WoA. Both widths reuse the v3 prep packet, scratch, pruning and inactive-slot contract. No GPU execution. Neither a speedup nor device bit parity is established.

## Why investigate activation reuse first?

* `vj_ds41_verify_gu_v5.hip` already maps one candidate and 32 output rows per WG. At M=6 it launches 37 × 24 = 888 WGs, not a serial expert loop. `make_slot` in `vj_ds41_verify_gu_woa_v3.hpp` marks duplicates and drops negative. With U unique experts there are 24(U+1) useful WGs: 216, 312, 600, 744 at U=8,12,24,30. That is enough independent work to cover 60 CUs, not proof of sustained occupancy. Empty WGs still pay argument checks and a slot load; no five-cycle guarantee.
* `v5::rows` uses four waves/WG. For one owner the halves handle different rows (four row iterations); otherwise both halves address the same weight row and different tokens (eight iterations). Up to two routed owners share a gate/up pass. At three or more, and for shared W4, gate and up run separately. Each pair calls `step` again; a final odd pair duplicates one owner. This is weight reuse, but not one unpack across the cohort. There is only result LDS. `load_activation` issues cacheable VMEM to the 48-byte-stride scratch on **every row**, not necessarily HBM misses.
* Example: with 12 experts each serving three tokens the routed v5 lane payload for X is 12 × 2 phases × 4 half-wave owners × 768 rows × 160 blocks × 40 B = 472 MB/layer. With 24 experts serving one or two tokens it is 36 × 768 × 160 × 40 = 177 MB. These are logical requests, not measured bus bytes. V6 stages 36 × 2 × 24 × 160 × 48 = 13.27 MB in either case. Shared X adds 59 MB versus 2.21 MB. This targets cache/VMEM issue pressure, duplicated work and long serial row loops, not just HBM bandwidth.
* Down v3 instead uses 160 WGs of 256 threads, iterating a compact expert schedule. It stages 960 B per owner in LDS for 32 rows, uses eight K lanes, a two-deep weight pipeline and one projection without GU's nonlinear Q8 epilogue. K7 fused stages a single input for 16 half-waves × two rows. Neither comparison isolates the cause of the timing gap. TheRock static x4/wait: GU v5 2.50, down v3 0.44, K7 fused 0.29. The diagnostic flags both comparators for low ratios and K7 for terminal drain. It does not count Q3 dwordx3 as x4 or weight loops by dynamic trips. The supplied 298/99 us cannot be apportioned exactly without device counters and actual U/owner histograms.

## Candidate

`ops/kernels/vj_ds41_verify_gu_v6.hip` uses 1024 threads (16 waves, 32 half-waves) per 32 rows with no row loop. The early slot check rejects inactive candidates before LDS staging or weight loads. Each half-wave keeps its row's owner accumulators in registers through five K tiles. Six aligned activation vectors per loader cover two Q8 blocks. All 32 rows share the staged tile. One 96-bit Q3 load and paired metadata per lane feed one stripe decode across active tokens; shared W4 uses 128-bit loads. The original lane-to-K mapping, FMA order, XOR reduction, asymmetric clamp/SwiGLU and Q8 permutations remain. Gate and up meet in result LDS before the in-kernel register epilogue. Risk: two barriers per tile per phase plus one before quantization, larger WGs and more expensive empty slots may offset the saved work. The VGPR-only five-wave classification is not achieved occupancy.

For U experts the unique weight footprint including shared is `3,440,640 U + 4,423,680` bytes. At 715 GB/s cold-stream floors are 63.9 us (U=12) and 121.7 us (U=24). At U=24, 112.5 us would exceed that ceiling; 137.5 us requires 633 GB/s. Use actual layer routing before extrapolating to 40 layers.

## Offline evidence (gfx906, TheRock 7.12)

| entry | VGPR | SGPR | LDS B | text B | x4/wait | MUL32 |
|---|---:|---:|---:|---:|---:|---:|
| m4 v6 | 44 | 63 | 7168 | 8728 | 2.60 | 2 |
| m6 v6 | 46 | 71 | 10752 | 11032 | 2.60 | 2 |

Both `vj_strict_gate.py` strict and `--audit --require-audit-pass` passed, as did `vj_hsaco_gate` and `vj_isa_scan`. Zero scratch, SGPR/VGPR spills, flat ops, LDS-direct dword loads, s_bfe_i64 or audit hazards. ELF by-value offset 0; hidden block counts 192/196/200. Gates enforce the ABI and MUL32 ceiling. Local unbundled files in `build/` (SHA-256):

* m4 v6 `01ccac374c92bc21fca8c12bcd11db5e2394cc7f8b120be2a3959ad1cd1b5183`
* m6 v6 `4e829738cf42b64cb67f430751bde570a8e55dd731c6213548df579cb18920e7`
* m6 v5 `002cf9bd3e5d4abb3394b3bfb6e8baa10017dad51cc34f439c789d5318e6e71a`

CPU parity models v5 owner pairs versus v6 tiles over one full 32-row block, M=2..6, all feasible U in {6,12,24,36}, plain/CoPrune/AcceptMoE, exact codes/scales/sums and a corruption control. Separate fast-verify schedule tests cover prep, grid, template replay and selection. These cannot test HIP hardware rounding or synchronization.

## Coordinator screen

Build target `vj_bench_verify_gu` with `VEGAJET_ROCM_PATH` pointing at TheRock. In the authorized serialized Card-0 environment, the benchmark takes one argument: the directory with `vj_ds41_verify_gu_m6_v{5,6}.hsaco`. Local executable `build/bc/vj_bench_verify_gu`, argument `build`. It times 64 compute calls after four warmups per variant for U=12 and 24, checks status and byte equality of the three output planes with different initial poison, and reports effective unique-weight GB/s. Prep is excluded. Confirm live output/token parity and X-Ray on the same routing before promotion.
