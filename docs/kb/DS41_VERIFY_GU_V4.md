# DS41 M-token verify: LDS-staged gate/up v4

`VJ_DS41_VERIFY_GU_V4=1` selects V4 gate/up for the staged Q3/W4 verifier (M=2–6).
This takes precedence over V3 GU and does not change WoA: set
`VJ_DS41_VERIFY_GU_WOA_V3=1` separately to keep V3 WoA. The down kernel,
weight images, CoPrune selector and cached prep/down patch offsets are unchanged.
Without the V4 opt-in the loader does not probe either V4 object.

V3 repeats the same global activation block reads in each phase and row pass.
V4 compacts the owners once per live workgroup and copies each owner's Q8 block
into LDS exactly once. Gate and up waves consume the same slabs. Each of four
slabs fixes the low two bits of the V3 logical K lane; its eight physical lanes
retain the five FMAs in increasing K order and reduce logical XOR 16, 8, 4.
Combining the slab partials then performs logical XOR 2, 1, without reassociating
FP32 operations. Non-canonical slots still retire before activation/weight reads.

On the offline TheRock gfx906 build, the M4/M6 compute kernels use 40/48 VGPRs,
8,464/12,688 B LDS, and no scratch, spills, atomics or LDS-direct dword loads.
The routed one-owner inner loop issues both exact b96 weight blocks before
using either; the two-owner path carries one block of lookahead. Neither routed
nor shared compute loops issue global activation loads. The whole-kernel static
`x4/vmcnt(0)` ratio falls from 1.42/1.56 to 0.56/0.60 because most V3 x4 loads
were redundant activations, not Q3 weights. This ratio alone is not a measure
of streaming throughput for V4.

CPU schedule emulation compares Q8_1 bytes against V3; mock-engine replay
compares cached and uncached dispatch packets. Neither proves silicon parity or
latency. A live follow-up should compare both GU labels (prep + compute) and
check weight cache locality: the V4 K lanes load strided Q3/W4 blocks rather
than V3's contiguous 32-block rows.
