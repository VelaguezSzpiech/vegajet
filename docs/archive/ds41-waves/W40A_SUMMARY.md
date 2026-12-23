# W40A — Raw M=1 router and boundary handoff

**Offline only.** Both candidates default off. No GPU access, device timings, on-device numerical parity, token parity, or multi-ms win is claimed. The 7.5 µs Router Super and 22 µs Boundary V3 targets (and the combined 2.5–3.2 ms/token goal) are coordinator A/B gates, not results.

## Router Super — `VJ_DS41_ROUTER_SUPER=1`

One launch replaces the raw BF16 136×5120 logits and uncapped R3/K6 Top-6 at unit gate temperature and no top-p. The loader reads the kept router row count from the pack index instead of the original expert count in config. FP32 uses the existing general fused R3/K6 fallback. MTP and unsupported shapes keep their own schedules.

- 68 WGs × two full row waves (136 useful waves). Paired rows halve arrival atomics vs W36B. Each lane issues six b128 loads in a cluster and retains the original ten in-order dot8 groups and Wave64 XOR tree. This does **not** meet the proposed 180–240 WG geometry; splitting the lane-local FMA chain across K would lose the baseline rounding order.
- Both producer waves drain before one agent ACQ_REL arrival. The winner alone loads the scores, selects six via Wave64 DPP/swizzle max + ballots, then resets the counter. This avoids the W36B full-list merge network and does not spin. Selection uses the full FP32 order word; equal keys pick the lowest expert ID. The normalization sum remains in winner order.
- Fresh 40-layer Recipe D dry-run: **597 → 557** dispatches/token with Super alone, 40/40 layers, no generic fallbacks or bad descriptors. V3 alone leaves 597; both candidates give 557. Dry-run with the quarantined Attn boundary gives 560 alone and 520 with both candidates. These are plan counts, not latency measurements. No device opens were observed in the dry-run syscall traces.

## Attn→FFN Boundary V3 — `VJ_DS41_HC_BOUNDARY_V3=1`

The 43.2 µs/call in W40 X-Ray is an aggregate, not a phase timing. Static hot-path suspects: only 20 of Mega's 49 WGs push/reduce, then all consumers wait on the slowest tile. The 24 mix rows read the same 80 KiB H image separately, one WG reloads H for collapse, and the final coefficient WG serializes Sinkhorn-20. Mega's audit shows 0.50 x4/wait; scalar peer-flag traffic, ordering and other non-GEMV paths are included in that metric. `hc_pre_v2` is a separate 24-mix + 20-collapse-WG schedule with its own arrival/release tail; the 29.1 µs X-Ray reading is not solely bandwidth.

V3 keeps the exact FP16 wire and rank order, but stages the raw collapse on the AR producer and uses each b128 residual load for two mix rows. Logical H reads for mix halve from 1,966,080 B to 983,040 B/layer (not a measured HBM-byte reduction). Collapse exchanges four H reads for one staged FP32 vector plus its producer store. Each original FMA chain, the ordered eight partials, exact RMS and quantization trees, and 20 Sinkhorn sweeps are retained; DPP quad broadcasts replace row gathers without reassociating sums. It still has a bounded producer grid release. A non-temporal epoch peek avoids invalidating the cache on unmatched polls; the matching acquire load gates H and staged-collapse reads. V3's whole-kernel x4/wait is still low (0.26).

**BAR0 ISA:** producer waves drain before `s_barrier`; leader `vmcnt(0)` at `0x1f38`, `buffer_wbinvl1_vol` at `0x1f3c`, then epoch store (`global_store_dword glc slc` at `0x1fa8`). The wrap-safe poll loads `glc slc` at `0x2114`; the successful path invalidates at `0x4288` before branching back to the tile rendezvous and consuming RX. Peer wait has a clock bound and sticky abort; the intra-device grid wait is also bounded.

## Already-merged FFN→Attention boundary — audit verdict

- **Publish and acquire pass static inspection.** `vj_ds41_hc_attn_boundary_fused`: producer drain/barrier at `0x2b5c`–`0x2b68`, leader `vmcnt(0)` at `0x2b7c` and invalidate at `0x2b80` before flag store at `0x2bf8`. The flag load is `global_load_dword ... glc slc` at `0x2da8`; the success path invalidates at `0x4888` before returning to the tile rendezvous and loading RX. The separate device-local grid sense uses acquire `glc` at `0x327c` with invalidate at `0x3288` and a bounded timeout.
- **Engram edges pass lowering inspection.** The next-layer metadata guard excludes both L1 and L14 from fusion so their Engram writes precede attention prep. The real-pack dry count eliminates 37 transitions, not 39; at the baseline X-Ray cost that is up to 1.079 ms of removed HC Pre V2 calls *before* accounting for expanded boundary work. Host binding uses the next layer for attention operands and the prior layer for the down bank, checks RX footprint and in-place H, and patches the actual output VA and epoch.
- **59 WGs fit statically on an exclusive 60-active-CU gfx906, not a live residency guarantee.** The K7 shape is `ceil(5120/88) = 59`, with 1,024 threads/WG (16 Wave64s, four per SIMD when resident). ELF reports 45,864 B LDS/WG (one WG/CU at 64 KiB), 40 VGPR (six wave slots per SIMD by VGPR), 100 SGPR (112 rounded, four waves fit), no private scratch, and a 1,024-thread maximum. None of those resources lowers the one-WG/CU bound. The normal host AQL queue requests full queue percentage, but the code does not enforce active-CU availability or exclusive occupancy; the generic binder's 64-tile maximum is a flag-ring limit, not a residency check. Do not equate aggregate capacity with measured progress or lift the existing `VJ_DS41_FUSE_ATTN_BOUNDARY` live quarantine.

## Offline checks and coordinator benchmarks

| gfx906 symbol | VGPR | LDS bytes | text bytes | host / hidden block-count-x offset | x4/wait |
|---|---:|---:|---:|---:|---:|
| `vj_ds41_router_super` | 39 | 0 | 4,632 | 64 | 2.73 |
| `vj_ds41_hc_boundary_v3` | 33 | 20,848 | 10,644 | 256 | 0.26 |
| `vj_ds41_hc_attn_boundary_fused` | 40 | 45,864 | 12,184 | 256 | 0.32 |

Manifest, strict size/spill/ISA and ABI checks passed for both new objects. No flat ops, LDS-direct dwords, `s_bfe_i64`, or banned raw load/wait asm in the candidate sources; Super has zero `MUL32`. `--audit` reports terminal drain OK and zero hazards on all three above. Super passes `--require-audit-pass`; V3 and the existing Attn boundary retain low-x4 advisories. The legacy Mega audit also flags one terminal path; its code was not changed to tune the comparator.

Built `vegajet`, both new HSACOs, `vj_bench_raw_router`, `vj_bench_raw_boundary`, and five focused CPU tests (5 passed with the checkpoint fixture). CPU tests cover router bit-exact logits, ID/weight ties and counter reuse, and V3 FP32/BF16/Q8/Q8_1 and Sinkhorn-20 bit parity over four simulated epochs and three ranks, including gamma/no-gamma and corruption controls. The real-pack `test_ds41_prefill_safety --raw-w40` MockBackend check also passed: each of the three ranks bound both Super routers, both V3 boundaries (20 AR tiles, epoch patch, partial VA), and the K7 Attn boundary (59 tiles, epoch patch, output VA). Engram is disabled in this two-layer binding check only; the full dry runs above retain it. Artifacts, commands' output, code-object hashes and disassembly are under `build/w40/` (ignored).

Coordinator: run the two microbench binaries from `build/gpu-gfx906/` under the rig queue on the leased card, masked as HIP device 0, with `build/gpu-gfx906/hsaco` as the sole argument. Both use 40 distinct layer images and timed warm sweeps. Router compares two launches against one and reports exact ID/logit/weight parity. Boundary times the raw FP32 activation image and separately compares all outputs; its rank-zero loopback uses ordinary VRAM with pre-ready zero-valued synthetic peers, not PCIe BAR0. These timings cannot establish TP3 BAR0 latency. Then use an independent Raw M=1 A/B with each toggle alone and check exact token parity before stacking or promotion.
