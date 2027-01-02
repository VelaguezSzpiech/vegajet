# W78 — DS4.1 grouped MoE prefill, gfx906

**Offline implementation and CPU parity passed. The ≤57 ms / 256 tokens target is unmeasured.** The 160 ms starting point is W76 §2.2's estimate, not a timing from this work. No device access or live checkout edits.

## Handoff

- `prefill_moe_turbo.patch` applies to the supplied working tree (HEAD `df41fc7` plus its local changes). Includes the optional object registration, gate entries, runtime routing and `tests/test_w78_moe_turbo.cpp`.
- `hsaco/vj_prefill_moe_q3_turbo.hsaco` is the new object. Keep the existing grouped object for prep, combine and fallback. Rebuild the host and its embedded gate manifest with the patch. `SHA256SUMS` columns are SHA-256, byte count and relative path.
- Use `VJ_DS41_PREFILL_TURBO=1` on the existing DS41 fast-prefill path. `VJ_DS41_TURBO_MOE=0` or `off` disables just this optimization. Flags are latched at setup. Missing turbo symbols on any rank, M=1, or >256 experts select the old route. No decode launch changes.

## Implementation

1. `vj_moe_csr_build`: one 256-thread WG per layer **per rank**, reading replicated rank-local router output. Thirty-two ordered assignment shards build LDS histograms. A packed inclusive scan computes counts, 8-tile starts and compact bucket IDs. Shard-local prefixes give stable token-major scatter without atomic ordering. Handles duplicate IDs, negative tail sentinels, zero-weight invalid IDs and the trailing shared bucket; out-of-bank positive IDs with nonzero weight set kernel status and use a bounded slot. The live routed tile count is in `token_off[1024]`, outside the compact prefix for ≤256 experts. The host supplies a safe tile upper bound, not a readback.
2. `vj_moe_gu32`: coalesces up to four adjacent 8-tiles **within** one bucket. One 1,024-thread WG owns 32 rows; four 256-thread panels each keep eight token accumulators per lane. Per gate or up pass and K=256 slab, load each Q8 block once into LDS and broadcast it across 32 rows. Four waves load the packed weights once for up to 32 selections. Only the last partial panel is zero-padded. The 8-lane K traversal, XOR sum tree, asymmetric SwiGLU, stripe order and 32-element Q8 requantization are unchanged. An 11-selection expert needs one GU weight stream per projection instead of two. This is a count of logical loads, **not** a measured L1 or HBM ratio.
3. `vj_moe_dn8` visits only routed tiles. `vj_moe_dns8` maps the 32 shared tiles at M=256 to **224 WGs** via seven disjoint stripes of 64 output rows per tile. At 5,120 rows each stripe owns 11 or 12 row blocks. This splits output rows rather than K: every dot keeps its original four-lane FP order, one writer and no second reduction, intermediate buffer or atomic. Down still uses 8-selection tiles.
4. On eligible layers the dispatcher no longer calls `flush()`, downloads IDs/weights or uploads a CSR. This removes the 40 router-specific drains for a 40-MoE-layer chunk. All dispatch barriers, BAR0 preflight, bounded AQL slices, per-slice waits/status downloads and final flush remain. Each concurrent MoE AllReduce descriptor gets its own staged VA; the old single reused VA would have overwritten earlier epochs. The opt-in fast descriptor arena grows from 64 KiB to 12 MiB/rank to retain per-token fallback router tables across layers, subject to existing alias and capacity checks.

## Verification

`bash build.sh` used TheRock 7.12 `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm`, unbundled ELF, a locally rebuilt patched manifest gate and `vj_strict_gate.py --max-vgpr 64 --max-lds 24576` with a 24-byte kernarg map. No manifest bypass. Object `.text` 16,196 B. All four hidden block-count offsets +24. Zero scratch, SGPR/VGPR spills, FLAT, direct-to-LDS loads, `s_bfe_i64` and waivers. See `vj_prefill_moe_q3_turbo.gate`, `tmp/*.notes` and `tmp/*.s`.

| Symbol | VGPR | SGPR | LDS bytes | Text bytes |
|---|---:|---:|---:|---:|
| vj_moe_csr_build | 14 | 64 | 17600 | 3180 |
| vj_moe_gu32 | 61 | 60 | 19584 | 5444 |
| vj_moe_dn8 | 52 | 84 | 0 | 3360 |
| vj_moe_dns8 | 50 | 84 | 0 | 3680 |

`bash verify.sh` exited 0 (`verify.log`). The CPU test executes the new bodies using cooperative lane contexts, a memory-backed Buf, and CPU reductions. Compares every used CSR field to `build_csr` and `eaq`, `eas`, `ed`, plus combined token vectors to the existing scalar oracle, byte-for-byte. Includes corruption controls on inverse slots, Q8 and down output, and invalid router status tests.

- M=256, top-6, 136 experts: 1,536 routed assignments, 289 total 8-tiles in the seeded test. 224 shared WGs; all 131,072 combined FP32 elements matched (512/128/512 reduced geometry).
- M=2: full 5120/768/5120 dimensions with one expert and two routed slots; all 10,240 output elements matched. M=35 also passed with partial panels. CSR-only boundaries include M=1 and M=512/top-7/256 experts with both random and collapsed routing.
- Legacy M=128/256/512 oracle, env switches, C++17 syntax on all three modified host TUs, `git diff --check`, and `git apply --check` passed. Fresh original and patched legacy grouped builds were byte-identical (`legacy_hashes.log`); their `.text` also matched the checkout's prebuilt legacy object. Privacy audit passed on the staged files and original repo including history (`privacy_repo.log`).

## Remaining silicon checks

CPU emulation checks algorithmic equality, not GPU instruction rounding, synchronization, rank-local router equality or end-to-end generated tokens. No linked engine run, counters or timing. Validate across ranks against the kill switch, including exact token parity and per-kernel timings. In particular, a 1,024-thread GU group at 61 VGPR allows only one group per CU; short buckets leave panels inactive, and surplus grid units return early. Actual time depends on expert occupancy, slab barriers, down traffic and queue slicing. The requested 103 ms saving is not established by the gate or by the CPU tests.
