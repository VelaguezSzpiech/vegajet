# W42A — raw M=1, TP=3, gfx906

**Offline candidates, default off.** The 40-layer Recipe D plan reaches **397 launches/token**. This is a dispatch count, not a timing result. No card, live benchmark, GPU parity or throughput measurement was used. The 620–700 GB/s and 100+ tok/s targets remain open. Going from 66 to 100 tok/s requires eliminating ~5.15 ms/token; 120 fewer packets alone would need to save ~43 µs each to account for all of that.

## What the flags change

- `VJ_DS41_RAW_650GBS=1`: W4 WO-A stages two BF16 vectors per lane into even/odd Q8 stripes, uses two rows per wave and issues four weight x4 loads before the first weight wait. WO-B stages FP32 into packed int4, shares each activation stripe across paired rows, and uses a bounded tail at 2048–4096 columns. Both keep the original per-lane K order and XOR reduction. No new weight format or offline repack.
- K7 GU groups gate/up reads across two K stripes, with vectorized Q8 staging, original permutation, bias, clamp and output coding. Down changes 60 × 512 V2 WGs into 180 × 512: three disjoint producers per 86-row tile, 60 tiles, 46-row last tile. All three arrive even when the last stripe is empty. The last arrival alone publishes the tile. The new local cost per layer/rank is 256 B for counters plus 20,480 B of FP32 scratch. Counters start zero, reset on last arrival and are included in sequence reset. The original slot combine, half wire, rank order and HC post remain in place.
- `VJ_DS41_RAW_MEGA_FUSE=1`: selects existing dual RMS V2, Router Super and attention-chain paths. Folds an adjacent scalar WO-B → HC boundary → BF16 136-row Top-6 router into a single 49-WG dispatch. WGs 0–39 project 128 rows into LDS and push their own tile; after H release, 48 mix workers and one collapse WG run. WGs 0–33 reuse four full waves each for router rows after the rank-local collapse epoch. The last router arrival selects six. Mix need not finish for routing, but the next dispatch still waits for the full packet. Projection descriptors live in a 128 B immutable device table; the per-token AR epoch stays in the direct argument and host/device mirror lists. With both switches, Mega owns WO-B, not the standalone WO-B symbol.
- Flags are suppressed for fast prefill, DSpark and configured verify. Eligibility comes from descriptors and scalar layer roles. No changes to promoted defaults.

## Evidence and limits

`vegajet bench <pack> --tp 3 --dry-run` on the real 40-layer pack with `VJ_DS41_ROUTER_SUPER=1 VJ_DS41_FUSE_QKV_RMS=1`:

| RAW_650GBS | RAW_MEGA_FUSE | launches/token |
|---:|---:|---:|
| 0 | 0 | 517 |
| 1 | 0 | 517 |
| 0 | 1 | 397 |
| 1 | 1 | 397 |

All four: 40/40 lowered, 17,244 weights mapped, zero missing/mismatched, generic fallbacks, bad descriptors or missing capabilities. Device-isolated CPU CLI traces showed no GPU device opens. `test_ds41_attn_chain_dryrun <pack> --raw-mega` independently checks 597 promoted → 517 → 397 and counts all 40 chains (−40) and all 40 triples (−80). `test_ds41_prefill_safety --raw-w42 <pack>` passed two real layers on a three-rank mock backend, checking symbols, grids, argument sizes, private scratch and AR metadata. This is a binding check, not execution of the fused kernel.

Built `vegajet` in `build/cpu-release` and `build/gpu-gfx906`; built the two raw benchmarks and HSACOs in `build/gpu-gfx906`. `tools/vj_judge.py --tier 0 --jobs 2` passed on 206 objects with zero disassembly findings, as did `bash tools/privacy_audit.sh`. Local evidence under `build/w42/`: `final.log`, `refresh.log`, `gates.log`, `judge.log`, `cmd*.log`, `cmd*.trace`, `bind.log`, `*.final.isa`, `SHA256SUMS`.

**CPU verification:** 42 targeted CTests passed (20 dispatch/codec/fusion/TP tests, 22 verify regressions; not a full repository run). WO-A checked signed dots, Q8 sums and the reduction; WO-B compared FP32 bytes at five widths against the existing emulator with an intentional corruption control. K7 checked Q8 codes/scales/sums, FP16 wire bytes and all six producer orders over two simulated epochs. Separately, synthetic prefill safety passed its failure controls and 21-token batch-vs-serial comparison with zero error; this protects the existing path, not on-device raw parity. Logs: `build/w42/{cpu-focus,verify,extra,prefill}.log`.

### Static ISA

TheRock 7.12 gfx906. Columns: explicit host argument bytes, VGPR/SGPR, LDS bytes, symbol code bytes, MUL32 and whole-symbol x4/wait. The last column is diagnostic, not measured bandwidth.

| kernel | args | V/S | LDS | code | MUL32 | x4/wait |
|---|---:|---:|---:|---:|---:|---:|
| raw_woa | 48 | 34/20 | 5120 | 2900 | 0 | 2.00 |
| raw_wob | 64 | 30/26 | 2560 | 2380 | 0 | 1.83 |
| raw_gu | 112 | 40/44 | 7808 | 5680 | 2 | 1.86 |
| raw_down | 256 | 40/62 | 13304 | 5268 | 2 | 0.29 |
| raw_down_compute | 256 | 40/58 | 13296 | 2968 | 2 | 0.70 |
| raw_mega | 272 | 37/58 | 20856 | 16252 | 3 | 0.38 |

The strict gate, manifest, ABI maps and ISA scan pass. No private or SGPR spills, flat instructions, BFE64, LDS-direct dword loads or load-use hazards; all terminal drains OK. Whole `.text` bytes: strip 5,452; K7 14,228; Mega 16,252. Hidden block-count X is at +48 for WO-A (304 B segment) and +272 for Mega (528 B segment); the other four have no hidden block-count X and their ELF segment matches the explicit size.

`--audit` flags **low x4/wait on all six**; this is not an advisory-clean result. Comparable baseline ratios: WO-A V2 1.14, trunk B 1.58, K7 fused GU 0.29, Down 0.13. V2 Down is 0.37: the new scheme trades extra scratch traffic and waits for more grid parallelism. Mega has only 40 projection WGs and substantial LDS use. Its serial projection loop, peer skew, bounded collapse wait and narrower router load schedule could cost more than the packets saved. See `DIAGNOSIS.md` for rejected spilling variants.

### BAR0 review

Both publishers reuse `vj_bar0_direct_push.hiph`: every writer drains, then a WG barrier, leader VM drain and `__threadfence_system()` before release flags. Bounded `glc slc` polling, acquire invalidate and WG barrier precede consumption. Disassembly byte addresses in this build (hex):

| symbol | payload drain / barrier | leader drain / invalidate | flag store | poll | success invalidate | first RX |
|---|---|---|---|---|---|---|
| raw_down | 4bf4 / 4bfc | 4c20 / 4c2c | 4c9c | 4dc0 | 5188 → 4ec4 | 4f90 |
| raw_mega | 23fc / 2404 | 2414 / 2418 | 2484 | 25f8 | 5770 → 2724 | 27c4 |

These are static ordering checks only. The acquire blocks branch back to the common path. No speculative peer reads, raw assembly loads or hand-scheduled VM waits were added.

## Coordinator qualification

Under the rig policy and queue only, use the built `vj_bench_raw_trunk_woa <hsaco-dir>` and `vj_bench_raw_k7 <hsaco-dir>` with `VJ_DS41_RAW_650GBS=1` on leased logical card 0. Each compares baseline vs candidate in one invocation, rejects unequal outputs, and reports time, useful weight GB/s and speedup. WO replay uses repeated synthetic images (cache-sensitive); K7 uses 40 different images. Down is compute-only on one card: it excludes scratch election, peer exchange and HC. At 650 GB/s the four weight streams alone would take ~3.29–3.62 ms/token for 3–4 local 1024-row groups and intermediate width 768. This byte model excludes cache effects, communication and overlap.

Before promotion compare each flag independently and together against the 517-launch control with verify, DSpark and fast prefill off. Require exact token IDs on the same prose/chat prompts, including repeated decode and reset; check status, timeouts, counter reuse, faults and RAS on TP3. Measure unprofiled wall time and then per-site changes. Do not infer token parity or a win from the dry plan, ISA, or mock tests.
