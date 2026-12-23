# W49A — DS4.1 wide verify packet audit

**Offline, TP3, 40 layers, ctx 2048, position 106:** M12 fell from **2,198 dispatches in two chunks to 824 in one** (−1,374, or 62.5%). Long attention uses **864 in one**. No device access, silicon parity result, or throughput measurement. The reduction is in emitted dispatches, not a prediction of GPU time.

## Accounting for all 1,397 extra dispatches

`tests/test_ds41_verify_m12_packets_cpu.cpp` runs pack lowering and the real `VmEngine::prefill_chunk` verify expansion with a capturing `MockBackend`. It prints the source tag/symbol counts and emitted per-symbol histograms. No weight upload: the fixture reads all 40 gate matrices, checks every FP32 low halfword is zero, then sets the lossless BF16 format that the uploader would select. The parent core (`717c849`) reproduced the 2,198 count and failed the new packet bound as expected.

The 801 reference is reproducible with `VJ_DS41_VERIFY_SOL_V2=0 VJ_DS41_SHARD_ENGRAM_KV=0`. With both enabled the same M6 window is **895**, before and after this change. The 94-packet difference is 42 dense quantizations, 40 down combines and 12 gathers, not a width regression. Counts below are per rank; pairs show separate emitted ops.

| Operation | M6 reference | M6 current | M12 parent | M12 W49A | Parent M12 − reference M6 |
|---|---:|---:|---:|---:|---:|
| Router logits + Top-6 (now one pass) | 40+40 | 40+40 | 480+480 | 40 | +880 |
| CSA FP4 row | 16 | 16 | 192 | 16 | +176 |
| Index score | 8 | 8 | 96 | 8 | +88 |
| Index select | 8 | 8 | 96 | 8 | +88 |
| Pool (M6: scalar + batched) | 18+1 | 18+1 | 48 | 4 | +29 |
| Pool undo `kfd_memcpy_u32` | 18 | 18 | 36 | 0 | +18 |
| Engram local update | 12 | 12 | 24 | 2 | +12 |
| Engram KV gather | 0 | 12 | 24 | 24 | +24 |
| Dense Q8 / W4A4 / W4A8 / dual | 20/88/1/40 | 20/88/41/0 | 20/88/41/0 | 20/88/41/0 | 0 |
| Dense quant | 0 | 42 | 42 | 42 | +42 |
| Down + combine | 40+0 | 40+40 | 40+40 | 40+40 | +40 |
| GU prep + compact | 40+40 | 40+40 | 40+40 | 40+40 | 0 |
| WoA prep + projection | 40+40 | 40+40 | 40+40 | 40+40 | 0 |
| HC pre + collapse | 40+40 | 40+40 | 40+40 | 40+40 | 0 |
| Initial HC pre | 1 | 1 | 1 | 1 | 0 |
| AR post | 80 | 80 | 80 | 80 | 0 |
| RoPE ring + short CSA attention | 40+40 | 40+40 | 40+40 | 40+40 | 0 |
| Micro RMS + aux | 44+4 | 44+4 | 44+4 | 44+4 | 0 |
| Head prep + batch | 1+1 | 1+1 | 1+1 | 1+1 | 0 |
| **Total** | **801** | **895** | **2,198** | **824** | **+1,397** |

## Changes and limits

- **Router −920.** The wide one-pass recognizer expected a 64-byte batched descriptor for a 48-byte scalar producer. Accept the scalar producer for M7–12 and use the existing BF16 Wave64 one-pass reduction with all six routes. Keep all-rank agreement, stride/format checks, scalar fallback and narrow dispatch choice.
- **Indexer −396, undo −36.** Remove both width-six guards. Separate `vj_ds41_verify_idx_m12.hsaco` symbols cover FP4, score, select and pool. The stateful pool workgroup snapshots the live slot immediately before each overwrite, including repeated wraps, rather than pre-saving the window. Ratio one stays token-parallel. The wide selector caches 3,072 keys and uses its exact uncached path above that. The narrow object is byte-identical to the parent.
- **Engram −22.** Bind contiguous HC/KV rows to the existing native local token grid. Leave each BAR0 gather ordered with its own epoch. These were scalar even at M6. Dense/trunk (including index projections and compression GEMVs), micro RMS/aux, RoPE, HC, GU, down, WoA and head were already promoted; none needed new arithmetic.
- **Templates.** The enabled host LRU already holds 64 entries. Fold the 128-slot cut mask only for the wide long full table, checking native long RoPE and split-KV emission on all ranks before caching it. Keep short attention and per-run keys separate. First short and first long windows still build. CPU MRI for M12 at 106→107 and 118→130 showed 123 builds on each first use and **123 hits, 0 builds** on each warm use. Replaying 130 from 118 matched a cold rebuild at 130 byte-for-byte for kernargs and BAR0 epochs. All 12 width/regime tables hit again after interleaving.

| M | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Short | 814 | 816 | 818 | 820 | 822 | 824 |
| Long / crossing | 854 | 856 | 858 | 860 | 862 | 864 |

One chunk per rank in each case. `mock_reuse=1` requires the same chunk key and equality of the complete `AqlPrebakedDispatch` signature on consecutive warm submissions, not just equal counts. A changed attention shape needs a new signature. This checks eligibility, **not** KFD cache residency or live reuse. The fixture has no external async Engram staging cuts.

## Verification

- Excluded `build_w49a`, Release CPU, `MAKEFLAGS=-j2`. Run `VJ_DS41_VERIFY_MRI=1 build_w49a/test_ds41_verify_m12_packets_cpu "$VJ_DS41_PACK"` for the capture, `--math` instead of the pack for scalar replay. CPU row comparisons cover M7–12 logits, tied Top-6 IDs/weights and corruption control, Engram updates, pooled values, undo and rollback, FP4, scores, masks and selection across the key-cache limit. The packet mock does not execute GPU arithmetic or generate model tokens.
- Parent/candidate narrow comparison: M2–6 × two configurations × positions 106, 107, 130−M and 130 × three ranks. All 101,952 serialized dispatch records matched after substituting symbol names for mock kernel handles. At 106 counts were 766/777/785/793/801 (reference) and 852/865/875/885/895 (current). M1 is outside the changed batching path.
- Tier 2 passed 10/10 focused CTests: M12 CPU, rows and packets, micro, attention, HC/indexer, AR post, router one-pass, both 40-layer fit cases. `bash tools/privacy_audit.sh` passed. Additional CPU checks: verify vs M1, template cache, prebaked 272 B and padded router. M12 arena use **28.284 / 28.470 / 28.270 GiB** by rank, or **29.157 / 29.340 / 29.141 GiB** with DSpark at ctx 2048, below 30.2 GiB.
- Offline gfx906: separate strict gate (`--max-vgpr 48 --max-lds 16099 --kernarg-map ops/kernels/vj_ds41_verify_m12.abi`) and `--audit --require-audit-pass` passed for the new object. Pool, score, FP4 and select respectively use **23/22/13/27 VGPR**, **16/128/0/15,392 B LDS**, and **2,848/1,272/3,200/10,008 B code**. Whole `.text` 17,688 B. Explicit by-value args start at zero (112/104/104/104 B); hidden args, where present, follow them. No private bytes, SGPR/VGPR spills, LDS-direct dword loads or `s_bfe_i64`.
- Existing, unmodified wide router (45 VGPR, 4 B LDS) and Engram (18 VGPR, 48 B LDS max) pass the hard resource limits. Their diagnostic audits still flag low x4/wait (router) and terminal drains (Engram). The unchanged legacy selector uses 19,488 B LDS; it is not dispatched for wide windows.

Local evidence in `build_w49a/`: `parent.log`, `packets-final.log`, `mri-final.log`, `narrow.log`, `judge-final.log`, `privacy.log`, `regression.log`, `fit.log`, `fit-dspark.log`, `gates2.log`, `gates-final.log`, `strict.log`. Live 513-byte parity, actual warm AQL reuse and timing remain coordinator checks.
