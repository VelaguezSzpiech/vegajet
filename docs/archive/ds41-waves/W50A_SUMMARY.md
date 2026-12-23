# W50A — DS41 verify macro fusion (offline, opt-in only)

**Missed the ≤480 / stretch ≤420 packet target.** The reference M6 trace falls from 801 to 598 (−203, 25.3%). Promoted M6 falls from 895 to 652 (−243, 27.2%). Promoted M12 falls from 824 to 664 (−160, 19.4%). These are host-captured launch counts, not a speedup. No GPU was accessed. Leave `VJ_DS41_VERIFY_MACRO_FUSE` unset (default off) pending silicon parity and timing.

## Exact packet histograms

One TP3 rank, 40 layers, ctx 2048, position 106, no selector. Counts include the three tail packets. All ranks submitted one chunk with the same count. The reference has SOL V2 and sharded Engram disabled, unlike the promoted configuration. The two baselines are not interchangeable.

| M | Reference off → on | Promoted off → on |
|---:|---:|---:|
| 2 | 766 → 598 | 852 → 644 |
| 3 | 777 → 598 | 865 → 646 |
| 4 | 785 → 598 | 875 → 648 |
| 5 | 793 → 598 | 885 → 650 |
| 6 | 801 → 598 | 895 → 652 |
| 7 | — | 814 → 654 |
| 8 | — | 816 → 656 |
| 9 | — | 818 → 658 |
| 10 | — | 820 → 660 |
| 11 | — | 822 → 662 |
| 12 | — | 824 → 664 |

| Packets per layer × frequency | Off | On |
|---|---|---|
| Reference M6 | 17×31, 22×4, 24×1, 29×1, 41×2, 48×1 | 13×31, 15×1, 18×4, 25×1, 26×2, 28×1 |
| Promoted M6 | 19×31, 24×4, 31×1, 33×1, 43×2, 57×1 | 14×31, 19×4, 23×1, 26×1, 27×2, 36×1 |
| Promoted M12 | 18×31, 23×4, 30×1, 31×2, 33×1, 46×1 | 14×31, 19×4, 26×1, 27×2, 29×1, 42×1 |

M12 crossing the ring cut or long: **864 → 704** (+40 split producers). Fused M6 long: **638 reference / 692 promoted**. Narrow selector replay keeps separate GU prep (+40). See [DIAGNOSIS_W50A.md](DIAGNOSIS_W50A.md) for the packet ledger, layer IDs, reproduction and the remaining gap.

## What the switch changes

- `core/vm_engine.cpp` and `core/ds41_verify_macro.hpp` bind the objects only on opt-in, match adjacent descriptors, retain AQL ordering and distinguish selector and fusion states in replay keys. Narrow windows also use batched Engram and ordered pool undo. A smaller selector key cache keeps M≤4 below 12 KiB.
- Qb owns complete 32-column tiles and rotates pairs after the same octet reduction. Independent WGs snapshot and publish KV or rotate side rows. Short attention and split reduction emit WoA Q8 blocks after BF16 rounding, including adjacent zero heads.
- The one-pass BF16 router distributes GU packing over its 34 WGs. The last arrival selects routes and writes the schedule without polling other WGs. The following dispatch fence protects GU consumers. No 64-bit ballot truncation for 72 routes.
- **Dense experiment rejected.** Per-output-WG quantization removed 42 packets, not 80–120. The coordinator's updated experiment log reports 0.30–0.72× baseline speed for those three kernels versus 1.03–1.34× for the five retained comparisons. These are external Card-0 results, not this worker's measurements. The engine retains once-per-input V5 quantization. The redundant kernels are benchmark-only.
- Down V5 keeps the GEMV fence; the next 40-tile system collective adds the seven FP32 planes in order before FP16 wire conversion. No new grid wait or extra flag ring.

## Offline gfx906 evidence

TheRock 7.12, `--offload-arch=gfx906`, seven HSACOs. Strict gate with `--max-vgpr 48 --max-lds 12288 --kernarg-map ops/kernels/vj_ds41_verify_macro.abi` and the CMake object gates passed. `llvm-readelf` reports zero private bytes, SGPR and VGPR spills on all nine kernels. No `s_bfe_i64`, flat loads or LDS-direct loads. AR disassembly retains `glc slc` stores/loads and `buffer_wbinvl1_vol`.

| `vj_verify_macro_` suffix | VGPR | SGPR | LDS B | Text B | Args B |
|---|---:|---:|---:|---:|---:|
| ar | 32 | 48 | 136 | 2484 | 128 |
| attn | 42 | 55 | 11380 | 5992 | 192 |
| chain | 38 | 57 | 4992 | 9128 | 272 |
| w4a4 | 35 | 48 | 3456 | 3196 | 104 |
| q8 | 39 | 48 | 3456 | 3904 | 104 |
| w4a8 | 41 | 48 | 3456 | 4184 | 104 |
| reduce | 30 | 72 | 20 | 4616 | 208 |
| router | 48 | 74 | 2352 | 19976 | 112 |
| select | 27 | 66 | 11296 | 10008 | 104 |

The separate diagnostic `--audit` reports clean terminal drains and zero hazards, **not** a clean performance screen: low x4 loads per wait on attn (0.22), chain (0.20), W4A4 (0.67), Q8 (1.00), W4A8 (0.67) and router (0.78). Check 12-wide accumulation on small windows against the original narrow paths in live replay.

## Verification and handoff

- Focused `vj_judge.py --tier 2` passed **15/15**, including both real-pack mock captures (no skips). `bash tools/privacy_audit.sh` passed. The host captures were checked against both tables and the dispatch ledger.
- CPU stage replay for every M=2…12 compares dense, top-6 IDs/weights and grouping, both GU images, Q rotation, BF16→WoA packing, ordered down and FP16 wire bytes. One-bit corruption controls reject altered outputs. Pack capture checks epoch mirrors, reuse, short/long positions, snapshots and selector fallback. This does not prove device or end-to-end token parity.
- Local evidence under excluded `build_w50a/`: `capture-{0,1}.log`, `judge-retained.log`, `strict-final.log`, `audit-final.log`, `hsaco.sha256`, `isa/hsaco/*.hsaco.{isa,meta}` and `bench-retained.log`.
- **Built, not run:** `build_w50a/isa/vj_bench_verify_macro_fuse [hsaco-directory]`. Coordinator only, serialized queue, Card 0. Eight comparisons × M=2,4,6,12 × two arms, 31.25 ms minimum HIP event time per arm (~2 s timed, excluding setup/reset/readback). Rotates >32 MiB of weights or planes, compares bytes before and after timing, and returns 1 for correctness/API failure or 2 if not every retained candidate won. The three dense controls have separate timing verdicts and still require parity. AR uses local flag loopback, not a PCIe measurement. Compare full TP3 logits/tokens, rollback, warm replay and wall time before considering promotion.
