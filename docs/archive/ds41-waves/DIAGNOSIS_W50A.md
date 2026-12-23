# W50A — what the verify packets actually do

Offline trace of `VmEngine::prefill_chunk` on the 40-layer TP3 verify fixture, ctx 2048, first position 106. Counts are per rank, not summed across cards. Each layer ends at the FFN `write_out` collective; the last three packets are HC pre, head prep and head. No external async staging cuts. Baseline `2fbd6f2` includes W49A.

## Exact layer histogram (gate off → on)

| Zero-based layers | Count | M6 reference | M6 promoted | M12 promoted |
|---|---:|---:|---:|---:|
| 0, 3–7, 9–13, 15–19, 21–23, 25–27, 29–31, 33–35, 37–39 | 31 | 17 → 13 | 19 → 14 | 18 → 14 |
| 1 | 1 | 24 → 15 | 33 → 23 | 33 → 29 |
| 2, 8 | 2 | 41 → 26 | 43 → 27 | 31 → 27 |
| 14 | 1 | 48 → 28 | 57 → 36 | 46 → 42 |
| 20 | 1 | 29 → 25 | 31 → 26 | 30 → 26 |
| 24, 28, 32, 36 | 4 | 22 → 18 | 24 → 19 | 23 → 19 |
| Non-layer tail | 1 | 3 → 3 | 3 → 3 | 3 → 3 |
| **Total** | | **801 → 598** | **895 → 652** | **824 → 664** |

For M12 long or crossing position 128, add one split-KV partial dispatch to **each layer** on both sides: **864 → 704**. The reducer, not the partial producer, packs WoA. The 801 baseline disables `VJ_DS41_VERIFY_SOL_V2` and `VJ_DS41_SHARD_ENGRAM_KV`. It has **no** standalone dense quantizations or down combines. The promoted case enables both. The same 40 QKV projections are dual, not two packets each.

## Dispatch ledger

Numbers in each cell are aggregate launches at 106. The 40 Qb projections are counted in their own row, not again in dense. The 40 WoB projections and two Engram projections are the only V5 dense consumers requiring separate quantization in this window.

| Group | M6 reference | M6 promoted | M12 promoted |
|---|---:|---:|---:|
| HC pre + FFN mix/collapse | 80 → 80 | 80 → 80 | 80 → 80 |
| Dual projection + other dense excluding Qb | 109 → 109 | 109 → 109 | 109 → 109 |
| Dense quant prep | 0 → 0 | 42 → 42 | 42 → 42 |
| Micro RMS + aux | 48 → 48 | 48 → 48 | 48 → 48 |
| Qb + RoPE/ring | 80 → 40 | 80 → 40 | 80 → 40 |
| Short CSA + WoA prep + WoA | 120 → 80 | 120 → 80 | 120 → 80 |
| Attention AR + post | 40 → 40 | 40 → 40 | 40 → 40 |
| Router including selection + GU prep | 120 → 40 | 120 → 40 | 80 → 40 |
| Compact GU + down GEMV | 80 → 80 | 80 → 80 | 80 → 80 |
| Combine + FFN AR/post | 40 → 40 | 80 → 40 | 80 → 40 |
| Pool + undo copies | 37 → 4 | 37 → 4 | 4 → 4 |
| FP4 + score + select | 32 → 32 | 32 → 32 | 32 → 32 |
| Local Engram + ordered gathers | 12 → 2 | 24 → 14 | 26 → 26 |
| Tail | 3 → 3 | 3 → 3 | 3 → 3 |

## Rejected dense fusion

The first implementation used 3,456 B of LDS to quantize each 256-column input tile independently in each 24-output-row GEMV workgroup. Mock totals fell to **610** promoted M6 and **622/662** M12. The coordinator's updated `PROVEN_MOVES_AND_DEAD_ENDS.md` reports only **0.30–0.72×** baseline speed for those three variants. This worker did not run that screen. The engine now keeps the 42 quantizations and does not load the redundant kernels. They remain benchmark controls only. WoB's input comes from WoA, not HC/RMS; its 32-element scale block currently spans four 8-row output WGs. Folding into the producer requires changing that ownership, not a local epilogue or a cross-WG wait.

## Why this stops above 480

The promoted common short path has 14 dispatches: HC pre → dual Q/KV → pair RMS → Qb/RoPE/KV → CSA/WoA pack → WoA → quant → WoB → attention AR/post → HC collapse → router/GU pack → compact GU → down → FFN AR/post. The proposed HC/RMS/rope sequence is not adjacent. RMS consumes the dual projection; the ring has to be globally visible to all attention heads; side branches may run between them. The 240-WG down grid distributes expert planes, **not** complete BAR0 tiles. The next AQL fence makes all seven planes available without spinning. Folding combine into AR removes a plane-zero write and reread, not the seven source planes or the P2P round trip.

M12 still has 104 non-common packets, including 24 ordered gathers. At unchanged side cost, even deleting four more packets per layer gives 504, not 480. Reaching 480 would require eliminating another 184 short or 224 long dispatches, not just tuning launch geometry. A separate experiment could assign complete 128-column tiles to 40 persistent WoB producers, then publish directly. That would change weight streaming and occupancy; measure before using it. No large-grid polling, fake packet accounting, or forced serial tail was used to hit a nominal budget.

## Reproduction

Build `test_ds41_verify_m12_packets_cpu` in the CPU tree. For each `gate` in `0 1`, run:

```sh
VJ_DS41_VERIFY_MACRO_FUSE=$gate VJ_DS41_PACKET_DETAIL=1 \
  build_w50a/test_ds41_verify_m12_packets_cpu "$VJ_DS41_PACK"
```

This invokes the real pack planner and host expansion against a recording backend. The test checks the router lossless-BF16 assumption, packet counts, positions and wrap snapshots, replayed epochs, one-chunk signatures and selector fallback. It does **not** execute device arithmetic. The historical and promoted setups exercise narrow and wide arenas under the gate. CPU arithmetic tests replay isolated stages, not model logits or generated text. Packet counts cannot establish a latency or throughput improvement.
