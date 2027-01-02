# Hy4.1 batched prefill: price and plan (lane prefill, 2026-12-24)
Script: work/tools/price.py (argument: Zipf exponent of expert popularity). DERIVED from the header and core/hy41_layout.hpp, except where marked.

## Work per token (G multiply-adds; one is 2 FLOP)
| Part | G MAC | on three cards |
|---|---|---|
| dense, split (gate, output, q_b, k_b, v_b, shared expert, layer 0) | 5.46 | 1/3 each |
| dense, repeated on every card (q_a, kv_a, routed_down, routed_up, indexer) | 0.62 | full on each |
| routed experts, 16 x 3 x 1536 x 1536 x 41 | 4.64 | 1/3 each |
| window attention, 30 layers x 64 heads x 512 | 1.07 | 1/3 each |
| sparse attention, 12 layers x 32 heads x 2048 | 0.86 | 1/3 each |
| router, HC | 0.08 | full on each |

COMMON.md's 1,760 tok/s counts weights only. With attention the FP32 ceiling at 1,725 MHz is **1,560 tok/s** from about 2,048 tokens on, and
**1,405** with the repeated matrices. The index scan comes on top: 4,096 MAC-halves per pool and layer, 0.4 GFLOP per token at 32k, 12.9 at 1M (more than half of everything else).

## Price per batch size, us per token on each card (Zipf 0.6; tiles of 1, 2, 4, 8, 16 tokens per expert below 256 rows, 4, 8, 16 from there)
| Batch | dense | repeated | experts (read time alone) | window | sparse | F32 | sum | tok/s at 100 % | at 85 % occupancy |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 297 | 102 | 691 (431) | 71 | 47 | 12 | 1221 | 819 | 696 |
| 64 | 297 | 102 | 586 (310) | 71 | 47 | 12 | 1116 | 896 | 762 |
| 128 | 297 | 102 | 475 (185) | 71 | 47 | 12 | 1005 | 995 | 846 |
| 256 | 297 | 102 | 406 (99) | 71 | 47 | 12 | 935 | 1069 | 909 |
| 512 | 297 | 102 | 348 (50) | 71 | 47 | 12 | 877 | 1140 | 969 |
| 1024 | 297 | 102 | 312 (25) | 71 | 47 | 12 | 842 | 1188 | 1010 |
| 2048 | 297 | 102 | 299 (12) | 71 | 47 | 12 | 828 | 1208 | 1026 |

Best batch: **512** (1024 gives 4 % more for twice the buffers). Popularity and the 85 % are ESTIMATES.
Bound by: dense, attention = compute. Experts = compute plus unpacking (1.9 VALU per IQ4_XS weight, 4 to 5 for the others, counted in the
compiled loops, shared by the tokens of a tile); below about 64 rows also by reading. Links: two exchanges of 3,072 sums per layer cost about 300 us
per token on the x8 card if every partial is pushed whole, 200 us as reduce-scatter plus all-gather. That is a third of the compute time, so the
exchange must run beside the next compute part (two half batches out of step), not between parts.
Engram: 4 layers x 16 rows x 54 B = 3.5 KB per token in 64 random reads of 4 KB; at 1,000 tok/s 64k reads per second (needs queue depth about 16 or more), not a limit if read one batch ahead.

## 32 rows (fallback)
696 tok/s ESTIMATE. Keeping several 32-row chunks and running their experts together brings the expert part to its price at the joined size:
eight chunks 297+102+406+71+47+12 = the 256 row line minus the wider products, about 900 tok/s. That is a batch of 256 in all but name, so it falls under the owner's step rule.

## Kernel idea
Activations come from SGPRs: x is stored [k][tokens], one s_load_dwordx16 gives 16 tokens of a column, and v_fmac_f32 takes them as the scalar operand.
All 64 lanes of a wave hold different rows, each weight is unpacked once and used for 16 or 32 tokens. The output [row][tokens] is the x of the next product.

## Owner's decision, not adopted
FP16 packed activations: up to 2x on the FMAs (v_pk_fma), int8 dot products (v_dot4) up to 4x on Q8_0 parts; unpacking does not shrink. Both change results.
