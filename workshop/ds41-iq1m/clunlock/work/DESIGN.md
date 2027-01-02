# Routed expert budget (rank-local, 6 resident slots per input)

DERIVED from `lut/types` on the five GGUF headers: GU/Down layer counts 41/41:4, 41/19:19, 41/16:1, 19/19:6, 19/16:1, 19/17:3, 19/29:4, 17/19:1, 17/17:1. Only 6 layers are entirely IQ1_S; a useful fusion must cover the 19 Q1_0 → IQ1_S layers too. The default dispatcher leaves layer 9 (19/16) on the file-compatible M1 pair (planar M1 when loaded planar). No table acceleration for GU there.

## What the target buys

At 840 GB/s a 768-wide rank shard, six resident experts, 5120 hidden, costs 9.216 MB for IQ1_S GU and 4.608 MB Down (11.0+5.5 us); Q1_0 GU 6.636 MB (7.9 us). With 22 unique experts across six rows the IQ1_S numbers become 33.792 and 16.896 MB, 40.2+20.1 us, **if** every unique weight is fetched only once. With 36 separate reads the GU floor alone is 65.8 us, above the 62.5 us/layer average budget for all formats. Rank-0 cuts of 1024 instead of 768 multiply that expert's bytes by 4/3. No RAM wait credit here.

One row requires 18.75 us GU, 16.25 Down. Six rows require 62.5 and 57.5. At 60 CUs × 1725 MHz × 64 lanes / 1.07 cycles per vector instruction, these permit 2.46 and 4.27 vector instructions per used weight for one row, 1.37 and 2.50 for six, before launch time. IQ1_S tables consume 1 random LDS read per 8 weights (4.1 wave cycles), not 8 per-weight decodes. They also cost 2048×8 mix instructions per table: 40 groups × 16 tables × 16384 = 10.49M lane FMAs for one-row GU; 36 groups × 16 × 16384 = 9.44M Down. Tiling to 120 and 72 groups trades redundant work for fewer idle CUs. Compare 40 vs 120 and 36 vs 72 on the same weights, not against a different FP32 tree.

## Structural path, not a measured result

1. Distribute output rows, keep the same column partitions and arithmetic. Use resident and cold CPU address checks; compare whole activation and Down output bit patterns. The extra table work may dominate.
2. Four launches → three for the 25 eligible layer pairs: GU parts, Down consuming clamped GU directly, then ordered Down sum. Each group consumes exactly one activation block; the 20 parts use either 4×5 (Q1) or 5×4 (IQ1_S) reductions. Never reuse live GU scratch as Down output. If successful, the next boundary is to consume ordered Down parts at the existing push instead of materializing a local vector. This needs the same add-to-output semantics for hot/cold phases. A global spin between GU and Down in a single ordinary kernel is unsafe; table reuse and column ownership differ across the two products.
3. To reach the targets with two launches at an estimated 4.7 us each, only 14.05 + 11.55 us remain per layer at one row. Six rows need 57.8 + 52.8. For six rows, schedule repeated weight blocks adjacent in execution order while writing to the original slots; do not change the order of sums. A speed claim still needs a measured critical path at both positions, including RAM slots. No result here demonstrates these budgets.
