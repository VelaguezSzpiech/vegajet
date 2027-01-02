# Where the time really is (03:20, real weights, core trace1; table synth/work/blocks/trace1.txt)
Stamp overhead removed. floor = bytes this card reads / 881 GB/s. MEASURED us per token, DERIVED floors. Trace1 is before q8s, units and iq2.

| rank | block | step | floor | above floor | owner |
|---|---|---|---|---|---|
| 1 | MIDDLE OF ATTENTION: query_norm, q_b, k_b, attend, values, index_store (222 launches) | 1821 | 501 | 1320 | attn, kernels from q8 |
| 2 | sites (80 launches; warm alone 767) | 1431 | 36 | 1395 | ffn |
| 3 | experts, both products | 2062 | 776 | 1286 | balance |
| 4 | ffn_in (alone just as slow, so it is the kernel itself) | 1182 | 547 | 635 | ffn after the sites |
| 5 | q_a+kv_a+gate(+index_k) and out: large matrices, near their probe | 2191 | 1796 | 395 | q8 |
| 6 | ffn_out | 475 | 318 | 157 | ffn |

- One format alone: IQ3_XXS down takes 44 us in layers 1 to 7 against 17 us elsewhere, gate/up 52 us in layers 16 to 18 against 30. Packed kernels measured 15.6 to 16.9 and 27.7. Arm +units+iq2 brings them in: MEASURED real13speed 9835 -> 9491 us.
- 574 launches x 1.6 us = 918 us are launches alone. Independent ones share a launch; dependent ones do not.
- LIMIT: the sum of all floors is 4288 us = 233 tok/s, because router, routed_down, routed_up, q_a and kv_a are read completely on every card. With every matrix split evenly it would be 3560 us. 4.00 ms therefore needs split reads whose exchange costs less than the reading saved. Router + routed_down: 5.4 MB less per card = 6.2 us per layer, against one more exchange of 2.7 to 4.8 us and its launch.
- NEW 03:25, lane split: with q_a, kv_a, router, routed_down and routed_up split over the cards the floor falls to 3713 us = 269 tok/s (DERIVED, split/work/DESIGN.md).
