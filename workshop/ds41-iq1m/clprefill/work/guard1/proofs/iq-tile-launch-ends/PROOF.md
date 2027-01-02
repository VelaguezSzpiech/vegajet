# Fewer launch ends in the prompt tile
Launches of one queue never overlap on the MI50. Every launch has a fixed part, the time of one round of groups, whatever its size.
Fit T = a + b n over the traced launches: 428 ms of fixed parts per card in a 1,200-token prompt (work/scr/launch-ends.log).
1. mix_gu: gate and up of a wave of routed experts, with 16, 8, 4, 2 and 1 rows per job, in one launch. The kernel holds the five product
   sections and picks one by the job number; large jobs first, so the small ones fill the end.
2. one_push: the output product of a strip goes to up to three owners. One launch, the destination follows from the token block.
   No claim: the simulator saves 50 of 2,666 us; the fit over the traced launches says up to 37 ms per prompt. The attention phase will show it.
3. bf_eight: narrow BF16 products (64 to 512 rows) take 8 tokens per group. With 16 they do not fill the card once.
Same values: all use the unchanged product section (vj_ds41_iq1m_tile_product.hpp); a token's sum has the same order for every group size.
The old modules are byte-identical after moving that section into its own file.
Bit-equal on real weights in the simulator: work/mix/same33.log. Addresses and arguments: work/scr/ends-bounds33.log, mode 5.
Off by default. Refuted: any difference, or less than 1 percent of the prompt.
Claimed 124.8 ms per prompt: 72 Q1_0 and 42 IQ1_S waves of big and middle size and 40 router products. The 4 IQ2_XS waves carry no claim.
The big waves (161/37/19/17/21 jobs, real weights) ran in work/simc, simulator 8a40d2d72d96 with its trace stored compactly (rows of plain instructions
as one event), because the full trace needs more than 6 GB. Check: on the middle Q1_0 wave both give the same time to the last digit for all six launches
(mix/sim-q1_0-mid.json, mix/sim-q1_0-midc.json).
A layer runs up to three waves per card, so 48 big Q1_0 waves on 40 layers are entered as two parts of 24 (the gate counts a block once per layer).
Run last32 stopped in the address check before any measurement: two numbers of vj_ds41_tile_hcout (256 rows, 20 iterations) read together looked like an
address of card 0. Reproduced on the CPU in tests/test_iq_tile_bounds.cpp, cured with typed argument rows (e3a8b1e9), then compared again: same33.log, ends-bounds33.log.
