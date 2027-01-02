# Whole DFly2.1 draft step trace: plain vs split attention vs split + eight-wave products

No raw target-step credit. No GPU whole draft-step number existed before this job: T3/T8 estimated about
11 ms per step from per-kernel probes (products 3.0 ms from mm1.log, attention 5 x 0.337 ms at 263 and
5 x 0.951 ms at 2048 positions from mm3-attn1.log, shared head untimed).

The new program `tools/hy41_draft_block.cpp` runs one complete draft block of seven rows on the three
cards through KFD: real draft weights (streamed piecewise from the Hub safetensors), the target's output
matrix (BF16) and token_embd (Q8_0) from part 1, the tiled FP16 sparse cache rows of layers 25,29,33,37,41,
and the new collectives `vj_hy41_draft_ar` (card-order sum through 16-byte uncached cells), `vj_hy41_draft_pick`
(cross-card best, ties to lower id) and `vj_hy41_draft_embed` (Q8_0 row). Arms run in one process with the
weights loaded once and alternate every step:

- plain: vj_hy41_draft_mm7 products, vj_hy41_draft_attn7 attention, vj_hy41_draft_shared2 head.
- split: vj_hy41_draft_q/score/softmax/sum/value attention (measured 3.2x faster than attn7 at 2048 in
  mm4-attn2.log), plain products and shared2.
- split+mm8: vj_hy41_draft_mm7w (eight waves, 512 threads, one eighth of the columns per wave, LDS partial
  tree) replacing mm7; same columns read once, 64 VGPR, 14336 B LDS, 0 scratch.

Forecast: opening of 1161 us from the measured split-attention probe saving at 263 positions; products
unchanged as a forecast. Refuted if split saves under 1161 us, or any token differs from the CPU reference
computed in `work/cases/*.dfref`, or hidden relL2 > 2e-5, confidence max difference > 5e-5, or the three
cards disagree. Cases: short anchor at position 1 from the golden English prompt (result_norm at 0, cache
row at 0, greedy bonus argmax[0]=273, 2 pools) and long at position 2048 with a deterministic synthetic
cache of 2048 rows (514 pools, full sparse attention size). Reference: tools/hy41_dfly_ref.py with the
kernel's FP16 cache storage (history and own rows rounded to FP16), built by tools/hy41_draft_inputs.py.

CPU proof: `draft/work/gpu-cpu.log` (new collectives/embed exact vs double and guard pages, all draft
kernels vs double, real-weight block replay, 42-layer CPU block lists). The legacy plain attn7 object has
75 VGPR, 0 scratch and 64848 B LDS (one workgroup per CU, so 75 vs 64 VGPR changes no occupancy); its
strict-gate waiver is in ops/kernels/hsaco_gates.txt. mm7w has 64 VGPR, 0 scratch.


## Run whole1 (01:02) failed before timing
The first card run crashed the PC: card 0 finished the 146 launches, cards 1 and 2 faulted at 0x0 and
0x10517cd000. The cause was card 0's op list being sent to all three cards (fault address inside card 0's
scratch); fixed in core/hy41_draft_check.hpp with a per-card launch list and a host address check before
every launch, proven on the CPU in draft/work/addrcheck.log (see NOTES.md READY-CARDS). No timing was
obtained; the forecast test is unchanged and the next job (whole2) runs this proof after the cards reopen.
