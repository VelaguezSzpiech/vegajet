# Whole draft step, four arms: plain / split / split+mm8 / split+mm8+attn2

No raw target credit. The whole-step trace of commit 3a3e8c2c (whole1) crashed the PC before timing; its
cause and the address-check fix are in `draft/work/NOTES.md` READY-CARDS. First card job is `whole2`
(one plain step, status words, -m fix, --once); the timing job `whole3` uses this proof once that passes.

Arms in one load (real draft weights, target output BF16 and token_embd Q8_0, tiled FP16 sparse cache):
- plain: mm7 products, attn7 attention, shared2 head.
- split: same products, split attention q/score/softmax/sum/value (probe 3.2x faster at 2048).
- split+mm8: eight-wave mm7w products (512 threads, 64 VGPR, 14336 B LDS, 0 scratch) + split attention.
- split+mm8+attn2: mm8 + score2 (head q staged in LDS 16128 B per 32-pool group, cuts 90 MB of q rereads;
  same dot and shuffle order as score) and sum2 (all 7 queries share each cache latent value, cuts 161.5 MB
  logical L2 traffic 7x; 27 VGPR, 7168 B LDS, 0 scratch).

Forecast: 11000 us baseline (ESTIMATE from T3/T8 probes) -> 9839 us for the split saving already measured
at 263 positions (5 x 232.3 us); mm8 and attn2 are exploratory arms without a GPU forecast yet. Refuted if
the best split-family arm is not below 9839 us at position 2048, any arm's tokens differ from the CPU
reference, hidden relL2 > 2e-5, confidence differs by > 5e-5, or the cards disagree.

CPU proof: `draft/work/gpu-cpu.log`. New attention kernels on the CPU emulator: split2 attention relL2
1.55e-7..3.01e-7 vs double at positions ~263 and ~2041, all heads. Address check: every argument address
and every uploaded pool index for both cases x 4 arms x 3 cards x stamped/plain lists PASS (11712 launches,
43104 addresses; negative controls reject cross-card list, null, foreign-card pointer, pool index out of
capacity, null pool list), `draft/work/addrcheck.log`.
