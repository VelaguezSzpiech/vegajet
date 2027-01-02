# Whole draft step: 64-byte line exchange (15 values + check over all 60 bytes + tag)

Old exchange: one 16-byte cell holds 3 floats + `cell_check(a,b,c,tag)`; the 21504-float partials
for each layer's output/mlp sums take 7168 cells (114,688 B per peer per source), 28 workgroups per
launch. `ar` cost MEASURED whole10 (short pos1) 496.8 us for 13 launches (10 big sums + 3 tail low
sums), local card0 COST; pick 75.4 us (3 launches).

New line format = split lane's `core/hy41_line.hpp` arithmetic (copied into `core/hy41_draft_gpu.hpp`
as `draft_line_*` with identical constants): `DraftLine` = 15 float words + one check word in 64 B
(`line_part` per 16 B quarter, XOR of 4 quarters ^ `tag * 0x9E3779B1`). Four lanes of a wave own the
four quarters of one line; sender builds its own line in-register, computes the check via quad XOR
(two `__shfl_xor`), and stores 16 B per quarter (4 lanes -> one 64 B line). Receiver loads its quarter
from both peers and validates `line_valid` (quad XOR over all four quarters; any mix of old/new or
another tag fails with chance 2^-32 per look); the whole 64-lane wave spins with `wave_and` so every
quad stays in shuffle lockstep and the 0.2 s timeout (5,000,000 ticks at 25 MHz) exits the whole wave.
Sum order is unchanged card order `(0+1)+2`; 21504 floats = 1434 lines, 23 workgroups of 256 threads
(4 lanes/line = 64 lines/block); pick uses one line (word0 value bits, word1 id).

Gate: `vj_hy41_draft_ar` VGPR31 SGPR44 LDS0 SCR0 TEXT3504 PASS; `vj_hy41_draft_pick` VGPR32 SGPR32
LDS0 SCR0 TEXT2068 PASS. Old cell kernels kept under `_cell` names and old + new inbox layouts share
one BO of max size (`kDraftInboxBytes`); arm `sw.lines` builds either list; check_launch_plan validates
both (block/grid, 64 B/16 B alignment, extents inside the peer/own inbox boxes).

CPU proofs (`draft/work/gpu-cpu.log`):
- tests/test_hy41_draft_ex_emu.cpp (`work/test_ex_line.log`): line sum n=128/21504 3 cards, scale
  on/off: bit-exact card-order float sum and relL2 <=1e-6 vs double, status 0; sender packs valid
  lines whose values match own partials incl. zero padding; wrong tag and one-word torn line (same
  tag, check unchanged) are rejected (status 1, failed lines zeroed); pick 1/158 shares tie-to-lower
  id, line pack valid; failure exit sets token 0 in picked[slot] only; old cell arm still bit-exact
  and packs valid; embed/copy unchanged exact.
- tests/test_hy41_draft_emustep.cpp (`work/emustep13.log`): two consecutive whole 3-card steps,
  4 arms (best6+tail3 125 launches, +s4 125, +s4+normf 120, +s4+normf+normv 120); all scratch
  (excluding partial/counter area), embeddings and caches equal after every aligned launch, PASS.
- tests/test_hy41_draft_program.cpp (`work/program14.log`): scratch audit PASS.
- tests/test_hy41_draft_addr.cpp (`work/addrcheck17.log`): 15 arms incl cell and line exchange,
  both cases x 3 cards x stamped/plain PASS, **37,458 launches / 158,646 addresses**; new line
  alignment checks enforced; negatives (cross-card, null, foreign pointer, pool index, null pool)
  still rejected.

Forecast: 20% fewer bytes/stores on the exchange payload (cells 7168 -> lines 1434; 114,688 ->
91,776 B per peer per sum) plus less spin validation traffic; ESTIMATE 65 us off the short step
(13% of measured 496.8 us `ar`, conservative because spin/latency terms do not shrink). 3255 ->
3190 us. Refuted if best6+tail3+lines is not at least 35 us faster than best6+tail3 at pos1 or
pos2048 (cells are still baseline in the same load), or any checked tokens/conf/cards differ, or
stored-row verifier fails limits 2e-5/5e-5.
