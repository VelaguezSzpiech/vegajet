# Whole draft step: parallel local pick (pickpar, line arm)

MEASURED whole10 COST (card0, short and long): `vj_hy41_draft_pick` 75.4 us for 3 tail slots
(25.1 us per launch). The line pick kernel runs a **single thread** over `parts[count]` (count =
vocab share / 256 = 158 Best entries per card; 632 on the head2 arm): 158 sequential global loads of
8 B, ~25 us per slot. The peer line exchange follows and is a few us.

`vj_hy41_draft_pickp` (`ops/kernels/vj_hy41_draft_ex.hip`, block 256):
- all 256 threads scan `parts[count]` with stride 256 (coalesced Best loads, one or two per thread),
  keep their local best (max value, lowest id);
- shared `Best red[256]` reduced by a fixed pairwise tree (s = 128, 64, ..., 1; the comparator is a
  total order, max value then lower id, so any tree yields the unique best);
- wave 0 (lanes 0..63) then runs the same 64-byte line exchange as `vj_hy41_draft_pick`: lanes 0..3
  write the four quarters with the check over all 60 bytes and the tag, the whole wave spins with
  `wave_and` and the 0.2 s limit; failure exits write status 1 / token 0, untouched slots unchanged.
- Same `DraftPickKA` arguments; block 256 (old pick block 64); result **bit-identical** to pick.
Strict gate PASS: `vj_hy41_draft_pickp` VGPR 32 / SGPR 32 / LDS 2048 / SCR 0 / TEXT 3204 (old pick
32/32/0/2068); 6-wave class.

CPU proofs (`draft/work/gpu-cpu.log`):
- `tests/test_hy41_draft_ex_emu.cpp` (`work/test_ex_pickp.log`): line pick tests run both pick and
  pickp for count=1/158, ties to lower id, packed peer lines valid, untouched slots; failure exit
  (status already 1) and torn-line rejection both set status=1 and write token 0 only; sum line/cell
  and embed/copy unchanged.
- `tests/test_hy41_draft_emustep.cpp` (`work/emustep16.log`): two consecutive whole 3-card steps,
  4 arms, all scratch/embeddings/caches equal after every aligned launch PASS.
- `tests/test_hy41_draft_program.cpp` (`work/program17.log`): PASS.
- `tests/test_hy41_draft_addr.cpp` (`work/addrcheck20.log`): 19 arms incl pickpar, both cases x 3
  cards x stamped/plain PASS, **46,326 launches / 197,514 addresses**; pickp grid(1)/block(256)
  and line alignment/extent checks enforced; negatives rejected.
- Stored-row verifier limits unchanged (hidden 2e-5 / conf 5e-5).

Forecast: parallel scan removes ~158 sequential loads per slot; conservatively 15 us off each of 3
pick launches = **45 us** ESTIMATE off short and long steps (baseline 3255 -> 3210; line exchange
is part of the same pick kernel and unchanged). Refuted if
`best6+tail3+lines+pickpar` is not at least 25 us faster than `best6+tail3+lines` at pos1 or
pos2048 in the same load, or any checked tokens/conf/cards differ, or stored-row verifier fails.
