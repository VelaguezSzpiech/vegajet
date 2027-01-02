# split: TRIALS

## A, split_q (2026-12-25)
- Forecast 180 us per step (DERIVED), refuted under 90. Speed not measured yet.
- First form of split_in had two barriers in two branches: hy41_barrier_check.py refused it (vector branch decides who leaves). One common barrier now.
- First form of split_norm read the status through a volatile pointer: a flat instruction, refused by vj_strict_gate.py. Atomic relaxed load now.
- First form of the schedule test let limits run out although a card could still move (random choice asked the same card three times). Fault of the test, corrected: every card is asked first.
- splitq_one: 3 of 3 best logits differ. splitq_bits: 3 cache values per card, one rounding instead of two (v_fma_mixlo_f16). The CPU emulator and the simulator cannot show it. Lesson: "same source" is not "same bits", compare the rounding instructions of the built code.
- splitq_bits ended with rc 9: second process started while the memory of the first was still being released. The run script waits for it now (at most 20 s).

## B, split_r (2026-12-25)
- 512 lanes for 516 cells of two peers: a few lanes take two cells. Row shares stay as they even out the bytes.
- First form of split_first left the group with a condition of single lanes (blk >= nb), then through vcc: refused by hy41_barrier_check.py. One word through v_readfirstlane now.
- The schedule test refused the patch at first: it planned the router as F32, the engine runs it as BF16. Test corrected.
- Review found: on a failure split_pick left slots unwritten, and my tests demanded it ("ids untouched"). A test must ask what the NEXT launch does with the memory, not whether it is unchanged.
- hsaco_gate.o copied between build folders got a new time stamp and counted as fresh without the rules of the new kernels. Never copy objects.
- splitq_trace1: part A loses about 190 us instead of winning 180. Forecast counted bytes only. Lessons: a matrix tile of 64 rows in one group takes as long as the whole launch, so nothing in it is early; collecting has a floor of
  2.9 us per exchange before any waiting; ask for the time stamp of the LAST cell sent, not for the launch order.
- The first evaluation counted cells that had long arrived as late (seen after the floor): 4 to 9 us, really 2 to 5.
- splitr_one: part B bit-identical in the real model at the first run (382 records). Speed unknown.
- The clock at the START of split_first stored at once cost 9 spilled vector registers; kept in scalars and stored at the end: none. The box control of test_real_arms compared whole kernel names and damaged the wrong field of a _log copy: fixed, 213 refused.
- split_pick with -DVJ_PICK_ONE_TRIP (cells, own logit, bias, status in one round trip, two barriers fewer): built and proven on the CPU (4 layers, 400 choices, 492 failure cases, barrier and rounding checks), in NO build folder and not measured. Same kernel name. Default source gives the same module bytes as before.
- splitr_trace1: split_r +715 us instead of -121 to -515. The exchange worked as planned; my choice took 22.7 us instead of 4 to 6, and the shared product did not run beside it. Lessons: simulate a new kernel BEFORE the card run (the simulator says 21.4 us for it);
  look for branches and waits in ranking loops in the ISA; look up what other lanes measured about the queue.
- Building: widening a struct or log area after linking the engine leaves an engine that allocates too little. The check script now compares the times.
- 2026-12-25 11:46 splitq2_b: split_q (lines, 8-row groups) in the whole model: bit-equal, 8237.1 -> 8111.1 us on the cards (-126, one pass), rule holds (17.89 -> 14.89 us a layer). Cannot be added to lin (-262): lin removed the launch that collects. Lesson: check the switch against the CURRENT base before the last polish, not after the card run. Next form: split_lin (NOTES 12:00).

2026-12-25 13:20-14:10 down_x64/gu_x64, simulator only: two waves a group 12.43/15.01/14.76, one wave 13.32/16.27/16.15 (worse); down with ready halves 11.19 (IQ4_XS). Stopped by the coordinator, see HANDOVER in NOTES.md.

2026-12-25 19:44 gate/up k = 4, SIMULATED us a launch IQ4_XS / IQ3_S / IQ2_S / IQ2_XXS: today 54.41/55.69/60.22/55.92; one pass and one task a group 44.72/48.47/55.08/52.59; two steps a turn for 1 and 2 rows, zero in the instruction 43.34/47.31/53.04/51.47 (KEPT);
  27 to 35 registers by making the lane number again 45.14/48.38/52.95/51.48 (no gain); second half asked for early at 3 and 4 rows too 43.86/47.76/53.17/51.18 (no gain); limits of 36 and 32 registers: spills.

## 2026-12-25 23:30 k-row pass (branch hy41/split-krow 9d7e232d), nothing measured on the cards yet; us a pass SIMULATED at the addresses of the real list
- Kept: @once 45 / 225 / 344 at 2 / 3 / 4 rows, @rmq 70 / 99 / 308, @ktrips 140 / 125 / 115 (of it q_a+kv_a and values 70 / 55 / 44), @in16 instead of @ktrips in those two 97 / 102 / 189; one row q_a+kv_a 94.
- q_a+kv_a with one read for four rows in one group: 16.83 us against 14.38, SLOWER: 64 scalar registers hold only 8 columns of four rows, so 24 trips one after the other. Two rows a group (16 columns): 11.74.
- values four waves instead of eight: 7.47 against 7.15 at two rows, slower.
- ffn_out at 4 rows: two groups of two rows a tile 16.33 us against 14.95; sixteen waves a group in two pairs 19.62; both slower, because the weights come twice.
- rmk_in4 at 2 rows (older kernel, one read, four waves): 17.10 against 13.39, too few waves.
