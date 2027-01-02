# HANDOVER, 25 December, lane pq2 (stopped by order, no card run open, no job left)
Branch hy41/pq2, everything committed.
1. TWO ROWS PER LANE: refuted, do not build it in. MEASURED (cards/rows2.log, card 0, bits equal in all 22 cases): 705 -> 865 us per token at 128 rows, 740 -> 894 at 96.
   Worst: gate and q_a window +73 %, out window +35 %. Faster at 128 rows: only kv_a -11 %, routed_up -11 % (and the probe's own 1536 x 3072 product -13 %).
   At 96 rows: q_b sparse -20 %, q_b window -14 %, gate and q_a sparse -9 %, routed_down with shared -9 %, shared_down -8 %, kv_a -3 %.
   Choosing the better form per product at 128 rows would save about 23 us per token (DERIVED). So waiting for lines of x is NOT shown to be the main limit; my earlier note on scalar loads is only a guess.
2. EXCHANGE IN 64-BYTE LINES: 15 values + check word instead of 12 in 64 bytes, 20 % fewer bytes. 540 CPU checks pass (test_split.log). NEVER RUN ON A CARD; its new simulation was stopped too.
   Kernels vj_hy41_pre_move_tx / _rx in ops/kernels/vj_hy41_prefill_split.hip, arguments MoveKA / MoveSeg and move_cells in core/hy41_prefill_split.hpp, addresses in core/hy41_prefill_bounds.hpp. Commit 567846f1.
3. SPLIT BY ROWS: core/hy41_prefill_split_model.hpp (SplitBuilder, weave). Flow test against whole matrices passes: 3 layers x 96 tokens, relL2 1.0e-6, best tokens equal (flow-3x96x1.log).
   DERIVED 2212 against 2599 us per token at 128 rows; not measured. Overlap of sending and computing is closed (ov1: nothing hidden at 96 rows, at most 28 % at 128).
4. ENGINE: tools/hy41_prefill_engine.cpp has --split and --both (whole and split in one job), windows cut behind the k-th exchange also when the lists differ in length. Segment code came from prefill's uncommitted copy of 13:58.
   Dry runs pass at 32, 96 and 128 rows, largest window 898. The replay (replay.sh) ran only in part at 96 rows before I stopped it: both ways of the accuracy case with decode step and the first pass of the timed case, no refused call, no fault; its final checks and 128 rows are missing. A first three-card run needs the coordinator's word; run_engine.sh is written, not tried, and needs engine/SHA256SUMS.engine, which nobody has made yet.
   TABLE ROWS: the replay read real rows from disk, 66 ms per 96 tokens (median of 26 batches, MEASURED on a busy CPU), about 690 us per token, one after the other with the cards. That alone would cap the prefill near 1,450 tok/s and must be read ahead beside the cards.
5. WHERE THE PRODUCTS LOSE TIME: open. A fit over the 44 times (tools/fit_products.py, mean error 10 % on left out cases, worst 28 %, some large products far off) suggests arithmetic at full speed, 1 us per MB of weights read,
   about 10 us per MB of partial sums (cannot be told apart from 82 us per 1000 waves), 3.9 us per chunk joined. A hint, no proof. Oddest case: kv_a, 576 x 3072 in 24 chunks, 262 us at 13 % arithmetic, 178 us at 96 rows.
   WHAT A TRACE OF THE BASE KERNELS SHOULD MEASURE, per wave: start, end of the products, end of storing the partial sums, start and end of the join, and the unit it ran on; per launch the clock.
   Cases: kv_a, gate and q_a window, out window, shared_down at 96 and 128 rows. It answers: time between waves on a SIMD, waves alone at the end, share of join and partial sums, slower with more waves per unit or not.
   Second question, same job: chunk 128, 256, 512, 1024 for each case (order of sums changes; kv_a must stay inside the FP16 interval of the cache).
6. EXPERTS: decoding IQ4_XS costs about 7 instruction slots per weight against 1 per product (DERIVED from v7-128-c0.log, only from the four sizes T = 1, 2, 4, 8). The byte mask uses 64 v_mul_lo_u32 per 256 weights; a third permute avoids them, about 11 us per token (ESTIMATE).

# Lane pq2: prefill at 1500 prompt tokens/s, data movement and batch structure

Design B, approved by the coordinator on 25 December: every matrix split over the cards by rows, every token row owned by one card, two half batches; exact in FP32.
Overlap: the sending groups stand in the first grid lines of the product launch of the other half batch. One queue. The receiver is a launch of its own.

## Files (branch hy41/pq2)
- ops/kernels/vj_hy41_prefill_split.hip: move_tx, move_rx, products with cut rows, gemm_multi_cut with sending groups.
- core/hy41_prefill_split.hpp: arguments, launches, inbox. core/hy41_prefill_bounds.hpp: their addresses.
- tests/test_hy41_prefill_split.cpp (work/test_split.sh): 300 checks. tools/hy41_tx_order.py: no load after a store to another card.
- tools/hy41_prefill_overlap.{hpp,cpp} (work/build_overlap.sh, work/run_overlap.sh): the refuting probe.
- work/tools/digits.py, decoder_check.py, loops.hip: integer forms. work/tools/timeline.py: forecast of the design.

## Rules learned
- One wave sends one block and ends. A loop over blocks loads again after a store to another card: forbidden (COMMON.md).
- kDim is 3072. Own rows of one half batch: 512 sending waves per card at 96 rows, 512 / 512 / 1024 at 128.
- Every exchange sends at least one cell to everybody: the reuse of an inbox half rests on it.
- 128 rows do not divide evenly over three cards: 96 is the main case.

## Integer products (all on CPU)
- Instructions per token and 32 columns, MEASURED in compiled loops: 20 bits 24.75, 22 bits 30.25, three digits 30.31. So 22 bits saves nothing: dropped.
- Error as multiple of the nudge, whole FFN, one position: digits.log, digits2.log, mix.log. 20 bits everywhere fails (4.7 to 9.0). Limit is 3.

## Forecast (DERIVED, timeline.log), tokens/s with today's kernels
A today 416 at 2 x 96 rows; B 492. 1500 needs the experts and the attention core as well.

## State, 25 December 13:55
- Overlap CLOSED (ov1, MEASURED): sending inside a product launch hides nothing at 96 rows, at most 28 % at 128. One batch per card, no halves.
- Exchange in 64-byte lines (15 floats + check word) built, 540 checks pass (test_split.sh). It has NOT run on a card: first run needs the coordinator's word.
- Split launch list (core/hy41_prefill_split_model.hpp) passes the flow test against whole matrices: 2 layers x 32, 3 layers x 96 tokens, with products of one and of two rows per lane (next2.log).
- Products with two rows per lane: vj_hy41_prefill_gemm2.hip (probe arm), vj_hy41_prefill_rows2.hip (general: three outputs, any rows, heads, Q8 F32 BF16). Same bits as the base (test_rows2.log, gemm2-sim.log).
  Card run: run_gemm2.sh rows2 0 96 128 (proof pq2-two-rows, refuted if it saves less than 100 us per token at 128 rows).
- Merged hy41/prefill c3ace334 (whole engine). Its lane now adds segments of at most 900 launches: merge that commit, then add --split (SplitBuilder, inbox move_inbox_bytes(split_cap(N)), segments by pieces).
- Decoding IQ4_XS costs about 7.3 instructions per weight against 1 per product (DERIVED from v7-128-c0.log, fits T = 1, 2, 4, 8). 64 v_mul_lo_u32 per 256 weights make the byte masks: a third permute does it without.

## Next
1. rows2 result, then the engine with --split. 2. Whole-model run on three cards (run line to the coordinator). 3. Experts: cost per weight, uneven last round of groups. 4. 1M context stated separately.
