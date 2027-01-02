# plain2: trials
- 12-25 free graph with waits instead of barriers: DERIVED by work/model.py slower (+73 us at 0.5 us per wait, 0.4 us shorter launches). Dropped.
- 12-25 "exact decoding is bounded at 5.2 ms": WRONG, corrected by work/bound.py: only if every stage reads after its input is there.
- 12-25 guessing the experts of a layer: MEASURED on reference routes (work/guess.log) 37 to 39 % of 16, 53 to 57 % with 32, 67 to 70 % with 64. Dropped: costs more reading than it hides.
- 12-25 checker of the command programs missed 8 bits of the upper kernel address: found by flipping every bit of a program, fixed.
- 12-25 kernel with arguments in registers: the compiler treats the registers as aligned pointers and dropped the test of the low bits. Hidden from it by an empty asm.

## 12-25 S3 a: L2 preload during the 80 sites. REFUTED in simulation (ESTIMATE), no card run
Private simulator copy with weights already in level 2 (warm.sh, first2_sim.py; logs warm-lin.log, warm-split.log, first2_sim.log). Not a forecast.
| launch behind the site | empty L2 | 1 MB | 2 MB | 3 MB | 3.8 MB | all |
|---|---|---|---|---|---|---|
| lin_in4 (window) | 12.70 | 12.45 | 12.45 | 12.45 | 12.45 | - |
| split_first2 | 11.08 | 10.97 | 12.02 | 12.23 | 12.24 | 10.92 (16 MB L2, impossible) |
Limit was 2.5 us per pair. Cause: both wait for arithmetic and latency, not for card memory. lin_qk 13.23 -> 11.55 (3 MB), lin_beside 22.61 -> 19.99, but in4 reads 5 MB in between and a preload would not survive it.
Own mistake: the first run of first2_sim.py pre-filled what a wave reads FIRST, which is the input vector in this kernel, and showed 0.00 gain for the wrong reason (memory traffic unchanged). Now only weight addresses count.

## 12-25 S3 a REOPENED by the coordinator: the simulator may be too kind to memory
Card number instead: arm forms @l2test, @l2test1, @l2test2 (core/hy41_warm.hpp, ops/kernels/vj_hy41_warm.hip). In front of q_a+kv_a, split_first2 and ffn_out a launch reads 3 MB: own weights, or those of another layer (control); every third layer repeats the launch instead. Three shifts, so every layer gets every way.
A plain repeat alone would not decide it: after 5 to 6 MB through a 4 MB level 2 the first bytes may be gone again.
Found before the run: --profile adds the steps of all arms into one table, --stamp keeps them apart. Evaluation l2eval.py checked with made-up tables (0.3 / 3.1 / 0.8 put in, 0.31 / 3.06 / 0.77 came out).
CPU: lists PASS, 7,433,400 launches inside their allocations, cached = fresh; addresses of the reading kernel in the published simulator PASS (warm_addr.log), a buffer 64 bytes short is refused.
RULE: own at least 2.5 us under other per launch, else closed as MEASURED.

## 12-25 S3 b: routed_up split over the cards, FORECAST ONLY (ESTIMATE, simulator 3d90b9a1ce3b)
ffn_out today 11.76 us (card 12.0). With 512 + 512 columns 7.35 us at 480 groups, 7.23 at 768; with all its weights already in level 2 (private copy) 6.69. So its time is fixed part and arithmetic, not bytes.
Collecting costs 2.24 us when the cells were sent in the launch before (MEASURED by split), sending about 0.5 (tail rule, split). Left: about 2 us x 41 = 80 us at best, less when a link needs its median of 3.0 to 5.8 us. Under 200.
