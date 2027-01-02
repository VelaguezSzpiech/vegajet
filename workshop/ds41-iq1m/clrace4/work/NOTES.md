# NOTES clrace4 (prefill, product lanes)
## Reachable? (1,200 tokens, FP32, unchanged numerics) DERIVED from clprefill's table and trace joint23
- Products per card at the peak of 6.62 T/s: 991 ms today's split, 952 ms spread evenly. Best rate MEASURED on any product: about 4.2 T/s (Down IQ1_S K16),
  gate/up 4.0. All products at 4.2 T/s: 952 x 6.62 / 4.2 = 1,500 ms. So 1,200 ms is NOT reachable with unchanged numerics unless kernels exceed 5.3 T/s and nothing else costs time.
- Launch ends: 428 ms per card (fit T = a + b n, launch-ends.log). clprefill's joined launches claim 125 of them.
## Idea: product lanes
One queue never overlaps launches (ovl1: 0 of 1,200; two queues 1,200 of 1,200). Two chains per card in two queues fill each other's empty ends:
expert waves (gather, gate/up, act, Down) and attention strips. Waves of 1,536 instead of 3,072 rows, half strips: same scratch memory. No new kernel, same sums.
Order of the final sums (reduce) unchanged and after both chains.
## State
- lanes.py: fluid replay of the trace, result in lanes.log. Start only through bg.sh (detached; the quiet helper may pause it, never resume it by hand).
- Base: iq1m/clpipe (ac55c437 or newer). clpipe owns the second queue (its NOTES), I build product chains on it.
- Next: read lanes.log; below 40 ms per prompt = drop. Else: product launches in the second queue in ds41_iq1m_tile.hpp behind bit 0x100 (ask clpipe), order check
  (clpipe order.sh), bounds, proof, card run.
- Open: exchange and products would share clpipe's one extra queue; a third queue may be needed.
- "early" of clprefill did not lose: MEASURED -27 ms (gain) against 74 forecast.

## State 12-25 14:03: CLOSED by the coordinator's reset (FP32 tables of the prompt closed, 8-bit products are track 4)
- MEASURED on cards by me: nothing. All table numbers are simulator 3d90b9a1ce3b, 40 jobs x 768+768 rows, real weights.
- K8 best 628 -> 352 us (1.79x). K16 best finished 1,179 -> 857 us (1.38x, 256 entries). K16 with the K8-best layout: forecast log line below, empty = never finished.

- Goal 2.7x not shown. NOT bit-equal: relL2 to the double sum 5.4e-7 (tables, K8) against 3.0e-7 (today).
- Kernel ops/kernels/vj_ds41_iq1m_tile_lut.hip on branch iq1m/clrace4, no switch, not called by the engine, nothing merged.
- Product lanes (replay, DERIVED, upper bound): attention two chains 874 -> 739 ms, experts 1,161 -> 1,120 beyond joined launches; note is in clpipe's INBOX.
