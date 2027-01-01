# TRIALS clrace4
- 12-25 lanes (replay, DERIVED, upper bound): attention two chains 874 -> 739 ms; expert waves two chains 1,251 -> 1,120 (joined launches alone 1,161). Handed to clpipe.
- 12-25 Q1_0 tables K16, 40 jobs x 768+768 rows, simulator 3d90b9a1ce3b, real weights; base gu_q1_0_k16 1,179 us. NOT bit-equal: relL2 to the double sum 3.0e-7 base, 4.6e-7 to 5.6e-7 tables.
  - 256 entries, 512 rows per group: 857 us (1.38x), local memory 71 %. K8: 628 -> 502 (1.25x). Limit: random 16-byte reads meet in the same banks.
  - same, 1,024 rows per group: 1,355 us, slower (one group per unit).
  - fields of 5 and 6 bits (32/64 entries): 871 us: half the conflicts, but 6 instead of 4 reads.
  - scalar lines (UPDATE 157, DERIVED floor at 2.4 lines per cycle): 2.46 M = 594 us, 1.84 M = 445 us; the simulator does not count that.
  - conflict-free quads, two builder waves with all tokens: K8 982 us, slower (628 base): everybody waits for the builder.
  - conflict-free quads, four builder waves with half the tokens each: K8 628 -> 352 us (1.79x, simulator). See NOTES for K16.
