# Attention waiting boundaries — source review only

This is not a GPU clearance or a residency test. Scope: one-row ordered, split, pipe and slice only, not the old counter-based compact or index merge kernels, nor any TP3 exchanges.

- Direct ordered owns a head per group. Slice owns a (head,tile) per group. Neither polls another group. Their `__syncthreads` operations are workgroup-local.
- Split scores own disjoint blocks of 16 positions per head; waves outside the last block return without reaching a workgroup barrier. The value grid has two groups per head with disjoint output columns. The pipe specialization changes only the local value read loop. Slice fold consumes tiles of one head per group.
- The consumer is a separate dispatch behind a mandatory queue barrier. A consumer requested first must remain **unadmitted** until its producer dispatch completes, occupying zero CU slots. Do not combine these grids with a spinning counter. Preserve barriers after binding, including unstamped replay. `AttnBinding::dispatch` compares kernel arguments and grid, not the queue packet barrier bit.

Next CPU check after coordinator resumes work: inspect the final packets' barrier bits, run consumer-first scheduling from actual object resources and real grid counts (including incomplete last tiles), reject missing or swapped producer packets, and record a READY-CARDS log. Separate checks remain mandatory for the surrounding runner and exchanges.
