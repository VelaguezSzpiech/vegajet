# t2: IQ4_XS verify down (alternative to d8)

Further screening hypothesis t11: a single vector load per wave can replace per-task scalar boost reads. Each lane less than 16*k reads its own word; every selected slot is from the active rows. Masked lanes initialize to zero. Test all k, same threshold and gates. No gain booked.

Build `score.sh t2` (tools/hy41_climb_tail.py 2 OUT.hip, VJ_DR_DECODE=8). Retain the scalar start, strip and end calculated from the same immutable counts before work instead of rereading the count from the table after the release. Same grid, barriers, scratch, addresses and reduction as d8. No new waits. Script only; default module unchanged.

SIMULATED t2.log rank0, same calibration and limits as astra3-down. K2/3/4: 22.202/29.177/34.338 us, vs d8 22.908/29.424/35.924. Weighted improvement above d8 = 23*(16*.706 + 14*.247 + 31*1.586)/75 = 19.61 us, total 45.68 us vs krow1b. Single set of recorded routes and weights; sensitive to which team finishes last. Refute below 15 us incremental or any mismatch. check-t2.log: plan for 2514 histograms, 49 VGPR, 11768 B, FP, hazards and barriers PASS. t2.log: exact K2-4. hy41_climb_bounds.py checks 123 down launches.
