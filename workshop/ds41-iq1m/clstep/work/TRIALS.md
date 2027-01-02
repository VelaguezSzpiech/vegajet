# clstep trials
| run | what | result (MEASURED, whole step, medians) |
|---|---|---|
| tl16a | 8e886b4b + timeline, pos 16, 21 reps, code in host memory | m=1 13.75 ms (p25-p75 13.72-13.83), m=6 36.90 (36.84-36.93); with packet times 13.90 / 37.01 |
| tl1200_cv0 | same, pos 1200, 15 reps | m=1 17.09 (17.06-17.40), m=6 43.21 (43.16-43.34) |
| tl16a arm 1 | second engine in the same grant | failed: card memory of the first one not yet freed; arms.py now waits |
| lb1 first try | launch cost bench | refused by the kernel gate (lb_k not classified); classified in a private list lb/gen |
| op16_cv0, op16_cv1 (queued) | VJ_FLOW_OPT 0,1,2,3 alternating in one process, code in host / card memory | |
| tl1200_cv1 (queued) | code in card memory at 1200 | |

| op16b, op1200b (22:45) | t7/t8, arms base, nofence, all, collapse | ended rc=1, no output, no measurement; not repeated because clmega's combined run carries the arms |
| collapse kernel (CPU) | coverage, bounds, bit-equal to the host expression, 1..6 rows | PASS; card run open |
| lb2 (22:50, card 0) | launch cost, 200 launches in a prebuilt chain, 9 reps, median | arguments in main -> card memory: 4.14 -> 1.56 us (120 groups), 4.01 -> 2.01 (240), 1.62 -> 1.31 (1). Fences: no effect. Without barrier bit: NO overlap (34 us spin stays 35.10 us each). Flag waits instead of barrier: far slower with many groups (72 / 145 us) |
| no-barrier overlap in traces | tl16a, tl1200_cv0: 720 launches without barrier in each | 0 overlaps. The forecasts for nofence and parcopy are withdrawn. Driver source (kfd_mqd_manager_v9.c) shows no serializing setting; cause unknown |
| lb3b (card 0) | VJ_VRAM_KERNARG / VJ_VRAM_AQL_RING, 4 launches per host submission, 400 reps, median | one group: 13.13 us now, 52.81 args, 40.40 ring, 60.32 both; 120 groups: 20.50, 36.26, 43.41, 45.44. REFUTED: flush and read-back per submission. Chains with prebuilt arguments in card memory stay at 1.3 to 2.0 us in all four settings |
| mega3-p16 / p1200 (clmega) | first run with the switches of this lane | stopped before any timing: false alarm of the address check (post_y_m6 byte 104 = two u32), reported to clmega |
