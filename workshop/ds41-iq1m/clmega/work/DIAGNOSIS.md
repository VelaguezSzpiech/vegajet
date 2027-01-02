# Mega6 long-context diagnostics — 2026-12-25

`cards/mega6-exact1200.log`: build f174b892, S302, TP3, one load. Both widths have 20 timed samples per arm; the list-building round was discarded. Cold precheck and post-timing scalar checks passed for all arms, cold-to-replay and repeat samples matched, tokens matched, zero eviction across three ranks. Exact checks use independent scalar window following, not bitwise equivalence between arms. No timestamp trace was requested; kernel/gap/host split is unknown, not zero. Do not refresh critical-path files from these medians.

| M | Control (arm 1) | Prior (arm 0) | Revised (arm 2) | Paired revised minus control, us (95% interval) |
|---|---:|---:|---:|---:|
| 1 | 16.896 [16.853,16.963] | 13.113 [12.992,13.243] | 12.350 [12.309,12.686] | −4552 [−4599,−4392] |
| 6 | 42.200 [42.120,42.321] | 35.106 [35.029,35.234] | 33.849 [33.770,34.000] | −8362 [−8424,−8318] |

Times are MEASURED ms/step (p25–p75), intervals DERIVED from paired raw samples. Neither optimized arm is bitwise identical to control. Revised vs prior: M1 relL2 5.05e-7, M6 bit-equal 5/5. Not attributable to any single change. No second queue or VRAM metadata in this run.

**First difference vs control**: M1 no window, selected expert ID, or index differences. M6 both optimized arms first differ on L3, row 4, absolute position 1204, window byte 425 = 181 instead of 182. At L17, expert slot 2 reads 360 not 161. L20 selector index 22 reads 71 not 78. Independent `clint/work/cards/rewind1200.log` matches control byte 182 and has both IDs in the L17 picks (193,30,161,360,372,255). Neither a tie nor a change of set follows from that slot alone. c414a87a adds a separate selected-set comparison. A selector change downstream does not explain an earlier window difference.

Do not adopt a changed reduction order or precision, and do not infer a mixed-precision win from toleranced scalar checks. Preserve the reference arm. Pending: same r21 masks at 16, an independent audit, and explicit decision on non-bit-identical controls before changing defaults.
