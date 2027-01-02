# IronGate Steps & Card Run Reference

## Ordered Loop
| Step | Do | Done when |
|---|---|---|
| MEASURE | Read newest trace of the WHOLE step | parts add up to the step |
| RANK | Gap = time - floor (bytes / 842 GB/s, launches ~3 us, PCIe). Run `vj ceiling` (`>= 0.5 ms` bar) | gap clears project limit |
| LOOKUP | Check `LEARNED.tsv`, `TRIALS.md`, `DEAD_ENDS_SEED.md`, `REFERENCE.md` | not already refuted |
| PROVE | Simulate current + new kernel: `/srv/dev/projects/irongate/sim/forecast PROGRAM ARGS`; commit `proof.json` | saving clears limit |
| CPU | Bit check, bounds, addresses, waits, two arms back-to-back | PASS, 0 FAIL |
| SCREEN | Only if saving `>= 200 us/step` (no small tests): 41 alternating pairs on 1 card | exact & faster |
| CARD | 3 cards via `vj run` / `card.sh` (`vj warm-arms` in one load): base vs new, 1200 & 16 tok | paired win, exact |
| MERGE | Behind switch, exact on merged build, update trace & ledgers, cancel stale queued runs | next cycle ready |
| LEARN | Forecast vs measured + one-line cause (>15% off: report to `clrule`) | recorded |

## Card Run Syntax
```bash
card.sh -d "One plain sentence" -c 0,1,2 -p slug[,slug] NAME -- CMD
card.sh -d "..." -c 0,1,2 -m "trace|exact|load|fix: reason" NAME -- CMD
VJ_LANE=lane card.sh explain NAME "cause and what was changed"
vj run qwen4 LANE NAME -d "..." -p PATH/proof.json -- CMD
```
Exit codes: `5` queue limit, `6` preflight, `7` gate, `8` prior fault, `75` queue closed (not a failure).
See [../REFERENCE.md](../REFERENCE.md) for simulator accuracy, 110 measured cases, and common traps.
