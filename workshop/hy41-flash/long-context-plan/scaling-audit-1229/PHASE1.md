# HY4 Phase 1 • CPU handoff, 29 December 2026

**Hold at diagnosis.** The owner requested leaving Qwen4 live. No GPU reservation, hardware measurement, install, kernel edit or service change. Use only /srv/dev-bulk/builds/hy41/phase1-1229/v2 for this candidate. The earlier parent build double-counted the reduction and failed CPU admission. Both binaries are non-executable.

## Evidence

Run python3 -B transitions.py from this directory. The old 200 W grant had 1140 MHz MCLK. Its actual prompts were 2177–3497 tokens per history. The first client in each wave occupies slot 3. Slots 2 and 1 follow, then slot 0. Only slot 0 has replicated far storage. Drain reverses which end is retained. The next wave's first step replaces the previous remaining ticket even though the count stays one.

| Active | Arrival median ms | Unchanged median ms | Drain median ms |
|---|---:|---:|---:|
| 1 | 23.94 including replacement | — | 17.76 |
| 2 | 48.19 | — | 33.21 |
| 3 | 65.71 | — | 55.83 |
| 4 | 73.11 | 48.34 | — |

Two observations per transition category, 16 steady steps. See transitions.txt for all steps. Matched by transition direction, three to four rows adds 7.40 ms. The gap between changed and steady four is 24.77 ms. This difference includes first-pass costs, not a removable steady-state budget. The replicated control has 20 steady two-row observations at 14.968 ms median.

The archived placement.py Counts logic reproduces 57,312 scalar checks, 14,298 merged checks and 18,360 route checks, exactly 89,970 in the log. Unchanged four repeats 756 route checks. A fresh four adds 7,164 scalar and 1,335 merged checks. Each striped step has 12 host publication fences. No per-bucket duration can be recovered from STEP alone. To reach 25/22/19.05 ms from 48.338 requires 23.34/26.34/29.29 ms of steady savings. The new 175 W baseline may differ. No deep projection until timing data exists.

## Candidate and evidence

The patch applies to slots/serve/tag-host-a1/source under /srv/dev-bulk/builds/hy41/cert-1229-1229. The original host digest matches the archived run. The dedicated plain four-slot HTTP path retains the arm's row geometry while skipping draft inboxes, weight loads, initialization and use. Two-slot and solo profiles are outside this change. The allocation counter uses EngineDraft::open on CPU. The projected 756 MiB common slab release accounts for 2 MiB alignment, leaving 189.47/253.16/273.93 MiB above reserve internally. See admission.txt. Physical release, output equality, time and runtime guard compliance remain unmeasured.

The v2 host built with the parent support objects. Its digest is 9f091ba7fed7bf3b20d7bca83242a5c4d5b9ee4674c1a0e453f2a2869b6f2d2f. The private passive/live.sha256 digest is 4f38ffd8ade57954f9a18135f4c2cccd98c9daf2f8b8003e145d513cd37fd73c. The passive server checks 175 W cap and 1140 MHz on each reading alongside its existing RAS and stop checks. Synthetic rail mutations were rejected. No hardware was touched. The compiler emitted existing chained volatile assignment warnings.

## Before the one authorized hardware invocation

The passive package is for review only. The original A4 acquisition path pins the old binary, 200 W, loaded draft stages, old reservation and address layout. Do not launch it unchanged. Update its private pins and expected markers under campaign/slot_policy.py, slots/serve/{placement,ledger,outer}.py, slots/{batch_monitor,stripe_results}.py and relevant runtime/observer inventories using the reviewed target-only plan. Check the no-draft inbox mapping and stage order, and keep the original parity, clock, address and ownership checks. Use 175 W on the grant and verify all rails, idle heavy offline jobs and project clearance before the single run. No U3 regrade or additional collector required for triage.

In that invocation the native timer logs PH1 for each step. The first stable full step per wave also uses existing 25 MHz MRI stamps. Read back outside the timer. Run python3 -B phase1_read.py SERVER_LOG against the complete native output. Check timing labels, mixed groups, residuals, all three ranks and observer effect versus unmarked controls before interpretation. CPU fence waits include preceding device work. Device intervals overlap the host intervals and can include idle gaps. Do not sum those clocks. Estimate deep sensitivity from the measured scan/gather costs and occupied pools, holding selected width separate from history length. Stop at the plan's gate before any Phase 2 edits.
