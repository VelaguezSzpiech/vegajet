# Packed scorer audit

VERDICT: PASS for this Card 0 screen, the CPU reference and the standalone 2/1 patch. Zero P0 and zero P1. Three-card speed and full-model gates remain separate.

## Correctness

The real input file contains M30, three consecutive rows for each of ten independent lanes at 250K. It is 170,614,892 bytes, including 172 metadata bytes and unmodified Q4 keys. The first M15 and M20 positions of each lane were selected as in the earlier mixed-width capture. The CPU reference uses signed nibble reconstruction and all four independent query heads in order. It retains explicit negative infinities for invisible keys. The corresponding 3,194,880 fp32 scores across all widths agree bit for bit with a separate prior live layer capture from whole/scores.bin, including all 98,795 causal masks. See replay.log. This comparison checks the independent CPU arithmetic, the row ordering and the correspondence of the scores to the actual verifier inputs.

The CPU barrier and shuffle emulator reproduced 29,184 tile outputs across all nine shape and split configurations, including a partial key boundary. The owner-run hardware screen then validated full coarse scores, freshly selected top-2048 IDs and fine scores per row against the CPU reference. Each timed pair starts with a new coarse launch, followed by shared16 selection and a fresh fine launch. No candidate reuses another query's scores, shortlist or prepared activations. The same key bytes may be loaded once within one lane's run. Fine outputs overwrite the first M × 16,384 words of the original coarse array. Checks cover the surviving coarse tail, both external canaries, every selected ID and independent pre-fine verification of all coarse words. The 27 comparisons cover 1,107 alternating pairs. See audit.py, audit.log, card.log and card-summary.log.

## Projected paired savings in milliseconds

The first digit specifies lanes per key for coarse, the second for fine. A positive entry is four times the median paired difference. These trials use one actual sparse layer across fixed inputs on a single card.

| Variant | M15 | M20 | M30 |
|---|---:|---:|---:|
| 1/1 | 0.4580 | 0.5114 | 0.8648 |
| 1/2 | 0.4652 | 0.5059 | 0.8561 |
| 1/4 | 0.4288 | 0.4650 | 0.7805 |
| 2/1 | 0.4612 | 0.5483 | 0.8612 |
| 2/2 | 0.4639 | 0.5222 | 0.8332 |
| 2/4 | 0.4327 | 0.5010 | 0.7856 |
| 4/1 | 0.4471 | 0.5433 | 0.7830 |
| 4/2 | 0.4449 | 0.4919 | 0.7880 |
| 4/4 | 0.4175 | 0.4401 | 0.7169 |

The 2/1 variant leads at M20 and is within 0.0040 ms of the best M15 and M30 values. M20 P10–P90 spans 0.473–0.590 ms. The high-traffic M15 shape is below the gate on its own. Card 0 sampled peak 66 °C junction, 55 °C HBM, 0.377 GiB and zero paused time. Peak junction from the in-process guard was 65 °C.

## Integration

Use only packed2_1.patch with M5N_PACKED_SCORE=1. The build sets M5N_SCORE_COARSE=2 and M5N_SCORE_FINE=1. audit-release applied this patch to pristine dd94e7e2 host and build sources in a private directory. Both Q8 and INT8-row host configurations passed syntax checks. The built coarse and fine objects are byte-identical to s2k64.co and s1k128.co, and passed the strict gate with 35 and 48 VGPR and zero scratch. The host scopes the special path to stacked lane verification and run lengths 1 through 3. No attention or serving settings are changed.
