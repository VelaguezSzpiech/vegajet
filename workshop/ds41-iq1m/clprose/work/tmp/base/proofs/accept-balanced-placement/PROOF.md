# Proof: accept-balanced-placement (equal-domain-weight placement, fit weight 0.5)

## Problem
Cycle 4 (`c4_genplace_p2c1`, `accept-general-placement`) showed a fit-heavy placement (fit-prose + fit-code + qual6 raw counts) cuts held-out cold misses strongly (code1 skip `93->4`, `10.051->8.466 ms/tok`; prose_p512 `167->90`, `11.267->10.866`) but regresses short-story prose2 (`1163->2065` misses, `16.465->19.246 ms/tok`), because raw counts over-weight fit-prose/fit-code (2,500 tokens each) against 6-domain qual6 (~800 tokens/domain) and double/triple misses on thinking/tool-calls/maths.

## Selected structure (CPU sweep over 12 fit weights, 10 traces)
Normalized per-token frequency for each source: `w * counts(p) / total_picks(p)` with qual6 six domains at weight 1.0 and fit-prose/fit-code at weight `w`. Chosen `w=0.5`, 12,620 resident experts in `79,830,190,080 B <= 79,834,521,600 B` (`S315_draft240GiB_bal_w05.place`):
- held-out test-prose `3.95->2.32%` miss, test-code `2.48->1.04%`;
- qual6 domains keep old coverage: q6-prose `.19->.22`, q6-code `.69->.66`, german `.19->.22`, maths `.26->.27`, thinking `.39->.50`, tool-calls `.32->.45` (vs GEN_ALL_P3 thinking `1.07`, tool `.76`, maths `.48`, german `.30`);
- `ram_tier.replay` copy_us_mean: test-prose short `507.9->449.9` (`-0.35 ms/M6`), full `1288.9->926.6` (`-2.17 ms`); test-code short `330.6->248.9` (`-0.49 ms`), full `969.7->403.9` (`-3.39 ms`).

## Forecast
Conservatively 400 us per 6-row step (short-context replay delta average `419 us/step`; full-context `1.55-2.43 ms/step`), zero kernel/rounding change, exact values.

## CPU check (`accept/work/cpu_balanced_placement.log`)
PASS placement integrity/capacity/dry-run (`DRY_RC=0`, `experts=12620 resident`), PASS held-out replay on test-prose/test-code at ctx=0 and 1M context, PASS 10-trace miss table.

## Card check
Quiet nvme2n1 mega12 3-card run on `prose_p512,prose2,code1`, arms 5/12, N=96 vs `c3_engram_p2c1_m12`/`c2_v3_engram_m12` (old) and `c4_genplace_p2c1` (fit-heavy). Refuted if prose2 still loses >3% tok/s or held-out gains vanish.
