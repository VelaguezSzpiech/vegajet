
## astra2 Round 1 target-row traces

- Short context: `/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/traces/targetrows1.p1200.tsv`. Rows 2,3,4,5, arm 0, eight complete samples each. r3 attention baseline, source 0e1cbfe; not combined d3/r3/c17. `work/check_trace.py` passes (32 steps; all three cards; 38 csa_rows launches/card/step).
- The producing run ended rc=1 AFTER these traces because single-reference suppression needs two arms. No 1M data from targetrows1; do not treat it as a successful complete run or a correctness comparison.
- Corrected targetrows2 is queued with two identical r3 control arms. Long-context paths will be added after completion and validation.

### Completed targetrows2 (rc=0)

- `/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/traces/targetrows2.p1200.tsv`
- `/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/traces/targetrows2.p1047856.tsv`
- Rows 2/3/4/5, arms 0 and 1 are identical r3 controls, eight samples per width per arm. Both files pass `r2/work/check_trace.py`: 64 steps each, all three cards, 38 csa_rows launches per card per step. 134,368 / 147,424 packets. All 16 arm-1/arm-0 width-position repeatability verdicts across self and comparison pass; final comparison PASS.
- Actual far position 1047856 preserves the runner's 128-row window slot; repeated-real-row KV fill, not natural long-prompt quality. Source 0e1cbfe, attention r3 ON, dense d3 and gu_deal c17 NOT included.
- Full run `/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/cards/targetrows2.log`; coverage `r2/work/check-targetrows2.json`. Local replay `r2/replay_screen.py --trace PATH --context N --dag r2/work/dag_r3.py`, default arm0. This run is diagnostic and supplies no new speedup claim.

### Round4 control1: single-copy p8, identical one-row arms

- `/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/traces/control1.p1200.tsv`
- `/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/traces/control1.p1047856.tsv`
- Immutable d6cc546e build hill2; p8 present once, same masks for both arms, r3 inactive at one row. Eight complete traced samples per arm/context, all three cards; all16 launch lists within each context identical per card. Reader: r2/work/control_read.py; coverage and timing summary: control1-result.json; counts: control1-launch-check.json.
- rc0, output comparisons exact. Twenty untraced paired observations/context; arm0-minus-arm1 median+0.2315ms short,-0.0320ms far. No speed claim; tests whether hill2's unchanged-control drift persists. Far context repeats real rows, not a long-prompt quality test.
