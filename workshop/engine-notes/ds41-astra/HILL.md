# Hill integration — measured, acceptance failed; not promoted

Round3 `hill2` returned0 with every output comparison bit-exact at1,200 and actual1,047,856 tokens, rows1–6. **The fixed acceptance reader rejects the run:** the unchanged one-row control at1M drifted0.5225ms, above the predeclared0.300ms limit. Timing variability or arm bias is unresolved. Do not treat this as an accepted hill or relax the threshold.

Tested source: `d6cc546e0cdc70a323e3890ce12e08cf84e4aac2`, branch `iq1m/astra-r2`, source `/srv/dev/projects/ds41-iq1m/astra2/src`, immutable build `/srv/dev-bulk/builds/ds41-iq1m-astra/r2/work/b/hill2`. It combines c687e209, attention r3 `0e1cbfe`, dense p8 `d1fa21af`, and the benchmark prompt-fill correction. That correction now works on real cards. Evidence/report commit: `421235fd`; its experimental kernels are not in the tested build or enabled by runtime dispatch.

Both measured arms use single-copy p8 (`VJ_IQ_DENSE_P8=1`). Arm1 enables r3 only for rows2–5; rows1/6 are duplicate controls. No second weights copy. Six timed pairs per shape.

| Context | Rows2/3/4/5 paired median savings, ms (MEASURED) | Draft-mix saving, ms (DERIVED) |
|---|---|---:|
|1,200|0.958 /0.930 /1.0865 /2.3435|1.113358|
|1,047,856|1.111 /1.956 /2.008 /3.6555|1.933189|

These are **observations from a rejected run**, not an accepted combined speedup over staging. The mix weights are9/20/12/8/4 for rows2–6, with zero gain credit for the unchanged six-row control. Every enabled-width timed pair is positive. Long KV repeats real rows; this is not a long-prompt quality test. Duplicate one-row drift: -0.2165ms short,-0.5225ms far; six-row drift0.063/0.0255ms. No sample was removed by the reader.

Evidence: `r2/work/cards/hill2.log`, `r2/work/hill2-result.json`, `r2/src/proofs/hill-p8-r3/ROUND3.md`, `r2/RESULT.md`. Proof `hill-p8-r3` and reader `r2/work/hill_read.py` remain unchanged. Failure explained via card.sh; loop CARD/LEARN recorded. No pending Astra2 GPU job remains. A repeat needs the unchanged-control bias resolved first; no promotion yet.

Upstream components were measured separately: r3 draft-mix savings1.11ms short/2.26ms far (six rows short missed its rule); dense p8 dmodel2 gives0.898ms short/0.827ms far, and dmodel256 gives0.954ms at256K. These separate results must not be added as a measured combined gain.

Ranking traces: `TRACES.md`, targetrows2, r3 but no p8 or c17. New round3 CPU screens:29 exact comparisons of8 compiled modules, no stable gain; `r2/src/proofs/astra2-round3-cpu/REPORT.md`.

Switch allocation corrected by clrace3 at02:02: downtoks is bit36 (0x1000000000), not bit53. This integration uses bit53 for csarows and bit63 for densep8 dual-copy mode; downtoks has not been merged here.

## Round4 identical-control diagnostic (not a promotion)

control1, immutable d6cc546e/hill2, rc0 and all output comparisons exact. Single-copy p8, identical one-row masks only;20 retained untraced pairs per context,8 traced samples per arm. Paired arm0-minus-arm1 medians: +0.2315ms at1200 and-0.0320ms at1047856, both inside the unchanged0.300ms control limit. All16 traced steps within each context have identical launch lists on each card. No persistent arm1 slowdown reproduced. This does not retroactively pass hill2 or prove the old drift's cause. Next integration comparison must still pass the original full acceptance reader.

Evidence: r2/work/cards/control1.log, control1-result.json, control1-launch-check.json; trace paths in TRACES.md. No candidate active and no new hardware speedup claimed. Current CPU screen is checkpointed on approved simulator d6476e8ccf61:3 exact cases complete,21 pending, no active Astra2 jobs; old09048 timings are superseded. Resume instructions: r2/work/downlook/RESUME.md.

## Round5 full repeat: exact, acceptance FAILED again

hill3 (d6cc546e/work/b/hill2) completed rc0 on all three cards; every output comparison exact. The original fixed reader rejects the1M two-row paired range (minimum-1.677ms) and six-row duplicate median drift0.319ms >0.300ms. No sample removal or threshold change. This second completed speed attempt does not promote the integration; do not retry the same proof identically.

Observed paired draft-mix savings1.221491ms short/2.048689ms far are DERIVED from MEASURED pairs in a rejected run. They are not an accepted speedup. The coordinator's HANDOFF entry calling the combination HILL after control1 is separate from this lane's unchanged acceptance verdict; neither diagnostic control1 nor pooled observations retroactively passes hill2/hill3.

Evidence r2/work/hill3-result.json, r2/work/cards/hill3.log, r2/src/proofs/hill-p8-r3/ROUND5.md. No GPU job remains. New CPU Down work is checkpointed with21 unvalidated cases, resume r2/work/downlook/run_round5.py. No experimental runtime dispatch.

(02:35, coordinator) NEW, KEPT: clctx idxscan + idxcut (7b6b6489, mod/r5), whole model, bit-equal: at 1M 1.06 ms at one row, 2.17 ms over the draft mix; nothing at 1,200. clctx is merging it onto 288ca59e (csarows + dense p8). Do not merge it a second time; base new forecasts at 1M on it.

(02:48, coordinator) prose1 MEASURED in the running draft loop on real prose: csarows + dense p8 92.6 -> 100.4 tok/s, words equal; bit comparison done at one of two places. Base with everything: clrace3 c53db64a (adds gu_deal, down_toks, still off), clctx adds idxscan + idxcut on branch iq1m/clctx-all.

## Astra2 Round6 (no hill change)

Completed45 new CPU comparisons, all exact; full-strip/compact/half Down and cooperative dense structures slower. Dense grouping2 isolated<=0.284us gains with other-shape regression are not a pass gain. Expanded one-card exactness down-exact-r6 rc0:420 cases/12,902,400 elements, no timing. No speed promotion or runtime dispatch change. Evidence c32caac6, r2/RESULT.md; all pending Astra2 CPU sweeps completed and no owned job remains. New whole-pass ranking must include the accepted index update above.
