Parent 6fb5fba0, b6645990. OFFLINE ONLY, do not integrate. VJ_HY41_WIDTH=1 uses request-local observed verifier costs, committed tokens per full round, discounted accepted-prefix calibration and cumulative confidence within the same skipped-slot cap. Skip drafter for up to three rounds if losing vs raw; periodic exploration; never change forced refresh, exact-copy shortcut, region/tail caps, requested raw, token selection, RNG, rollback, caches or exchange checks. Production is greedy, no sampling.

From spb/src, O=/srv/dev-bulk/builds/hy41/s1227b/spb; export TMPDIR=$O/tmp.
```
g++ -std=c++20 -O2 -I. tests/test_hy41_width.cpp -o $O/width && $O/width
OPENBLAS_NUM_THREADS=1 python3 -B tools/hy41_width_replay.py $O/width ../../mri/1227 ../../ffn/work/verify
VJ_HY41_WIDTH=1 VJ_HY41_FAR_QUERY=1 VJ_HY41_FAR_FAN=1 VJ_HY41_PATCH_CHECK=1 EXTRA='--cache q5' bash ../work/replay_all.sh $O/width-new.log 1048576 sw-bnd:zeros=2047:32: sw-at-7936:zeros=8000:48:
```
PASS 10k randomized histories, bypass/recovery, width-replay.log rc0. policy.log: first halves of contiguous saved reference sequences code/en/de/tool select .80 on all profiles (.40/.60/.80 then .50/.70); this agrees with LEARNED.tsv b-80 (208.2) vs b-70/60/50/40 (207.7/205.3/203.7/202.8). Kept .80. All times below include a per-round residual fitted to actual wall time minus width medians, thus drafter/host AND any unmodelled pacing; not claiming isolated drafter cost.

1M actual profiles: 1034/403=2.566 tokens/round, residual 4244 us, frozen rounds clipped to caps 2/3/4 yield DERIVED 84.77/95.03/102.07 tok/s; 399/224=1.781, residual 3473 us, 80.58/85.84/88.64. Raw 85.1. Not counterfactual trajectories (changed anchors unknown). Last-half held-out reference anchors priced at those two latency profiles, .80 fixed→adaptive DERIVED 90.62→92.10 and 93.96→95.06 tok/s geometric means; 8K 123.37→123.89 and 112.38→112.79. Gains mainly raw skips in German. Not long-context acceptance data: MRI only has 1M aggregate counts, no confidence traces. Too small/uncertain to request separate GPU load. No held-out live evidence to change default. Rollback: unset flag or omit patch.
