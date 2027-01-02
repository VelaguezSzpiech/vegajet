# Coordinator only — deep screen, offline candidate, not installed

**Parent bab54646**, `f2f6a08e` + proof `47190ac1` only. No copy-index change for this test. Requested decision: can the same exact verifier save 300 µs per complete 4-row pass at 980K without losing raw? Simulation gives 487 µs, raw 46 µs, not measured speed. Only starts at 655360. No positive call from a 200K or 8K run.

From `spf/src`, `TMPDIR=$DEV_BULK/builds/hy41/s1227b/spf/tmp python3 -B ../../card_gate.py spf hy41-deep-screen` PASS. `spf/work/{cpu.log,sim.log}`; `sprint-1227b/patches/F-01-screen.md`. No device access by F. Use normal authorized, monitored exact screen then paired speed route only, `hy41-deep-screen` proof. No alternate launcher, bypass or reuse of expired approvals. Full deep runs need new coordinator admission/time; if unavailable defer.

For **a new private staged copy** `$B` of the M3 runtime, NOT prod/live, installed runtime or a link into them, artifacts ready (never run by F):

```bash
F=$DEV_BULK/builds/hy41/s1227b/spf/split2
sha256sum "$F/hy41_flash" "$F/vj_hy41_stripe_index.hsaco"
install -m755 "$F/hy41_flash" "$B/hy41_flash"
install -m644 "$F/vj_hy41_stripe_index.hsaco" "$B/mod/vj_hy41_stripe_index.hsaco"
install -m644 "$F/mod/SHA256SUMS" "$B/mod/SHA256SUMS"
```

Expected SHA256 in order `a9ff2a8477e7e076843e0794395b1ff298d83711717084638e38887e0a835945`, `6620aae0814294bc3a2db210e377934c1ff623f65963e44da4643b03a94a7371`. For offline stand-in `MODINDEX=$F/index_all.txt`. Only in B's Python engine child env add `'VJ_HY41_SCREEN_ROWS': '1'` beside `'VJ_HY41_DIRECT': '4'`; retain all M3 settings. Regenerate hashes, gate and re-audit staging as D requires. Roll back to full M3 (also original stripe module; recompilation changed native scan ISA). Do not use the `$F/mod` symlinks for device staging.

Client after authorized fresh 1,048,576 Q5 uncensored service is up under D's watchdog, for each arm, identical order:

```bash
for n in 64000 200000 1000000; do python3 -B "$B/cert.py" 8100 needle "$n" || exit 1; done
```

First exactness: capture tokenized prompts/history, responses and best-logit hashes. Require 6/6, raw==draft continuation, all IDs/hashes equal matched M3, no errors, no extra allocations beyond policy. Prior M3 980K generated 1035/400/400 IDs. Stop on any difference. For speed use separately approved uninstrumented matched M3/B/M3; compare first answer `MEASURED VERIFY ... rows 4` medians (M3 history 23967 µs), widths 1–3 and raw continuation separately, then actual committed tok/s incl rests. Stop on raw regression or <300 µs M4 benefit. No long-run release without normal full cert, including stock. Short synthetic `deep.py` can only check launch/cells, not a speed or recall substitute.
