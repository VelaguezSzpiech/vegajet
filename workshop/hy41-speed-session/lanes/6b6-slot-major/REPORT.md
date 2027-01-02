# HY4.1 Phase 6B-6 — slot-major wide decode

**Offline CPU verification: PASS.** Base `36b050697b563ed1b65a71e59ea241e20a972d33`. No device access or execution of the linked engine. No kernels, ABIs, allocation budgets, guard rules or fence windows changed.

For **C=2, M=8, {4,4}**, the real 42-layer builders emit **1,137 packets/rank** with fused queries, versus the supplied 6B-5 count of 2,151 (−1,014, **−47.1%**). Normal internal fences fall **1 → 0**. MRI sampling still needs one internal fence. These are packet counts, not measured GPU performance or numerical parity.

## Counts

Per rank, `packets / normal internal fences / sampled internal fences`. Direct (`VJ_HY41_DIRECT=4`) and screened scans gave identical counts. Excludes stamps and final status copy; normal/sampled windows are 1,400/900. Every pass includes 41 full-width M12 triples (123 packets).

| Slot counts | M | Fused query | Unfused query |
|---|---:|---:|---:|
| 4,4 | 8 | 1137 / 0 / 1 | 1305 / 0 / 1 |
| 1,4 or 4,1 | 5 | 1145 / 0 / 1 | 1241 / 0 / 1 |
| 3,2 | 5 | 1137 / 0 / 1 | 1233 / 0 / 1 |
| 4,4,4 | 12 | 1644 / 1 / 1 | 1896 / 1 / 2 |
| 4,2,1 | 7 | 1652 / 1 / 1 | 1784 / 1 / 1 |
| 3,3,3,3 | 12 | 2151 / 1 / 2 | 2391 / 1 / 2 |
| 2,3,1,3 | 9 | 2159 / 1 / 2 | 2327 / 1 / 2 |
| 2,2,2,2 | 8 | 2151 / 1 / 2 | 2295 / 1 / 2 |
| 2,1,1,1 | 5 | 2175 / 1 / 2 | 2247 / 1 / 2 |

## Warm CPU replay

`build/timing.log`: g++ 13.3, `-O2 -ffp-contract=off`, 101 iterations/rank, fused query. Includes schedule, scalar patches, resident plan patch and layout hit. `check_layout` returned **0.000 µs** without calling the validator on every hit. Sums of per-rank medians are not engine `lists_us`; that metric and silicon parity remain unmeasured.

| Counts | Direct median µs, ranks 0/1/2 | Sum µs | Screened median µs, ranks 0/1/2 | Sum µs |
|---|---|---:|---|---:|
| 4,4 | 30.431 / 27.211 / 30.440 | 88.082 | 26.301 / 30.620 / 26.091 | 83.012 |
| 4,4,4 | 41.211 / 48.161 / 47.351 | 136.723 | 42.161 / 41.291 / 46.501 | 129.953 |
| 3,3,3,3 | 50.521 / 44.681 / 50.291 | 145.493 | 42.760 / 43.801 / 49.661 | 136.222 |

## Correctness audit

- M > 4 launches canonical `base_s + d` rows. The lease, ticket checks, stream events, first-token traces, votes and next DFly anchors use physical launch indices. `native_serve.inc` already passes the entire vote span and trace row through. Rejection advances only the committed frontier; subsequent passes overwrite rejected positions. M ≤ 4 keeps bases-first independent order; solo scheduling is unchanged.
- The former `depth_tile` forced independent attention/invalidated causal mode. `wide_tile` now requires causal mode. Singleton sites use row mailboxes and `rows_split` converts the pick; the scalar first uses local row zero. Non-singletons use RMQ, RMC window and RMP private gathered regions. Only read-side scan/merge/gather use batched independent forms; direct scan shares historical keys. One causal store and pack per tile/sparse layer, never independent writers to the same pool.
- `far::patch` receives local row `r` with unshifted inboxes. `stage_pos(start+r,r) = start%4+r`; solo has two staging tiles, and wide proposals and engine checks enforce `start%4+n ≤ 4`. Global scratch (including Engram sync) uses `base+r`; KV follows the leased home.
- T=2/3/4: HC issues `84T` exchanges in 3, then 40×2, then 1 per tile, wrapping 65535→2. Split uses `(layer*T+t)&1` for `41T` pairs. Sparse layers 0 and 1 issue together per tile (banks 0,1); the rest use `(done*T+t)&1`, giving `12T` alternating pairs. A completed intervening exchange requires peers to have entered it and retired the previous consumer before bank reuse. Ragged widths change only the local rows. All ranks matched issue boundaries and peer addresses/tags/banks.
- The layout key encodes count, homes, local indices, direct mask, singleton relay and causal mode. Cold plan compilation checks the scalar patch schema, packet metadata and all argument bytes against the cold tiles and rebuilt expert triples. Unknown dynamic forms fail closed to guarded merges.

## Verification

- `build/hy41_flash` compiled and linked with C++20, `-O2 -ffp-contract=off -DHY41_WITH_PROMPT`. `build/final-engine.log`.
- ASan+UBSan, no recovery, `ASAN_OPTIONS=detect_leaks=1`: `test_hy41_wide_step` passed 123 wide rank/configuration cases (10 shapes × 2 scan modes × 2 query modes × 3 ranks, plus mixed scan/relay/touch), legacy fallback, SynthGuard, stream and rollback checks. Five cold comparisons per case, **615/615 byte-identical** including tag wrap. `build/final-test.log`.
- Sanitized `test_hy41_wide_spec`: **248,656** mixed outcomes plus EOS, replan, limits, stale and invalid completions. RMP plan: 162 row arguments; copy draft: 20,000 texts, zero wrong. `build/spec.log`, `build/extra.log`. Release launch cache regression: 4,268,332 launches, zero differences (`build/cache.log`).
- `git diff --check 36b0506`, `git apply --check` against archived base files, cached forward and working-tree reverse checks passed. Patch: `6b6-slot-major.patch`.
