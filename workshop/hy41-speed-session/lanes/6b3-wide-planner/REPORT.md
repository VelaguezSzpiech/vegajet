# Phase 6B-3 — wide slot speculation (CPU only)

**GCC 13.3 C++20 ASan + UBSan: PASS.** `6b3-wide-planner.patch` adds only `tools/hy41/slots/serve/wide_spec.hpp` and `tests/test_hy41_wide_spec.cpp` against `4308dcd338c360f46cf2c1ed46fa2ca5f349d763`. `git diff --check` and `git apply --cached --check --whitespace=error` against a temporary HEAD index passed.

Patch SHA-256: `4c4670ece4ad84a46a1e555db4fff90df3fc5b3a33f87eb9350e2c6495f4be48`.

## Owner contract

- `WideSpecPlan::propose(active, context, spec_conf, request, draft)` takes scheduler-ordered `WideSlot` entries. `request(physical_slot)` returns the leased `StreamRequest` by reference. `draft(base_idx, pos, bonus)` returns the engine's `d[]` and `conf[]` in one call. Enable it only for usable anchors. A suffix hit, disabled slot or zero safe depth makes no draft call.
- `rows()` is slot-major for attention, ordered pool writes, and the full MoE list. `base_idx` is the scheduler index, not a row ID. `slot_tiles()[m]` gives the consecutive range; `row(m,d)` maps to its canonical ID. `depth_tile(i)` supplies up to four canonical IDs for gather/scatter; an uneven tile can cross a depth boundary.
- After the fence and cancellation poll, call `plan.commit_wide(results_span, mutable_request, step_ms)` with results in canonical order and the measured proposal-through-fence duration. All TP3 votes are checked before any history append. Only the verified prefix enters history. `last_committed_row[m]` is empty for cancellation; reuse it as a draft anchor only for active requests. `acc_by_depth[d]` counts emitting slots accepting exactly `d` drafts. Unused offers, including cancelled tails, count as rejected.
- The caller retains lease/generation ownership, dispatch and event delivery. This is a standalone host implementation; no live service wiring, device execution, GPU timing or `.hip` changes. Tests use the real suffix matcher and `StreamRequest` with deterministic DFly-shaped offers and TP3 votes.

## Verification

| Active slots | Peak rows | Mixed passes |
|---:|---:|---:|
| 2 | 8 | 576 |
| 3 | 12 | 13,824 |
| 4 | 12 | 234,256 |

All 248,656 combinations passed: independent offsets per slot, every reachable acceptance length, EOS at each reachable row, and in-flight cancellation. Additional checks cover budget/context limits through `kMaxContext`, matching EOS, Engram lags including missing history, confidence gaps and invalid proposals, mixed suffix/DFly, reordering after rollback, stale and duplicate completion, rank ties, and invalid votes on every row/rank. The existing copy-draft test also passed (20,000 texts, 0 wrong).

From `source/`:

```sh
g++ -std=c++20 -O1 -g -Wall -Wextra -Wpedantic -fsanitize=address,undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie -I. \
  tests/test_hy41_wide_spec.cpp -o ../test_hy41_wide_spec
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ../test_hy41_wide_spec
```

Logs: `sanitizers.log`, `build.log` (existing misleading-indentation warning in `core/hy41_room.hpp:29`).

**Repository privacy audit: FAIL, pre-existing.** All 79 working-tree findings in `privacy-final.log` matched HEAD by line number and content; neither added file contributed a finding. The audit skipped history because its configured baseline is absent from this clone. No out-of-scope fixes were made.
