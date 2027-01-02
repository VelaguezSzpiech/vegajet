# Track 3 Final Re-Review (`afinal`)

**Mode:** Read-only offline static analysis (`VJ_ALLOW_GPU=0`; no build, training, network, GPU, tests, or log dumps).  
**Scope:** Uncommitted Track 3 changes in `/srv/dev/projects/m5n-fast` (`P`), scale API in `tools/m5n/nano.py` and `tools/m5n/nano-fast`, and timing/parity logic in `/srv/dev-bulk/builds/m5n/fast/path-a/analysis.py` against [acheck/RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/acheck/RESULT.md).  
**Verdict:** `VERDICT: PASS` — **0 P0, 0 P1, 7 P2** (minor hygiene/validation items only).

## `acheck` Resolution & `jointPathA` Impact

| `acheck` item | Status in `P` | Impacted `jointPathA`? |
|---|---|---|
| **P1 #1** `observe` gated on `check_raw` / `save_raw` | **RESOLVED** — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4431-L4443) gates the loop on `if(!in)` and keeps `e.first_split` gated on `e.check_raw`. | **No on reported TTA.** Note pre-fix diff actually gated on `if(e.check_raw)` only (so `m == 0` dropped `step()` tokens), but `analysis.py` skips `m == 0` (`if not r['m'] or mask: continue`), and in [jointPathA.plan](file:///srv/dev-bulk/builds/m5n/fast/bench/jointPathA.plan) 0 drafted arms lack a preceding matching raw key (`suite, stop, name, c, exact, transport, mass, concise`). |
| **P1 #2** `std::array<..., 10>` indexed by `i` | **RESOLVED** — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4273-L4274) uses `std::vector` sized to `reqs.size()`, accessed only when `!in` (constant `reqs.size()`). | **No** (`c` ∈ `{1, 2, 4}`). |
| **P1 #3** Lease refusal (`first == -2`) leaks `thoughts.enabled` | **RESOLVED** — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4367-L4375) clears on `start` before `prefill_lane`, enables only when `first >= 0`, and clears on `result()` ([L4540](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4540)). | **No** (no `--serve` lease refusals). |
| **P1 #4** `op == "answer"` rejected on 1M `shared_view` | **RESOLVED** — [m5n_fast_bench.inc](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_bench.inc#L154) allows `op == "answer"`. | **No** (`jointPathA.plan` has no `shared` op). |
| **P2 #1** `cohort_start` / `--draft-test` hygiene | **RESOLVED** (minor residual `0.000000` ambiguity) — [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4514-L4519) resets `cohort_start` after warmup/raw pre-pass and clears `visible_ms`/`thought_open` when `test`. | **No.** |
| **P2 #2** `parse_serve` sci notation / float-rounded `> 1` | **RESOLVED** — [m5n_serve.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_serve.hpp#L113-L129) updates the comment and parses in `double` via `std::from_chars`, rejecting `1.0000001`, leading zeros (`01`), trailing dots (`0.`, `1.e-6`), negatives, non-JSON prefixes, and float underflow (`1e-100`). | **No.** |
| **P2 #3** `greedy` key float truncation / `verify lowrank` `protected_lanes` | **RESOLVED** — [m5n_fast_bench.inc](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_bench.inc#L195) uses `std::bit_cast<uint32_t>(strength)`; [L308](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_fast_bench.inc#L308) applies `protected_lanes&(1u<<i)`. | **No** (plan uses only `0`/`0.85` and `protected_lanes=0` on all 16 `verify lowrank` arms). |
| **P2 #4** `bool enabled` shadowing / trailing unclosed `<think>` | **Shadowing RESOLVED** (`tracked` in [m5n_concise.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_concise.hpp#L115)). Unclosed prompt `34` remains open (see P2 #7). | **No** (`nano.py:57` closes unclosed assistant `[THINK]`; plan prompts end at `[/INST]`). |

*Note on timing:* `B/path-a/build-bench.log` (03:07) and `B/jointPathA.sha256` (03:09) precede the 03:16–03:17 source edits in `P`, so `jointPathA` ran on the pre-fix binary; per the table above, none of the fixed issues invalidate its `m > 0` measurements or parity checks.

## P0
None.

## P1
None.

## Remaining P2 Issues

1. **Unmatched concise metadata fingerprint in `nano.py`** — [nano.py](file:///srv/dev/projects/m5n-fast/tools/m5n/nano.py#L144)  
   `/v1/models` advertises `"fingerprint": "5cce50507472f7c6"`, which does not match the pinned safetensors SHA-256 prefix `"96f2893034c59200"` in [m5n_concise.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_concise.hpp#L18) and has no other reference in `P/`.
2. **No startup capability check for `M5N_CONCISE`** — [nano-fast](file:///srv/dev/projects/m5n-fast/tools/m5n/nano-fast#L55), [nano.py](file:///srv/dev/projects/m5n-fast/tools/m5n/nano.py#L183), [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L5421)  
   `nano-fast` passes `--concise-scale "$4"` unconditionally, and `VJ_M5N_READY` emits no `concise` flag; against a non-concise binary, startup succeeds and requests with `concise_scale > 0` fail per-request (`unknown key concise_scale`) with HTTP 503.
3. **Sub-float-range `concise_scale` passes Python validation** — [nano.py](file:///srv/dev/projects/m5n-fast/tools/m5n/nano.py#L112-L115), [nano-fast](file:///srv/dev/projects/m5n-fast/tools/m5n/nano-fast#L25-L30)  
   Positive values like `1e-100` pass Python `[0, 1]` checks and are rejected later by C++ `parse_serve` (`concise_scale below float range`, returning HTTP 503 rather than 400).
4. **Minor `nano.py` alias/CLI hygiene** — [nano.py](file:///srv/dev/projects/m5n-fast/tools/m5n/nano.py#L125), [nano.py](file:///srv/dev/projects/m5n-fast/tools/m5n/nano.py#L511)  
   `"nano-" + str(alias)` forms `"nano-None"` when `profile` is `None` (blocked by `default is None`), and `main()` accepts `--concise-scale` on non-`FAST_PROFILES` (`q8`/`turbo`) when `--independent` is set.
5. **`analysis.py` exits 0 on non-empty `problems` & minor assertion gaps** — [analysis.py](file:///srv/dev-bulk/builds/m5n/fast/path-a/analysis.py#L106-L137)  
   Timing/parity math matches the engine and plan (`cohort_start` for `first`/`total`, `decode_start` for `wall`, exact drafted-vs-raw and `turbomix` lane-isolation comparisons, `89` arms / `6` direct / `20` matched / `12` recall entries, `640/640` teacher row identity). However: `problems` (mismatches, recall misses, empty, bad TTA, latency regressions) is printed/saved without failing the exit code; `'0 errors' in text` matches `'10 errors'` as a substring; `TURN_READY` asserts `<= 118` globally instead of `<= 116` for `answer`; and `len(a) == 89` plus `thermal pause_ms= == TURN_READY` assume zero `reverse` replays.
6. **`answer_parts` vs `observe` on non-standard `<think>` sequences** — [nano.py](file:///srv/dev/projects/m5n-fast/tools/m5n/nano.py#L63-L69), [vj_m5n_engine.cpp](file:///srv/dev/projects/m5n-fast/tools/m5n/vj_m5n_engine.cpp#L4275-L4279)  
   `answer_parts` splits only on an initial `[THINK]` and first `[/THINK]`, whereas `observe` tracks `34`/`35` transitions; identical for standard single-thought outputs, divergent if visible text precedes `[THINK]` or multiple `<think>` blocks occur. `ANSWER 0.000000` also remains ambiguous without `analysis.py` context (`ended`/`body`).
7. **Assistant/raw prefill ending with unclosed `<think>` (`34`)** — [m5n_concise.hpp](file:///srv/dev/projects/m5n-fast/tools/m5n/m5n_concise.hpp#L102-L110)  
   `State::start` initializes `c.history` to `{0}` without scanning prompt tokens (safe under `nano.py`, which closes unclosed assistant `[THINK]`; relevant only to raw `--serve` continuations).

## Verification
- Static read-only review of `git diff` in `P`, `vj_m5n_engine.cpp`, `m5n_fast_bench.inc`, `m5n_serve.hpp`, `m5n_concise.hpp`, `m5n_concise.inc`, `m5n_request.hpp`, `m5n_lane_sched.hpp`, `nano.py`, `nano-fast`, `test_m5n_concise.cpp`, `test_m5n_nano.py`, `B/bench/jointPathA.plan` (parsed programmatically for pairing/counts/no-`shared`/c∈{1,2,4}), `B/path-a/analysis.py`, `B/path-a/plan.py`, `B/path-a/wave.json`, and `B/agents/acheck/RESULT.md`.
- No files under `P`, `B` (outside `agents/afinal`), or `R` were modified. Output written solely to `/srv/dev-bulk/builds/m5n/fast/agents/afinal/RESULT.md`.
