# RESULT — Real Legacy Regression Driver (`batchreal`)

**Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only, zero subagents, zero network, zero sockets/ports, zero GPU/`gpuq`, zero compiler, zero live server or session access.
**Write scope:** `/srv/dev-bulk/builds/m5n/fast/agents/batchreal` (temp files under `tmp/`).
**Verdict:** DELIVERABLE READY (offline mock selftest PASS 14/14; **not** a live hardware/server proof; no performance claims).

## 1. Deliverables

| File | SHA-256 | Purpose |
|---|---|---|
| [legacy_regression_driver.py](file:///srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py) | `737173abc6c38421237fa601e3cc0eabdd65cff47081608bce7fce2bbf6316f7` | Stdlib-only real legacy regression driver comparing unchanged vs staged `nano_delegate.py` on an existing lease (`127.0.0.1:8137`, `q8` or `turbo`). |
| [selftest_driver.py](file:///srv/dev-bulk/builds/m5n/fast/agents/batchreal/selftest_driver.py) | `fbe2faf4491a83b54756e64b30726cd034b601e88dea20b3a0de87915ccba4bb` | Zero-socket, zero-port offline mock selftest (unit tests + end-to-end mocked wrappers around the real unchanged and staged `nano_delegate.py`). |
| [selftest_driver.log](file:///srv/dev-bulk/builds/m5n/fast/agents/batchreal/selftest_driver.log) | `95521759754178bcfe89a92c96e8c9fc68d0946dcd56f1c2d4267e1b5efa3279` | Full selftest output: `Ran 14 tests in 16.830s — OK` (`SELFTEST_EXIT=0`). |
| [USAGE.md](file:///srv/dev-bulk/builds/m5n/fast/agents/batchreal/USAGE.md) | `3e29073627564d1d33e855282b08dda0f42f66194209aec947523edd6c2971ec` | Coordinator runbook, exact CLI commands, completion counts, exit codes, and caveats. |
| [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/batchreal/RESULT.md) | this file | Summary, verification evidence, defects caught, and caveats. |

## 2. Read-Only Inputs Inspected (Only the 5 Authorized Files)

| File (RO) | SHA-256 |
|---|---|
| `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano_delegate.py` | `e652bca9ec122089475508a6e675e7c72fe0bbade6f01f336ac28ad4af006fd2` |
| `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano_delegate.py` | `f33e2aea51b2b53c16e9eddf92e1c90fe56272debd00d871d8cb2065c04ba493` |
| `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano.py` | `4ff376f7d3c2d85c88bdc8aa951b1ca2319ea4d45aa41df08b993b051ff0afa1` |
| `/srv/dev-bulk/builds/m5n/fast/agents/safety/RESULT.md` | `1025be26dd919f88aa1af2309f6df2d027ccb1b7b27e3849ae4b06db369a550b` |
| `/srv/dev-bulk/builds/m5n/release/work/goal130/live/clients.py` | `b75284e94bc8d6c57cfd79a66b487c66add9e7851520b5fcc3a41f7a2b84bbbc` |

## 3. Driver Coverage

1. **`status`**: Checks `--status` and opposite-profile `--status` on both unchanged and staged clients; verifies exact model identity (`id="mistral-5-nano"`, `profile`, `lanes=10`, `context_length=250880`), exact `unchanged` vs `staged` parity, zero session files created, and the real `nano_delegate.py` `--status --turbo` exit quirk (`1` on `q8`, `0` without `--turbo` on `turbo`).
2. **`batches`**: Seeded deterministic generator produces unique per-lane facts (`CODE`, `CODENAME`, `NUMBER`, `CITY`, zero collisions across all sizes `8/9/10`, verified reproducible via `--emit-batches-only`). Runs simultaneous `8`, `9`, and `10` chat batches twice (`turn1` store, `turn2` recall) on both unchanged and staged clients with isolated `HOME`/`cwd`/`XDG_*`/`TMPDIR` and separate sessions. Verifies exit code `0`, reply schema (no `context_length` injected on legacy profiles, no `reasoning_content`/`token_ids` leaked), exact input lane ordering, `finish_reason=="stop"`, usage consistency, turn-2 `prompt_tokens` growth, verbatim recall of all 4 facts, zero cross-lane/cross-batch leaks, session dir/file modes (`0o700`/owner-only), exact SHA-256 session keys, 2-turn/4-turn saved history fidelity, and zero cross-client file modification.
3. **`lease`**: Reports caller `NANO_LEASE_END_MS`, supports optional `--require-lease-env`, `--min-lease-sec` (checked before start and between batch sizes), and `--gpuq-verify`. Tests client-side `NANO_LEASE_END_MS` neutrality on `--status` and live per-lane `fcntl.flock` contention (lane `9` locked with pre-seeded history, batch `[9, 10]` -> exit `1`, lane `9` reports `"already in use"` with history preserved byte-for-byte, sibling lane `10` succeeds).
4. **`slot_isolation`**: Runs an alternate `cwd` probe with the same `--session` name and profile, verifying distinct SHA-256 session key, zero leaked facts from any prior batch, lower `prompt_tokens` than prior turn 2, original session files untouched byte-for-byte, and clean 2-turn `alt_cwd` history.
5. **`failures`** (0 POSTs sent to `127.0.0.1:8137`): Covers profile-mismatch task, `--profile fast --lane 1` (unchanged `argparse` vs staged `ready`/profile mismatch, both exit `2`), `--status` flag conflicts, malformed JSON batch, lane `0`/`11`/duplicate/bool, empty prompt, invalid `--max-tokens`/`--wait`, empty `--session`, empty `--context`, corrupted `<lane>.json` single-lane rejection with byte-for-byte preservation, and locked `<lane>.lock` single-lane rejection with byte-for-byte preservation.
6. **Isolation**: `--work-dir` is required, must be an absolute non-symlink private (`0o700`) directory owned by current uid, and rejects system roots, real `HOME` and its `.local/state/nano-delegate`/`.local/bin`/`.pi`, and all read-only roots (both raw and symlink-resolved). Child env strips proxy/Python vars and `NANO_LEASE_END_MS` (except during the neutrality probe). Invokes scripts with `python3 -B -u` so no `__pycache__` is written to read-only trees.

## 4. Verification Summary

Command:
```bash
cd /srv/dev-bulk/builds/m5n/fast/agents/batchreal && umask 077 && VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 python3 -B -u selftest_driver.py 2>&1 | tee selftest_driver.log
```
Result: **`Ran 14 tests in 16.830s — OK` (`SELFTEST_EXIT=0`)**.

Tests passing in [selftest_driver.log](file:///srv/dev-bulk/builds/m5n/fast/agents/batchreal/selftest_driver.log):
- Pure helpers: batch reproducibility & uniqueness (27/27 unique across all 4 fields), recall & cross-lane leak detection, private `--work-dir` validation (including `Path.mkdir` forbidden on rejected paths, both raw and symlink-resolved), lease env parsing & gate.
- End-to-end mocked driver runs (real `unchanged` & `staged` `nano_delegate.py` wrapped with in-memory `HTTPConnection` asserting target `("127.0.0.1", 8137)`, zero sockets/ports):
  - Full `q8` PASS (exact `112` POST completions: `108` batches + `2` lease-lock sibling + `2` slot_isolation)
  - Full `turbo` PASS (exact `112` POST completions)
  - `--emit-batches-only` byte-identical determinism with zero client invocations
  - `failures` check sends exactly `0` POSTs
  - Fault injection caught cleanly: cross-lane leak, forgotten recall, `alt_cwd` leak, bad `id`/`context_length`/`lanes`/`independent`, profile mismatch, and expired `NANO_LEASE_END_MS` with `--min-lease-sec` (exit `2`, 0 requests)

### Defects Caught & Fixed During Selftest
1. **`failures` on `turbo`**: `empty_session_name` and `empty_context_file` omitted `*profile_cli_flags(profile)`, so on `turbo` they triggered profile mismatch before reaching session/context validation. Fixed in `legacy_regression_driver.py`.
2. **Symlink-resolved read-only root check**: `/srv/dev/projects/m5n-fast` resolves to `$MNT/coding/projects/m5n-fast`. Comparing only `candidate.resolve()` against unresolved `READONLY_ROOTS` allowed a rejected test path `/srv/dev/projects/m5n-fast/foo` to create an empty dir (`drwx------`). **Fixed:** `validate_private_work_dir` now checks both raw and `.resolve()` forms of `candidate`, `READONLY_ROOTS`, `FORBIDDEN_EXACT_DIRS`, and protected `HOME` paths before any `mkdir`. The accidental empty dir was immediately removed with `rmdir` and confirmed absent (`ls: cannot access '/srv/dev/projects/m5n-fast/foo': No such file or directory`), and `selftest_driver.py` now patches `Path.mkdir` to fail on any rejected-path test.
3. **`profile_fast_status` vs `profile_fast_task_rejected`**: Staged `nano_delegate.py --status --profile fast` returns exit `1` (printing model JSON), whereas unchanged returns exit `2` (`argparse`). Switched to `--profile fast --lane 1` so both exit `2` with zero POSTs and verified stderr diagnostics.

## 5. Caveats & Gaps Requiring Live Proof by Coordinator

1. **Offline mock ≠ live proof.** Real Tekken tokenization, live GPU 8/9/10-lane scheduling, prefix caching, and actual model recall/isolation require the coordinator to run `legacy_regression_driver.py` against the live server on `127.0.0.1:8137`.
2. **No live server-side lease expiry.** Neither `nano_delegate.py` nor legacy `nano.py` reads `NANO_LEASE_END_MS` (`FastLease` is `#ifdef M5N_FAST_ARENA` only). The driver tests client-side `NANO_LEASE_END_MS` neutrality, optional `--min-lease-sec` gating, and per-lane `flock` contention, not forced server-side expiry on a shared live lease.
3. **Greedy text equality is informational only** (batch shapes can alter close greedy decisions).
4. **No performance claims.** `wall_ms` is recorded strictly for timeout/operational visibility.
5. **No real clients, ports, servers, `gpuq`, or session directories were touched.** Coordinator owns live launch and proof.
