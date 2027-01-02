# Offline Preinstallation Delta Audit (`deploy-delta`)

- **Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only, read-only on `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, and `R=/srv/dev-bulk/builds/m5n/release`. No execution of `deploy.py`, live clients, `gpuq`, builds, network, GPU, or launchers.
- **Prior PASS reviewed:** [deploy-review/RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-review/RESULT.md) (`157 PASS, 0 FAIL` via [verify_audit.py](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-review/verify_audit.py)).
- **P0 count:** `0`
- **P1 count:** `0`
- **P2 count:** `5` (non-blocking hygiene/hardening notes below)
- **Deliverables & verification logs:**
  - [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-delta/RESULT.md) (this report)
  - [verify_delta.py](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-delta/verify_delta.py) (strictly read-only offline verifier)
  - [verify_delta.log](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-delta/verify_delta.log) (`48 PASS, 0 FAIL`)

---

## Delta Scope Verified vs `B/final/baseline-audit/`

Only the following files changed relative to [baseline-audit](file:///srv/dev-bulk/builds/m5n/fast/final/baseline-audit):

1. [deploy.py](file:///srv/dev-bulk/builds/m5n/fast/final/deploy.py) (`sha256: b6fe3c35b73e4252a32657bddca4626c839cb7856749d26ffef391945b8e6463`, vs baseline `5148cf487a74ef4a73ccb836a33cc6bce48fc0da9f77f61551254a60c9c970b3`) — hunks match [delta.diff](file:///srv/dev-bulk/builds/m5n/fast/final/delta.diff) (`41` lines) byte-for-byte (only `---`/`+++` path prefix differs).
2. [docs/SWARM.md](file:///srv/dev-bulk/builds/m5n/fast/final/docs/SWARM.md) (`sha256: 6ca83edcd00880c7ed03b52122225a17ce4a25c0a1af24a4c0264ba565547005`, vs baseline `78a18f8245d0a74738b1131d1d2097235261f92009ee578532e7d0e363bcf5c8`) — line `39` only (clarification only). Note: `delta.diff` covers `deploy.py` only; `SWARM.md`, `inputs.json`, and `approved.sha256` were diffed directly against `baseline-audit/`.
3. [docs/inputs.json](file:///srv/dev-bulk/builds/m5n/fast/final/docs/inputs.json) (`sha256: a49fbd9d60d59940dac309008f936b436fdf6074e72b1b0135cfdb1dd661f163`, vs baseline `61395cd2b6a266e5db78551c4e95bcf12769d2fb4e3cba96d64e28cbe2c8c975`) — `docs/SWARM.md` entry updated; other `4/5` entries unchanged; `5/5` match on disk.
4. [approved.sha256](file:///srv/dev-bulk/builds/m5n/fast/final/approved.sha256) — `3/11` entries updated (`deploy.py`, `docs/SWARM.md`, `docs/inputs.json`); other `8/11` entries unchanged; `11/11` pass `sha256sum -c`.

`baseline-audit/{deploy.py,SWARM.md,inputs.json}` all match `baseline-audit/approved.sha256`.

---

## Audit Checks by Area

| Area | Status | Concrete Evidence |
| --- | --- | --- |
| **Client digest binding (`deploy.py:100-101`)** | **PASS** | `assert reg['clients'][name] == dict(path=str(f), sha256=sha(f)), name` checks exact dict equality (`path`, `sha256`, no extra/missing keys) for both `unchanged` (`R/src/tools/m5n/nano_delegate.py`, `sha256: e652bca9ec12...`) and `staged` (`B/final/t4/client/nano-delegate`, `sha256: 353d413a6071...`). Matches `regress.py:11-12` CLI args and `legacy_regression_driver.py` report builder. Simulated checks confirm exact match accepted and tampered `sha256`, wrong `path`, or extra key rejected. |
| **Report schema (`protected3254e2a4/report.json`)** | **PASS** | `B/final/legacy/runs/guardedt4/report.json` is absent as expected (pending by design; not waited for). Checked [protected3254e2a4/report.json](file:///srv/dev-bulk/builds/m5n/fast/wave-3/legacy/runs/protected3254e2a4/report.json): `verdict=='PASS'`, `sizes==[8, 9, 10]`, `profile=='q8'`, `set(results)=={'batches', 'slot_isolation', 'failures', 'lease', 'status'}` all `ok: true`, and `clients.{unchanged,staged}` each have exact keys `{'path', 'sha256'}` (64-char hex). Live `R/src/tools/m5n/nano_delegate.py` matches `protected3254e2a4`'s `unchanged` digest. |
| **Own golden lease check (`deploy.py:110-112`)** | **PASS** | Safely parses `GRANT ` line with `ast.literal_eval`. Verified [logs/golden-q8.log](file:///srv/dev-bulk/builds/m5n/fast/final/logs/golden-q8.log) has exactly `1` `GRANT ` line parsing to `id='52f7cff72e574516be31b3891e8dcdbf'`, `uid=1000`, `state='reserved'`, `cards=[0, 1, 2]`, `power_cap=175`, `mclk_mhz=1140`. Source inspection of `/srv/dev/projects/gpuq-coordinator/broker.py:147-167, 779-787` confirms `gpuq status` returns `mode` and `jobs` list with `id`, `uid`, `mask`, `state`, `created`, `changed`, `cards`. `deploy.py:111` requires `mode=='managed'`, `len(status['jobs'])==1`, `status['jobs'][0]['id']==lease['id']`, and `HOLD:` absent. Fails closed if the golden lease ended or another job is present. |
| **Reviewer gate (`deploy.py:104-106`)** | **PASS** | Adds `'deploy-delta'` to `['deploy-review', 'deploy-delta', 's4clientfinal', 'afinal']`. Prior three `RESULT.md` files (`deploy-review`, `s4clientfinal`, `afinal`) all pass the literal guard check; `spec5/decision.json` has `"decision": "DROP"`. |
| **Signal blocking (`deploy.py:176-180`)** | **PASS** | Wraps `do_install(items)` (not `--plan` or `validate()`) in `signal.pthread_sigmask(signal.SIG_BLOCK, {SIGINT, SIGTERM, SIGHUP})` with `finally:` restoring `blocked` via `SIG_SETMASK`. Addresses the interrupt window during `swap()`/rename/rollback while keeping pending signals deferred until rollback or commit finishes. Subprocesses called inside `do_install()` are bounded local checks (`gpuq` client socket timeout `30` s; `sha256sum`; `ras-check`; `protect`). |
| **Docs parity (`docs/SWARM.md:39`)** | **PASS** | Replaces *"Pi and ordinary HTTP clients use whichever profile is running, so check first."* with *"Unpinned Pi accepts either golden service. Pin the profile and weights explicitly for Fast and staged services. HTTP callers should always check the resident model first."* Matches [t4/client/pi-nano](file:///srv/dev-bulk/builds/m5n/fast/final/t4/client/pi-nano#L31-L43) (`actual not in ("q8", "turbo")`) and [t4/client/nano-swarm.ts](file:///srv/dev-bulk/builds/m5n/fast/final/t4/client/nano-swarm.ts#L59-L63) (`selected !== "q8" && selected !== "turbo"`). |
| **Syntax & checksums** | **PASS** | `deploy.py` passes `ast.parse`. `approved.sha256` `11/11` OK. `docs/inputs.json` `5/5` OK. |

---

## P0 Findings

None.

## P1 Findings

None.

## P2 Non-Blocking Hygiene / Hardening Notes

1. **`deploy.py:110` leaves the log file handle to GC and takes the first `GRANT ` line.** `(w/'logs/golden-q8.log').open()` is not in a `with` block, and `next(...)` returns the first `GRANT ` line (which fails closed if an older run were ever appended). Both are harmless on a single-run log under CPython.
2. **`deploy.py:111-112` checks `cards`/`power_cap`/`mclk_mhz` on the parsed `GRANT` dict rather than `status['jobs'][0]`, and does not check `uid`/`state`.** Since `id` is a `UNIQUE` UUID assigned when the broker grants the job (`state=='reserved'`) and `golden-q8.log` is `0600`, this is defense-in-depth only.
3. **`guardedt4/report.json` does not record the broker lease UUID.** `legacy_regression_driver.py` records `caller_lease_env` (`present`, `valid`, `raw`, `end_ms`, `remaining_ms`), not `lease['id']`, so `guard()` binds `golden-q8.log` to the live `gpuq status` job rather than directly to a UUID inside `report.json`.
4. **`deploy.py:178-179` blocks `SIGINT`/`SIGTERM`/`SIGHUP` across all of `do_install()`** (including `guard()` and `shutil.copytree`), slightly wider than just the rename/swap/rollback window. All invoked helpers are bounded local calls.
5. **`docs/SWARM.md:39` conservative wording on weights.** Says *"Pin the profile and weights explicitly for Fast and staged services"*; in code (`pi-nano:40`), `weights` defaults to `original`, so omitting `--heretic` works for original weights and only rejects mismatched `heretic` servers.

---

## Verification Summary

Executed strictly offline with `VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/srv/dev-bulk/builds/m5n/fast/agents/deploy-delta/tmp`:

- `python3 -B /srv/dev-bulk/builds/m5n/fast/agents/deploy-delta/verify_delta.py` -> `SUMMARY: 48 PASS, 0 FAIL` ([verify_delta.log](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-delta/verify_delta.log)).
- `sha256sum -c approved.sha256` (in `B/final`, read-only) -> `11/11 OK`.
- No files outside `/srv/dev-bulk/builds/m5n/fast/agents/deploy-delta/` were created or modified. No performance claims are made.

VERDICT: PASS
