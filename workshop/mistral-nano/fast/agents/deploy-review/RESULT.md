# Independent Preinstall Offline Audit (`deploy-review`)

- **Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only, read-only on `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, and `R=/srv/dev-bulk/builds/m5n/release`. No execution of `deploy.py`, `golden.py`, `regress.py`, `protect`, any launcher, or any build; no GPU, `gpuq`, network, subagents, or live edits.
- **P0 count:** `0`
- **P1 count:** `0`
- **P2 count:** `6` (non-blocking hygiene/hardening items below)
- **Deliverables & verification logs:**
  - [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-review/RESULT.md) (this report)
  - [verify_audit.py](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-review/verify_audit.py) (strictly read-only offline checker)
  - [verify_audit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-review/verify_audit.log) (`157 PASS, 0 FAIL`)

---

## Scope & Prior Reviews

Audited `B/final/{deploy.py,stage.py,verify-stage.py,golden.py,regress.py,docs/,t4/}`, `B/wave-3/driver/legacy_regression_driver.py`, `P/tools/m5n/nano-fast`, `t4/client/*`, `t4/fast/*`, `t4/swarm/*`, `$HOME/.local/bin`, `$HOME/.agents/skills/nano-swarm`, and `.pi`/`.gemini` across normal, `agy1`, and `agy2` homes. Prior reviews read and confirmed matching `deploy.py:guard()` expectations:

- [s4clientfinal/RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/RESULT.md) — `PASS` (0 P0, 0 P1)
- [afinal/RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/afinal/RESULT.md) — `PASS` (0 P0, 0 P1, 7 P2)

---

## Audit Summary by Area

| Area | Status | Concrete Evidence |
| --- | --- | --- |
| **Immutable golden routes** | **PASS** | `~/.local/bin/nano-swarm` and `nano-swarm-turbo` are untouched symlinks to `/srv/dev-bulk/builds/m5n/nano-swarm{,-turbo}` -> `R/src/tools/m5n/nano-swarm` (both in `PROTECTED.sha256`). `deploy.py:72-80` adds `nano-swarm-golden -> /srv/dev-bulk/builds/m5n/nano-swarm` and asserts `nano-swarm`/`nano-swarm-turbo` remain unchanged (`deploy.py:148-149`). `nano-fast:19-27` rejects bare `nano-swarm`/`nano-swarm-turbo` names (`exit 2`). |
| **Protected file isolation** | **PASS** | All `1737` entries in `B/PROTECTED.sha256` checked: `0` overlaps with any of the `53` unique `deploy.py` target paths or their resolved paths, and `0` protected entries under `B/production` or `B/swarm4/staged`. `git -C P rev-parse nano-swarm-golden^{commit}` matches `3254e2a4`. |
| **Checksums & stage integrity** | **PASS** | `B/final/approved.sha256`: `11/11` OK. `B/final/docs/inputs.json`: `5/5` OK. `B/final/t4/receipt.json`: `943/943` regular files exact set match, `0` bad digests, `6/6` `swarm/bin/*` symlinks match `verify-stage.py` and resolve to `../nano-fast`. `t4/fast/SHA256SUMS` (`9`), `t4/swarm/SHA256SUMS` (`9`), and all 6 per-tier `SHA256SUMS` (`150`–`157` entries each) valid and identical to `B/swarm4/{fast,prod}-{q8,turbo,turbo-max}/SHA256SUMS`. All 6 `vj_m5n_engine` binaries executable (`0o700`) and embed `fast_arena`, `concise_sha256`, `int8_rows`, `tail_permille`, and adapter SHA-256 `96f2893034c59200f943d3805657f2a84f1c17979de5229a387f33af2c01cd01`. All 6 `t4/client/*` and 5 `t4/{fast,swarm}` script/tool files match `P/tools/m5n/` byte-for-byte. Live `B/production/{,q8/,turbo/}SHA256SUMS` valid. |
| **Rollback & atomicity** | **PASS** | `deploy.py:4` refuses `-O` (`__debug__`). `deploy.py:114-163` backs up every overwritten file with SHA-256 verification before renaming `B/production` to `backup/previous-production`, verifies `pending-fast`/`pending-swarm` before and after rename, uses same-dir temp-dir `os.replace` for every file/symlink (`swap()`), acquires exclusive `flock` on `proof/lock`, and rolls back `reversed(changed)` + `reversed(activated)` + restores `prior` -> `prod` and runs `protect` on any `BaseException`. `disk_usage` currently passes (`8.26 GiB` free on `B`, `45.05 GiB` free on `/`). |
| **Profile deployment incl. Pi & homes** | **PASS** | Verified normal `$HOME`, `$HOME/.agui/agui1/home`, and `$HOME/.agui/agui2/home` (the only two `.agui` profiles present). All 3 have `.pi/` and symlink `.gemini/config/skills -> $HOME/.agents/skills`. For each home, `nano-fast` and `nano-fast-turbo` `settings.json` already match `t4/client/nano-fast-settings.json` (`0o600`), and the remaining `10` dirs (`-heretic`, `fast-turbo-max`, `swarm-stage`, `swarm-stage-turbo`, `swarm-turbo-max` + `-heretic`) are absent and queued for `0o600` install — exact match to `pi-nano:54-60` and `nano-swarm.ts:64-67`. Live `nano-delegate`, `pi-swarm`, `pi-nano`, `nano-swarm.ts`, `nano-budget.js`, and `SWARM.md` match git `9e386d40`. |
| **T4 wide staged opt-in only** | **PASS** | `B/swarm4/staged` does not exist yet. All 10 staged launcher symlinks (`nano-swarm-stage*`, `nano-swarm-{concise,turbo-concise,turbo-max,turbo-max-concise}`) are currently absent and target `wide/nano-fast` only after install. `nano-swarm` and `nano-swarm-turbo` remain golden defaults. `profiles.md` and `SWARM.md` clearly mark all new ten-slot variants experimental. |
| **Docs & cross-reference parity** | **PASS** | `docs/nano-skill.md` is `38` lines (`<= 45`), has valid YAML frontmatter, preserves the `nano-bug-hunt` block, and links cleanly to `references/profiles.md`, `/etc/workstation/GPUQ.md`, `/srv/dev-bulk/builds/m5n/SWARM.md`, and `BUG-HUNT.md`. Every backticked `nano-*` launcher and `--profile` option across `nano-skill.md`, `profiles.md`, and `SWARM.md` exists in the installed/planned launcher set and in `nano-delegate`, `pi-nano`, `pi-swarm`, and `nano-swarm.ts`. `docs/profiles.md` accurately states staged Q8/Turbo remain experimental and Max did not meet the target, leaving golden services in place. |
| **Legacy regression & golden harness** | **PASS** | `golden.py` static preconditions pass for both `q8` and `turbo` (matching `nano-swarm`/`nano-swarm-turbo` argv, 3 cards, 175 W, 1800 s, `--stop-on-disconnect`, `session_dir`, `SHA256SUMS`, absent `proof/golden-*.jsonl`). `t4/client/nano-delegate` returns the exact 4-key status JSON expected by `legacy_regression_driver.py:553` on golden `q8`/`turbo`. `legacy/runs/offlinet4/batches` contains the `7` pre-generated batch/manifest JSONs. All 10 Python scripts pass `ast.parse`; `nano-fast`, `pi-nano`, `pi-swarm` pass `bash -n`; `nano-budget.js` passes `node --check`. |

---

## Pre-Install Live Gates Status (Not Required for Offline Audit)

Per task scope, the following live gates are enforced only before `deploy.py --install`:

1. `B/spec5/decision.json` — **present** as of this check with `"decision": "DROP"` (satisfies `deploy.py:103`).
2. `B/final/legacy/runs/guardedt4/report.json` — **absent** (expected pre-install; must be produced via `golden.py` + `regress.py` before running `deploy.py --install`).

---

## P0 Findings

None.

---

## P1 Findings

None.

---

## P2 Non-Blocking Hygiene / Hardening Notes

1. **`deploy.py:100-102` does not bind `guardedt4/report.json` client digests to the staged bundle.** `guard()` checks `verdict`, `run_id`, `sizes`, `profile`, and `results`, but not `reg['clients']['staged']['sha256'] == sha(stage/'client/nano-delegate')` or `reg['clients']['unchanged']['sha256'] == sha(m/'[quote removed]')`. `regress.py` passes those paths directly and `approved.sha256` pins `regress.py`, `legacy_regression_driver.py`, and `t4/receipt.json`, so this is hardening-only.
2. **`deploy.py:109` checks `gpuq status` `mode == 'managed'` without checking `jobs == []`, and `regress.py` tests `q8` only (not `turbo`).** Existing open file descriptors survive `os.rename(prod, prior)` on POSIX, though running `--install` when `gpuq status` shows no active `nano-fast` job is cleaner. Optional `turbo` legacy regression coverage can be run alongside `q8` if desired.
3. **`deploy.py:29, 143, 155-158` minor rollback/mode polish.** `swap()` runs `os.replace(z, f)` before the caller executes `changed.append(f)`, leaving a tiny signal window; rollback `f.unlink()` leaves newly created empty parent dirs (`references/`, `nano-*/`) behind (harmless on retry); and `mkdir(mode=0o700)` creates `~/.agents/skills/nano-swarm/references` as `0o700` while `profiles.md` is `0o644` and sibling skills use `0o755`/`0o775` (fine for single-user `user`).
4. **`stage.py:42-45` / `verify-stage.py:29-31` populate 6 symlinks in `t4/swarm/bin/`.** The 4 extra aliases (`nano-swarm-stage-concise`, `nano-swarm-stage-turbo-concise`, `nano-swarm-stage-turbo-max`, `nano-swarm-stage-turbo-max-concise`) are absent from `swarm/bin/` though `deploy.py:62-71` installs all 10 staged symlinks directly into `~/.local/bin/` pointing to `wide/nano-fast`.
5. **`docs/SWARM.md:39` wording imprecision.** States *"Pi and ordinary HTTP clients use whichever profile is running, so check first."* In code (`pi-nano:35`, `nano-swarm.ts:62`), Pi without `--profile`/`--turbo` fails closed unless the server is legacy `q8` or `turbo`. Also `docs/SWARM.md:145` describes session identity for the golden section only (Fast/staged + Heretic also include profile and `-heretic`).
6. **`/srv/dev/projects/vegajet-ops/heat_guard.py:231` registers `SIGINT` but no `SIGTERM` handler** (outside `B/final`, shared by `golden.py` and `nano-fast`). On `SIGTERM` from `gpuq`, `heat_guard.py` exits without waiting for `monitor.py`; `gpuq` cgroup teardown still stops the remaining processes.

---

## Verification Executed

All executed offline with `VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/srv/dev-bulk/builds/m5n/fast/agents/deploy-review/tmp`:

- `python3 -B /srv/dev-bulk/builds/m5n/fast/agents/deploy-review/verify_audit.py` -> `SUMMARY: 157 PASS, 0 FAIL` (see [verify_audit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/deploy-review/verify_audit.log)).
- `bash -n` on `t4/fast/nano-fast`, `t4/client/pi-nano`, `t4/client/pi-swarm` -> `exit 0`.
- `node --check` on `t4/client/nano-budget.js` -> `exit 0`.
- `ast.parse` on all 10 Python files under `B/final/` and `t4/` -> `OK`.

No files outside `/srv/dev-bulk/builds/m5n/fast/agents/deploy-review/` were modified. No performance claims are made.

VERDICT: PASS
