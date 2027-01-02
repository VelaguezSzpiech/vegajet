# Postinstall Independent Offline Audit (`installed-review`)

Scope: read-only CPU/local-file audit of `B=/srv/dev-bulk/builds/m5n/fast` (evidence & installed runtimes), `B/..` (`/srv/dev-bulk/builds/m5n`), `P=/srv/dev/projects/m5n-fast`, `R=/srv/dev-bulk/builds/m5n/release`, `~/.local/bin`, the 36 installed Pi `settings.json` files, and the canonical `nano-swarm` skill and harness routes. No clients, installers, `gpuq`, protected helpers, builds, network calls, or edits to live paths were run or made.

Verification log produced by this audit: [audit-checks.log](file:///srv/dev-bulk/builds/m5n/fast/agents/installed-review/audit-checks.log).

## Findings

- **P0:** None (0).
- **P1:** None (0).

### Non-blocking observations (P2 / informational)

1. **`golden-q8.log` vs `golden-q8-health.json` peak memory temp (1 °C):** [golden-q8.log](file:///srv/dev-bulk/builds/m5n/fast/final/logs/golden-q8.log#L344) prints `peak mem=[62, 60, 64]C junction=[73, 71, 72]C card48_vrmem1=118`, whereas [golden-q8-health.json](file:///srv/dev-bulk/builds/m5n/fast/final/proof/golden-q8-health.json#L22-L37) and `golden-q8.jsonl` (306 samples) record max mem `[61.0, 59.0, 64.0]`. Likely from a final teardown sample or rounding inside `monitor.py`. No thermal stop, pause, or error occurred.
2. **Skill `references/` directory mode `0o700`:** `$HOME/.agents/skills/nano-swarm/references` is `0o700` (created under `deploy.py`'s `os.umask(0o077)` in [deploy.py](file:///srv/dev-bulk/builds/m5n/fast/final/deploy.py#L5)), while `profiles.md` inside it is `0o644` and the parent `nano-swarm/` dir is `0o775`. Readable by UID 1000 (`user`) across all harness routes; only affects other OS users.
3. **`-concise` worker directory naming asymmetry:** [nano-swarm.ts](file:///srv/dev-bulk/builds/m5n/nano-swarm.ts#L64-L67) creates worker dirs under `~/.pi/nano-<selected><variant>/workers/<key>` (keeping `fast-concise` separate from `fast`), whereas [nano-delegate](file:///srv/dev-bulk/builds/m5n/nano-delegate#L270-L271) keys session history on `expected + ("-heretic" if a.heretic else "")` (sharing history between base and `-concise`). Not a regression against the backed-up legacy scripts.
4. **`--concise-scale=VAL` form not parsed in Pi shell wrappers:** [pi-nano](file:///srv/dev-bulk/builds/m5n/pi-nano#L14) and [pi-swarm](file:///srv/dev-bulk/builds/m5n/pi-swarm#L18) handle space-separated `--concise-scale VAL` only; `--concise-scale=VAL` falls through to `pi`. Matches documented usage in `profiles.md` and `SWARM.md`.
5. **Undocumented equivalent aliases:** `references/profiles.md` and `SWARM.md` document `nano-swarm-turbo-max` and `--profile swarm-concise`, omitting the equivalent installed symlink `nano-swarm-stage-turbo-max` and accepted `--profile swarm-stage-concise` (both are wired consistently in `nano-fast`, `nano-delegate`, `pi-nano`, `pi-swarm`, and `nano-swarm.ts`).
6. **`pi-nano` env inheritance:** [pi-nano](file:///srv/dev-bulk/builds/m5n/pi-nano#L8-L9) defaults `weights` and `scale` from `NANO_WORKER_WEIGHTS` and `NANO_WORKER_SCALE` when invoked directly (only [pi-swarm](file:///srv/dev-bulk/builds/m5n/pi-swarm#L5) unsets them). Server `/v1/models` checks still prevent silent weight or adapter mismatches.
7. **Cosmetic truncation in `proof/acp.log`:** [acp.log](file:///srv/dev-bulk/builds/m5n/fast/final/proof/acp.log#L3) and line 6 truncate the logged command description at `Use when asked for Nan`, while still recording `28 match [` for both `agy` and `agy1`.
8. **Note on `audit-checks.log` initial counter:** The first pass script in [audit-checks.log](file:///srv/dev-bulk/builds/m5n/fast/agents/installed-review/audit-checks.log#L3) flagged the 6 symlinks under `t4/swarm/bin/` (and `swarm4/staged/bin/`) because `Path.is_file()` follows symlinks. A follow-up regular-file bijection check confirmed `943` regular files + `6` symlinks (`-> ../nano-fast`) in both `t4` and installed trees.

## Concrete Verification

### 1. Receipt vs installed trees, clients, and Pi settings
- `B/final/t4/receipt.json` contains `943` entries (`sha256: 6bfd5a5a4b71622cb77f655a5cf329b92ec4c458d682f11b5e279f493cb65ae9`).
- Exact regular-file bijection with `B/final/t4`: `943/943` regular files match; `6` symlinks in `t4/swarm/bin/`: `nano-swarm-concise`, `nano-swarm-stage`, `nano-swarm-stage-turbo`, `nano-swarm-turbo-concise`, `nano-swarm-turbo-max`, `nano-swarm-turbo-max-concise` (all `-> ../nano-fast`).
- `B/production` (mode `0o700`, owner `1000:1000`): `467/467` regular files match `t4/fast` and `receipt.json` (0 missing, 0 extra excluding `telemetry/`, 0 symlinks). `telemetry/` contains 2 entries (ignored; not waiting on Fast tests in progress).
- `B/swarm4/staged` (mode `0o700`, owner `1000:1000`): `470/470` regular files match `t4/swarm` and `receipt.json` (0 missing, 0 extra excluding `telemetry/` and the 6 `bin/` symlinks matching `t4/swarm/bin/`).
- All 8 `SHA256SUMS` files across `B/production` and `B/swarm4/staged` verified in pure Python with 0 mismatches.
- `B/production/nano-fast` and `B/swarm4/staged/nano-fast` are identical (`0o700`, `sha256: 2b23f310950c47deb8e2cca40c94f0bbdfc1835c477cee31bec2687bd4307a20`).
- Installed client scripts in `/srv/dev-bulk/builds/m5n` match `t4/client/*`, `receipt.json`, and `P/tools/m5n/*`:
  - `nano-delegate` (`0o755`): `353d413a607114bca98dea9cf29c8ddf2f2617750cce2114472572ca716ca77e`
  - `pi-nano` (`0o755`): `16b3da815050645eac36c2f7678b8fe872d2d8b7e3646476f0df28002635d55a`
  - `pi-swarm` (`0o755`): `075611022f8cb313b8db2152708426f6b234c3511498de268784e1117649ab94`
  - `nano-swarm.ts` (`0o644`): `836d9911df6acd1507e331019dfce377787e271351dc81ace8d86fbd34186cca`
  - `nano-budget.js` (`0o644`): `63e347f2b90fc87d0f484bf34903ac16427da2c2af0e0ec6b9b8393b76cb23cb`
- `P/tools/m5n/{nano-fast,nano.py,m5n_tok.py,fast_ops/monitor.py,fast_ops/early-vrmem,nano-fast-settings.json}` match installed/staged copies.
- All `36/36` Pi `settings.json` files (`{~, ~/.agui/agui1/home, ~/.agui/agui2/home}/.pi/nano-{fast,fast-turbo,fast-turbo-max,swarm-stage,swarm-stage-turbo,swarm-turbo-max}{,-heretic}/settings.json`) are regular `0o600` files matching `nano-fast-settings.json` (`200407290cb689fffc0ee97280cc2d0a20a21b29cbde030f52f794e6be5e8667`).
- Legacy Pi settings metadata checked only (no sessions read): `~/.pi/nano-swarm/settings.json`, `~/.pi/nano-long/settings.json`, `~/.agui/agui1$HOME/nano-long/settings.json`, `~/.agui/agui2$HOME/nano-long/settings.json` remain present (`0o664`).

### 2. `proof/installed.json`, backups, `approved.sha256`, and docs
- [installed.json](file:///srv/dev-bulk/builds/m5n/fast/final/proof/installed.json): `source` matches `t4/receipt.json`; all `53/53` entries match kind, symlink target or mode, and SHA-256.
- Backup `/srv/dev-bulk/builds/m5n/fast/backups/final-20261229-033613` exists with `previous-production/` and `backup.json` (`53` entries, 0 bad/missing backed-up files).
- [approved.sha256](file:///srv/dev-bulk/builds/m5n/fast/final/approved.sha256): all `11/11` entries match on disk.
- `B/final/docs/{SWARM.md,nano-skill.md,profiles.md}` match installed `/srv/dev-bulk/builds/m5n/SWARM.md` (`6ca83edc...`), `~/.agents/skills/nano-swarm/SKILL.md` (`ade8b44f...`), and `~/.agents/skills/nano-swarm/references/profiles.md` (`8053f48e...`) byte-for-byte.
- [inputs.json](file:///srv/dev-bulk/builds/m5n/fast/final/docs/inputs.json): 4/5 match; `$HOME/.agents/skills/nano-swarm/SKILL.md` records the pre-install hash (`7c55228b...`) replaced by `docs/nano-skill.md` (`ade8b44f...`).

### 3. `~/.local/bin` symlinks, aliases, and skill routes
- All 20 `nano-*` launch/client symlinks (plus unrelated `nano-loop`) and `pi-nano`, `pi-swarm` in `~/.local/bin` resolve to existing executable targets with 0 broken links:
  - Golden: `nano-swarm` and `nano-swarm-golden` -> `/srv/dev-bulk/builds/m5n/nano-swarm` -> `R/src/tools/m5n/nano-swarm`; `nano-swarm-turbo` -> `/srv/dev-bulk/builds/m5n/nano-swarm-turbo` -> `R/src/tools/m5n/nano-swarm-turbo`.
  - Fast (6): `nano-fast{,-turbo,-turbo-max}{,-concise}` -> `B/production/nano-fast`.
  - Staged swarm (10): `nano-swarm-stage{,-turbo,-turbo-max}{,-concise}`, `nano-swarm-{concise,turbo-concise,turbo-max,turbo-max-concise}` -> `B/swarm4/staged/nano-fast`.
  - Clients (3): `nano-delegate`, `pi-nano`, `pi-swarm` -> `/srv/dev-bulk/builds/m5n/*`.
- Exact 14-profile set (`fast`, `fast-turbo`, `fast-turbo-max`, `swarm-stage`, `swarm-stage-turbo`, `swarm-turbo-max`, each `+ -concise`, plus `swarm-concise` and `swarm-turbo-concise`) matches across `nano-delegate`, `pi-nano` (inner `case $requested`), `pi-swarm`, and `nano-swarm.ts` (plus `q8`, `turbo` = 16 in `nano-swarm.ts`).
- Concise adapter fingerprint prefix `96f2893034c59200` matches across `nano.py` (`96f2893034c59200f943d3805657f2a84f1c17979de5229a387f33af2c01cd01`), `nano-delegate`, and `pi-nano`.
- Canonical [SKILL.md](file://$HOME/.agents/skills/nano-swarm/SKILL.md) has `38` lines (`<= 45`). All `12` harness symlink routes (`.claude`, `.codex`, `.codex2`, `.copilot`, `.dsh`, `.pi/agent`, `.gemini/config`, `.vibe`, `.agui/agui1$HOME/config`, `.agui/agui2$HOME/config`, `.config/opencode`, `.prime/agent`) resolve to `$HOME/.agents/skills/nano-swarm` with `os.path.samefile` passing for `SKILL.md`, `references/profiles.md`, and `BUG-HUNT.md`. Hermes guide (`$HOME/.hermes/skills/autonomous-ai-agents/nano-swarm/SKILL.md`) points to the canonical `SKILL.md`.
- [verify-installed.log](file:///srv/dev-bulk/builds/m5n/fast/final/proof/verify-installed.log) confirms `1737/1737`, `PASS 943 staged file digests, 36 settings paths, six banks`, `PASS 13/13 harness routes`, `38 lines`, and two ACP clients (matching [acp.log](file:///srv/dev-bulk/builds/m5n/fast/final/proof/acp.log)).

### 4. Evidence reports & logs
- [report.json](file:///srv/dev-bulk/builds/m5n/fast/final/legacy/runs/guardedt4/report.json) (`run_id=guardedt4`, `profile=q8`, `sizes=[8, 9, 10]`): `verdict: PASS`; `clients.staged.sha256` matches installed `nano-delegate` (`353d413a...`); `status`, `batches` (8, 9, 10: `rc_match=(True, True)`, `both_all_recalled=True`, `both_leak_free=True`), `lease`, `slot_isolation`, and `failures` (17/17 cases `ok=True`) all pass.
- [golden-q8-health.json](file:///srv/dev-bulk/builds/m5n/fast/final/proof/golden-q8-health.json): `profile=golden-q8`, `ue=0`, `de=0`, `pauses=[]`, `power_cap=175`, `mclk_mhz=1140`, `samples=306`, `max_gap=0.581018`, `requests=132`, `generated=11960`, `vr=118`, `release=[124, 3, 3388, 0]`. Cross-checked against `golden-q8.jsonl` (306 lines, `max_gap=0.581018`), `golden-q8.jsonl.vr` (306 lines, max `118`), and `golden-q8.log` (132 `NANO_METRICS`, sum `generated=11960`, 0 non-`stop` finishes, clean release with 0 errors; only traceback is expected `KeyboardInterrupt` in `monitor.py` during SIGINT shutdown).
- Supporting proof logs checked: `install.log` (PASS 53 artifacts, `1737/1737` before/after), `legacy-installed.log` (PASS 10/10 on `q8`), `pi-tool-golden.log` (PASS 10 calls on `q8`), `tests-delegate.log` (15 OK), `tests-nano.log` (all PASS), `tests-pi.log` (7/7 pass), `fixture.log`, `drained-pre.ras` (all 0 UE/CE/DE), `argv.log`.

### 5. Old vs new Pi scripts & static syntax review
- Diffed backed-up `pi-nano`, `pi-swarm`, `nano-swarm.ts`, `nano-budget.js`, and `nano-delegate` from `B/backups/final-20261229-033613/srv/dev-bulk/builds/m5n/` against installed `B/../*`.
- Legacy behavior is preserved: omitted `--profile` and `--turbo` continue targeting `q8`/`turbo` with `nano-long` worker sessions, `nano-swarm` short-session budget bypass remains intact, `restoreEmptyTurns` is unchanged, and `nano-budget.js` only registers `nano-local` dynamically and sends `nano_weights`/`concise_scale` for Fast and staged profiles.
- `ast.parse` succeeded without executing on `nano-delegate`, `B/production/nano.py`, `B/swarm4/staged/nano.py`, `B/production/m5n_tok.py`, and `B/production/monitor.py`.
- No performance claims are made.

VERDICT: PASS
