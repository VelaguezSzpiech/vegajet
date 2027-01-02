# Independent Safety Review: `m5n-fast` diff vs `459d1be0`

- **VERDICT:** `FAIL`
- **P0 count:** `2`
- **P1 count:** `3`
- **Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only, no builds, no GPU/gpuq/network/live edits.
- **Evidence log:** `/srv/dev-bulk/builds/m5n/fast/agents/s4links/verify.log`
- **Scope reviewed (`P=/srv/dev/projects/m5n-fast` vs `459d1be0`):**
  - `tools/m5n/nano-fast`, `tools/m5n/nano.py`, `tools/m5n/nano_delegate.py`, `tools/m5n/pi-nano`, `tools/m5n/pi-swarm`, `tools/m5n/nano-swarm.ts`, `tools/m5n/nano-budget.js`, `tools/m5n/fast_ops/monitor.py`
  - `VJ_M5N_READY` and dispatch changes in `tools/m5n/vj_m5n_engine.cpp`
  - Related headers/scripts inspected read-only: `tools/m5n/m5n_wide_sched.hpp`, `tools/m5n/m5n_lane_sched.hpp`, `tools/m5n/m5n_heat.hpp`, `tools/m5n/m5n_fast_policy.hpp`, `tools/m5n/m5n_swarm_dispatch.hpp`, `tools/m5n/m5n_swarm_table.hpp`, `tools/m5n/m5n_concise.hpp`, `tools/m5n/build_engine.sh`, `tools/m5n/build_swarm_stage.sh`, `tools/m5n/nano-swarm`, `tools/m5n/nano-fast-settings.json`, `ops/kernels/m5n/vj_m5n_lanes_large.hip`, `ops/kernels/m5n/vj_m5n_packed_score.hip`
  - Tests: `tests/test_m5n_nano.py`, `tests/test_m5n_delegate.py`, `tests/test_m5n_pi.mjs`, `tests/test_m5n_wide_sched.cpp`

---

## P0 Findings (2)

### P0-1: `nano.py:518` rejects `--lanes 10`, breaking every staged 10-lane launcher
- **Location:** `/srv/dev/projects/m5n-fast/tools/m5n/nano.py:518`, called by `/srv/dev/projects/m5n-fast/tools/m5n/nano-fast:17-28,84`.
- **Evidence:**
  - `nano.py:518` defines `v.add_argument("--lanes", type=int, default=4, choices=range(1, 9))` (only `1..8`).
  - `nano-fast` sets `lanes=10` for `nano-swarm-stage`, `nano-swarm-stage-turbo`, `nano-swarm-turbo-max`, `nano-swarm-concise`, and `nano-swarm-turbo-concise`, and invokes `nano.py serve ... --lanes "$5"`.
  - Offline reproduction (`verify.log`): exits `2` with:
    `nano.py serve: error: argument --lanes: invalid choice: 10 (choose from 1, 2, 3, 4, 5, 6, 7, 8)`.
  - `tests/test_m5n_delegate.py` `ProfileContract` never passes `--lanes 10` or tests `STAGED_PROFILES`, so the bug escaped unit tests.
- **Minimal fix:** Change `choices=range(1, 9)` to `choices=(*range(1, 9), 10)` (or `range(1, 11)` with validation), require `a.lanes == 10` for `STAGED_PROFILES` and `a.lanes == 4` for `FAST_PROFILES`, and reject `a.lanes == 10` on other profiles unless `a.swarm and (a.archive or a.independent)`. Add a `ProfileContract` test passing `--lanes 10` for every profile in `STAGED_PROFILES`.

### P0-2: `nano.py:317` resolves `a.model` symlink but not `MODEL`, mislabeling original weights as `"custom"`
- **Location:** `/srv/dev/projects/m5n-fast/tools/m5n/nano.py:316-317`.
- **Evidence:**
  - `/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4` is a symlink to `$MNT/ai-active/models/mistral/nemochonk-nano-95b-q8-mxfp4`.
  - `nano.py:316-317`:
    ```python
    path = pathlib.Path(a.model).resolve()
    weights = "heretic" if path == pathlib.Path(HERETIC) else "original" if path.parent == pathlib.Path(MODEL) else "custom"
    ```
  - Offline reproduction (`verify.log`):
    - `resolved: $MNT/ai-active/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`
    - `parent==MODEL: False`
    - `parent==MODEL.resolve(): True`
    - `heretic resolved eq: True`
  - Impact: Every original-weight server launched with this `nano.py` advertises `"weights": "custom"` in `/v1/models`. `nano_delegate.py:72`, `pi-nano:41`, and `nano.py:409` (for `nano-budget.js`, which sends `nano_weights: "original"`) then reject all legitimate original-model requests. (Golden launchers currently use `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano.py`, which is unchanged.)
- **Minimal fix:** Resolve both constants before comparing:
  ```python
  weights = ("heretic" if path == pathlib.Path(HERETIC).resolve()
             else "original" if path.parent == pathlib.Path(MODEL).resolve()
             else "custom")
  ```
  Add a unit test exercising `serve()` weight classification with the symlinked `MODEL` path.

---

## P1 Findings (3)

### P1-1: `nano_delegate.py:73` raises unhandled `KeyError: 'weights'` when `--heretic` targets a server omitting `weights`
- **Location:** `/srv/dev/projects/m5n-fast/tools/m5n/nano_delegate.py:72-73,254-258,289`.
- **Evidence:**
  - `if info.get("weights", "original") != weights:` uses `.get()`, but the error message indexes `info['weights']`.
  - Offline reproduction (`verify.log`): `nano_delegate.main(["--status", "--profile", "fast", "--heretic"])` against a server response without `"weights"` raises `UNHANDLED: KeyError KeyError('weights')`.
  - Neither the `--status` `except ValueError:` (line 257) nor `main()`'s `except (OSError, RuntimeError, ValueError, http.client.HTTPException)` (line 289) catches `KeyError`.
- **Minimal fix:** Use `info.get("weights", "original")` in the error string on line 73. Add a test for `--profile fast --heretic` and `--status --profile fast --heretic` against a server dict omitting `"weights"`.

### P1-2: `nano.py:409` allows unflagged direct HTTP callers to silently hit a Heretic server
- **Location:** `/srv/dev/projects/m5n-fast/tools/m5n/nano.py:409`.
- **Evidence:**
  - `if q.get("nano_weights", weights) != weights:` defaults a missing `nano_weights` field to the server's loaded weights.
  - `nano_delegate.py` and `pi-nano` correctly default to `"original"` and fail closed against Heretic unless `--heretic` is passed, but direct HTTP callers (`nano.py ask`, `nano.py chat`, or raw HTTP POST omitting `nano_weights`) silently receive Heretic completions.
- **Minimal fix:** Default to `"original"` (`if q.get("nano_weights", "original") != weights:`) or explicitly refuse missing `nano_weights` when `weights == "heretic"`.

### P1-3: `nano.py:218` skips `check_backend()` when `--concise-scale` is omitted on staged profiles
- **Location:** `/srv/dev/projects/m5n-fast/tools/m5n/nano.py:218-224`.
- **Evidence:**
  - `check_backend(a.profile, ready)` runs only when `a.concise_scale is not None`.
  - `nano-fast` always passes `--concise-scale`, so launcher invocations run the check. Direct `nano.py serve --profile swarm-stage*` (or `swarm-turbo-max`) without `--concise-scale` never validates `fast_arena`, `int8_rows`, `tail_permille`, or `lanes`/`positions` at startup (unlike `FAST_PROFILES`, which at least validates `lanes`/`fast_arena`/`models()` on lines 220-223).
- **Minimal fix:** Call `check_backend(a.profile, ready)` unconditionally for `a.profile in STAGED_PROFILES` (or validate geometry, `int8_rows`, and `tail_permille` unconditionally and `concise_sha256` whenever `a.concise_scale is not None`).

---

## Checklist Summary

- **Golden unchanged / separate `q8`/`turbo` contracts:** PASS. Golden `nano-swarm` and `nano-swarm-turbo` remain on `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano.py` (separate bank/sessions). `nano-fast:20-22` refuses `nano-swarm` and `nano-swarm-turbo` without `-concise`.
- **All new profiles separate / no default swarm change:** PASS (with P0-1/P0-2 blocking staged launch). Omitted `--profile` in `nano_delegate.py` and omitted `profile` in `nano-swarm.ts` still strictly require `q8` or `turbo`. `nano-swarm.ts` widens only the optional `profile` literal union.
- **Privacy:** PASS. `NANO_METRICS` logs IDs/counts/timings only. `nano_delegate.py` never writes `reasoning_content` or `token_ids` to stdout JSON or session history; `nano.py` validates `token_ids` as ints in `[0, 262144)` and checks `nano_weights`/profile before encoding messages. `nano-budget.js` `restoreEmptyTurns` injects empty assistant content only when the session branch proves a length-capped thinking-only Nano turn and never sends private thinking.
- **Model mismatches / wrong model weights:** **FAIL** (P0-2, P1-1, P1-2). Also verified: `ADAPTER_SHA` matches across `m5n_concise.hpp`, `nano.py`, `nano_delegate.py` (`96f2893034c59200`), `pi-nano` (`96f2893034c59200`), and `adapter_weights.safetensors` (`96f2893034c59200f943d3805657f2a84f1c17979de5229a387f33af2c01cd01`). Heretic SHA in `nano-fast` matches `SHA256SUMS` (`1971383a77280c16f420eda514e1a31118e99f8d5e55c1afb0784ab74cd00518`, manifest check only; 55 GB GGUF not re-hashed).
- **Per-request `.85` alias & zero override:** PASS in unit tests. `request_scale`, `nano_delegate.py`, `pi-nano`, and `nano-budget.js` handle `.85` default on `*-concise`, explicit `0` override (string `"0"` is truthy in Python and JS `!== "-"`), and reject `nan`/`inf`/`bool`/subnormals `<= 2**-150`.
- **`max` (`fast-turbo-max`, `swarm-turbo-max`):** PASS in `VJ_M5N_READY` (`tail_permille=100`, `int8_rows=1`) and `check_backend` (subject to P0-1, P0-2, P1-3).
- **Heretic CLI flag:** Separate session dirs (`sessions-$profile-$weights` in `nano-fast`, `expected + "-heretic"` in `nano_delegate.py`, `-heretic` suffix in `pi-nano` and `nano-swarm.ts`), `--preload` forbidden with `--heretic`, `pi-swarm` unsets `NANO_SWARM_PROFILE`, `NANO_WORKER_WEIGHTS`, `NANO_WORKER_SCALE` on entry. Blocked/weakened by P0-2, P1-1, P1-2.
- **Scheduler width:** PASS for staged 10-slot design (`m5n_wide_sched.hpp`: `active.size() >= 8` clamps MTP depth to `swarm_policy.depth` (1), `active.size() >= 9` uses `0.80` confidence, `plan.rows > kLaneMaxRows` splits at 30 rows, `ChatSuffix` resets per request). `nano-swarm.ts` enforces cap 4 for `fast*` and 10 otherwise. `m5n_wide_sched.hpp:175` and `:196` both declare `suffixes` under `#ifdef M5N_SWARM4` and `#ifdef M5N_FAST_ARENA` (mutually exclusive in `build_swarm_stage.sh`; would not compile if both defined).
- **16K capped-thought recovery:** PASS. `nano_delegate.py` follows up with `token_ids` + `FINISH` capped to `min(max_tokens, 4096)`, `nano.py` `encode()` closes `[THINK]` (`34`) with `[/THINK]` (`35`) + `eos` (`2`) (confirmed against `tekken.json`), and only `"stop"` turns with visible text are saved.
- **`VJ_M5N_READY` (`vj_m5n_engine.cpp:5550-5572`):** Valid JSON matching `check_backend()` keys (`fast_arena`, `lanes`, `positions`, `concise_sha256`, `int8_rows`, `tail_permille`).
- **`fast_ops/monitor.py`:** Preserves grant checks (`cards==[0,1,2]`, `power_cap==175`, `mclk_mhz==1140`), `early-vrmem` preflight, RAS/telemetry/1140 MHz lock via `guard.telemetry(175)`, VRAM `<= 30.2 GiB`, adds `VmSwap == 0` check and `wait(timeout=12)` + `kill()` on teardown. Minor note: `check_swap` walks `/proc/<pid>/task/<pid>/children` (main thread children only; sufficient since `nano.py` spawns the engine on the main thread).
- **Paths (future config in each Pi home) & staged only:**
  - Confirmed staged only: `/srv/dev-bulk/builds/m5n/fast/production/` currently contains only `q8/` and `turbo/` (no `turbo-max/`, `swarm-q8/`, `swarm-turbo/`, `swarm-turbo-max/`). `$HOME/.local/bin/nano-fast*` points to `production/nano-fast`; `$HOME/.local/bin/nano-swarm*` points to `release/src/tools/m5n/nano-swarm`.
  - In all three Pi homes (`$HOME/.pi`, `$HOME/.agui/agui1$HOME`, `$HOME/.agui/agui2$HOME`), only `nano-fast/settings.json` and `nano-fast-turbo/settings.json` exist. Provision `nano-fast-settings.json` (`httpIdleTimeoutMs: 1800000`, `compaction.enabled: false`, `retry.enabled: false`) into `nano-fast-turbo-max`, `nano-swarm-stage`, `nano-swarm-stage-turbo`, `nano-swarm-turbo-max`, and any `*-heretic` Pi dirs at cutover.
  - Minor note: `nano-swarm.ts:66-67` puts worker sessions under `~/.pi/nano-<selected><variant>/workers/<key>` (keeping alias names like `nano-swarm-concise`), whereas `pi-nano:59-61` sets `PI_CODING_AGENT_DIR` to the base profile (`~/.pi/nano-swarm-stage`). Safe (isolated), though directory names diverge.

---

## Offline Verification Run

All commands ran with `VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/srv/dev-bulk/builds/m5n/fast/agents/s4links/tmp`:

- `python3 -B /srv/dev/projects/m5n-fast/tests/test_m5n_nano.py` -> PASS (exit 0)
- `python3 -B /srv/dev/projects/m5n-fast/tests/test_m5n_delegate.py` -> 14 tests OK (exit 0)
- `node --test /srv/dev/projects/m5n-fast/tests/test_m5n_pi.mjs` -> 7/7 pass, 0 skipped (exit 0)
- Targeted offline reproductions confirmed P0-1, P0-2, and P1-1 (see `/srv/dev-bulk/builds/m5n/fast/agents/s4links/verify.log`).

No source files, release files, ledgers, or live configs were modified. No performance claims are made.
