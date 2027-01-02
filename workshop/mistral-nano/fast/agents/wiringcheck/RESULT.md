# Pre-Install Integration Review (`B/integration` for Sections 7 & 9)

**Scope:** Read-only offline review (`VJ_ALLOW_GPU=0`) of `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/{nano-fast,nano.py,nano_delegate.py,pi-nano,pi-swarm,nano-swarm.ts,nano-budget.js,nano-fast-settings.json}` and `/srv/dev-bulk/builds/m5n/fast/integration/tests` against `/srv/ai/nano-fast-goal.md` (sections 7 & 9), `/srv/dev-bulk/builds/m5n/release/src` (`cde60bf8`), and `/srv/dev-bulk/builds/m5n/` deployed clients.

## Summary of Findings

Zero P0 or P1 regressions found. Legacy `q8`/`turbo` profile pinning, 8–10 lane behavior and session compatibility, four-chat arena/lease enforcement, 1–4 chat Pi integration across normal/`agui1`/`agui2` HOMEs, and the `cde60bf8` thinking-cap recovery fix are all intact.

### Watchpoint Verification

1. **Legacy profile pinning**
   - `nano_delegate.py`: defaults `expected = "q8"` (or `"turbo"` via `--turbo`), requires explicit `--profile fast|fast-turbo` for 4-lane servers, sends `"nano_profile": profile` in every `/v1/chat/completions` payload (`nano_delegate.py:139,217-220`), and exits `2` before dispatch on mismatch.
   - `pi-nano` + `nano-budget.js`: queries `"$client" --status` once per invocation, refuses `fast`/`fast-turbo` unless `--profile` or `NANO_WORKER_PROFILE` explicitly selects it, exports `NANO_COMPLETION_PROFILE`, and `nano-budget.js:61` pins `p.nano_profile = profile` on every request (`pi-nano:23-35`, `nano-budget.js:58-69`).
   - `pi-swarm` + `nano-swarm.ts`: `pi-swarm --turbo` sets `NANO_SWARM_PROFILE=turbo`; without flags, `nano-swarm.ts:48-54` resolves `--status` once per batch and rejects `fast`/`fast-turbo` unless `profile` is supplied in tool arguments.
   - `nano.py`: `/v1/models` returns `profile` (`nano.py:113-119`), and `/v1/chat/completions` rejects differing `nano_profile` with HTTP 400 (`nano.py:371-372`).

2. **8–10 behavior & session compatibility**
   - `nano.py`: `q8`/`turbo` profiles preserve `lanes = 10` (`--swarm --independent`), `room = 250880`, omit `context_limits`, bypass `fast_admit` (`self.fast = False`), and keep original `tok.encode` LRU bounds and chat encoding (`nano.py:134,283-299,482-487`).
   - `nano_delegate.py`: `tasks_from(data, 10)` accepts lanes `1..10`, `session_dir(name, expected)` preserves `sha256(json.dumps([os.getcwd(), profile, name]))` under `~/.local/state/nano-delegate/`, keeping existing `q8`/`turbo` histories valid.
   - `pi-nano` + `nano-budget.js`: retains `PI_CODING_AGENT_DIR="$HOME/.pi/nano-swarm"` and early return in `nano-budget.js:62` (`NANO_PI_MODE === "nano-swarm"`) for short sessions, and `~/.pi/nano-long` for `--long`. Note that deployed `~/.agui/{agui1,agui2}$HOME/` currently only symlink `nano-long` (no `nano-swarm`), matching `R/src` (`cde60bf8`).

3. **Inputs, arena admission, and leases**
   - `nano-fast`: checks port 8137, verifies `SHA256SUMS` in `production` and `$bank`, validates `--preload 8192|249984|1047552`, clears `M5N_*` and `COLD_START`, sets `M5N_SESSION_DIR=/srv/ai/work/nano-fast/sessions-$1`, uses `gpuq run --cards 0,1,2 --power-cap 175 --max-sec 1800 --wait 30 --stop-on-disconnect`, computes `NANO_LEASE_END_MS` using `time.monotonic()` (verified `diff=0` ms against `FastLease::now()` `CLOCK_MONOTONIC`), and runs `monitor.py` + `nano.py serve --lanes 4 --depth 7`.
   - `nano.py` `fast_admit`: enforces `FAST_LIMITS = {"1": 1048576, "2": 1048576, "3": 524288, "4": 262144}` and `sum(1 + (n > 524288)) <= 4` without shrinking or evicting running requests, matching `m5n_arena.hpp` (`524288` for 3 chats prevents fragmentation deadlock). Cleans up `self.active` on result, error, pipe write failure, and EOF (`nano.py:189-256`).
   - `m5n_fast_lease.hpp` + `vj_m5n_engine.cpp` + `m5n_lane_sched.hpp`: checks upper-bound cached rows before eviction/restore (`vj_m5n_engine.cpp:3766-3788`), re-checks actual `cached` rows (`3792-3798`), prints `ESTIMATE` to stderr, returns `VJ_M5N_ERROR` (HTTP 503) and resets `lane`/`usage` on refusal (`first == -2`).

4. **1–4 Pi support & install readiness**
   - `pi-swarm` (`--profile fast|fast-turbo`), `nano-swarm.ts` (4-task/4-lane cap, worker dir `$HOME/.pi/nano-<profile>/workers/<key>`), `pi-nano` (`--profile`, `NANO_WORKERS` width lookup into `context_limits`), and `nano-budget.js` (`pi.registerProvider("nano-local", ...)` before model resolution) support normal HOME, `~/.agui/agui1/home`, and `~/.agui/agui2/home` without per-HOME `models.json`.
   - `nano-fast-settings.json` sets `httpIdleTimeoutMs: 1800000`, `compaction.enabled: false`, `retry.enabled: false`. Verified against Pi's `settings-defaults.js` and `http-dispatcher.js` that without `settings.json` installed into `~/.pi/{nano-fast,nano-fast-turbo}/settings.json`, Pi defaults to `DEFAULT_HTTP_IDLE_TIMEOUT_MS = 300_000` (5 min, too short for cold 1M reads) and enables compaction/retries.

5. **Thinking-cap fix (`cde60bf8`)**
   - Preserved across `nano_delegate.py` (`BUDGET=16384`, `BUDGET_MAX=65536`, `FINISH_BUDGET=4096`, one-shot `token_ids` + `FINISH` retry), `nano.py` (strict `type(t) is int` and `0 <= t < 262144` validation + `[/THINK]` closure), `nano-budget.js` (`max_completion_tokens = 16384`, `restoreEmptyTurns`), and `B/integration/tools/m5n/SWARM.md` (identical to `R/src/tools/m5n/SWARM.md`).

### Non-Blocking Findings

- **P2 — `nano-fast:36` uses `j["created"]` instead of `j["changed"]` for `NANO_LEASE_END_MS`**
  - **Location:** `/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano-fast:36`
  - **Details:** `gpuq` starts the `max_sec = 1800` lease clock when a job enters `reserved` (`changed` in `/srv/dev/projects/gpuq-coordinator/broker.py:129,161`), whereas `created` is enqueue time. If `nano-fast` waits up to `--wait 30` s in queue, `NANO_LEASE_END_MS` underestimates remaining lease time by the queue wait (conservative, never unsafe, but may refuse a borderline 1M cold read).
  - **Minimal fix:** Replace `j["created"]` with `j.get("changed", j["created"])`.

- **P3 — Pre-install checklist items (expected before Section 9)**
  - Install `nano-fast-settings.json` to `~/.pi/{nano-fast,nano-fast-turbo}/settings.json` in `$HOME`, `$HOME/.agui/agui1/home`, and `$HOME/.agui/agui2/home`.
  - Deploy updated `nano-delegate`, `pi-nano`, `pi-swarm`, `nano-swarm.ts`, `nano-budget.js`, `nano-fast`, and `nano-fast-turbo` symlink; update Section 7.6 docs (`SWARM.md`, skills, `AGENTS.md`, `AI-MODELS.md`); verify `PROTECTED.sha256` after install.

## Verification

All offline tests ran in isolated `HOME` / `AI_WORK` under `/srv/dev-bulk/builds/m5n/fast/agents/wiringcheck/tmp` with no GPU, no `gpuq`, no network, and no live `pi` invocation. C++ binaries were built via `bash "$B/verified-build"`.

- `/srv/dev-bulk/builds/m5n/fast/integration/tests/test_m5n_nano.py`: **PASS** (all 7 assertions including 4-chat admission, model discovery, `token_ids` validation, pipe prefix, concurrency/EOF cleanup) — log: `/srv/dev-bulk/builds/m5n/fast/agents/wiringcheck/tests.log`
- `/srv/dev-bulk/builds/m5n/fast/integration/tests/test_m5n_delegate.py`: **PASS** (12/12 tests) — log: `/srv/dev-bulk/builds/m5n/fast/agents/wiringcheck/tests.log`
- `/srv/dev-bulk/builds/m5n/fast/integration/tests/test_m5n_pi.mjs`: **PASS** (6/6 tests) — log: `/srv/dev-bulk/builds/m5n/fast/agents/wiringcheck/tests.log`
- `/srv/dev-bulk/builds/m5n/fast/integration/tests/test_m5n_fast_lease.cpp`: **PASS** (`wiringcheck-lease-2`, `1737/1737` protected hashes) — log: `/srv/dev-bulk/builds/m5n/fast/agents/wiringcheck/tests.log`
- `/srv/dev-bulk/builds/m5n/fast/integration/tests/test_m5n_fast_checkpoint.cpp`: **PASS** (`wiringcheck-ckpt-2`, `1737/1737` protected hashes) — log: `/srv/dev-bulk/builds/m5n/fast/agents/wiringcheck/tests.log`
- Additional offline checks (`extra_checks.mjs`, `fast_admit` saturation, `nano-fast` CLI validation, `CLOCK_MONOTONIC` vs `FastLease::now()` `diff=0` via `wiringcheck-clk`): **PASS** — log: `/srv/dev-bulk/builds/m5n/fast/agents/wiringcheck/extra_checks.log`

VERDICT: PASS
