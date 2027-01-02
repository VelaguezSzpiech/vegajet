# Independent CPU-Only Safety Audit — `legacy_regression_driver.py` (`routex`)

**Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only, zero subagents, zero network, zero sockets/ports, zero GPU/`gpuq`, zero compiler/CMake, zero live server or session edits.
**Write scope:** `/srv/dev-bulk/builds/m5n/fast/agents/routex` (temporary output under `tmp/`).
**Protected inputs:** `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, `R=/srv/dev-bulk/builds/m5n/release` (untouched, read-only).
**Verdict:** **SAFE FOR 10-LANE REGRESSION WITH CONSTRAINTS** — `0` P0 blockers for default invocation (`--profile q8|turbo`, no `--require-lease-env` / `--min-lease-sec` / `--gpuq-verify`), **`2` P1 findings** and **`3` P2 edge cases** documented below with a minimal unapplied patch and passing supplemental offline tests (`7/7 OK`, no performance claims).

---

## 1. Deliverables & Inspected Files

### Deliverables in `/srv/dev-bulk/builds/m5n/fast/agents/routex`

| File | SHA-256 | Purpose |
|---|---|---|
| [test_routex_audit.py](file:///srv/dev-bulk/builds/m5n/fast/agents/routex/test_routex_audit.py) | `466c06b9289cb58e19bfa09dd6a963724019ca4f418782b9bf16c98399ade186` | Supplemental offline zero-socket Python audit suite (`socket.socket` blocked, in-memory `HTTPConnection` mock). |
| [test_routex_audit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/routex/test_routex_audit.log) | `ab6b5bab588dd9cbfe5cea6c05f0d433ebe6f84dc8076c3a8d03517bf136353a` | Supplemental audit run log: `Ran 7 tests in 7.327s — OK` (`EXIT=0`). |
| [suggested_legacy_driver.patch](file:///srv/dev-bulk/builds/m5n/fast/agents/routex/suggested_legacy_driver.patch) | `7c25d79e03e4d781f19f0b0749cb43575b22ed8c149c1f1ad3e2e3958305cad0` | Minimal suggested unified diff against `legacy_regression_driver.py` (unapplied; verified in `tmp/`). |
| [RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/routex/RESULT.md) | this file | Independent safety audit, P0/P1/P2 findings, safe invocation, and cleanup checklist. |

### Read-Only Files Compared

| File (RO) | SHA-256 | Notes |
|---|---|---|
| [legacy_regression_driver.py](file:///srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py) | `737173abc6c38421237fa601e3cc0eabdd65cff47081608bce7fce2bbf6316f7` | Target driver under audit (`1530` lines, stdlib-only). |
| [nano_delegate.py (staged)](file:///srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano_delegate.py) | `f33e2aea51b2b53c16e9eddf92e1c90fe56272debd00d871d8cb2065c04ba493` | New client (`--profile fast\|fast-turbo` added; legacy `--turbo`/default `q8` path preserved). |
| [nano_delegate.py (unchanged)](file:///srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano_delegate.py) | `e652bca9ec122089475508a6e675e7c72fe0bbade6f01f336ac28ad4af006fd2` | Old client (`R`). |
| [$HOME/.local/bin/nano-delegate](file://$HOME/.local/bin/nano-delegate) | `e652bca9ec122089475508a6e675e7c72fe0bbade6f01f336ac28ad4af006fd2` | Symlink to `/srv/dev-bulk/builds/m5n/nano-delegate` → `R/src/tools/m5n/nano_delegate.py` (byte-identical). |
| [$HOME/.local/bin/nano-swarm](file://$HOME/.local/bin/nano-swarm) | `1ed10bd5595e7eeca7d620a2722b1bf38b5866a7e95c71b57c9f2723a3e08269` | Launches `q8` (`n32sparse`, `sessions`, 10 lanes, `250880` ctx) inside `gpuq run`; does **not** set `NANO_LEASE_END_MS`. |
| [$HOME/.local/bin/nano-swarm-turbo](file://$HOME/.local/bin/nano-swarm-turbo) | `1ed10bd5595e7eeca7d620a2722b1bf38b5866a7e95c71b57c9f2723a3e08269` | Same script invoked via `nano-swarm-turbo`; selects `turbo` (`n32sparse-i8`, `sessions-turbo`); does **not** set `NANO_LEASE_END_MS`. |

---

## 2. Independent Audit Matrix (Old & New Clients vs Driver)

| Requirement | Audit Result | Evidence |
|---|---|---|
| **Routing (`127.0.0.1:8137`, `q8`/`turbo`)** | **PASS** | Both `R` and staged `nano_delegate.py` hardcode `ROOT = ("127.0.0.1", 8137)` via `http.client.HTTPConnection` (ignoring proxies). Driver also strips `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`NO_PROXY` (upper+lower) and `PYTHONPATH`/`PYTHONHOME`/`PYTHONUSERBASE`, sets `PYTHONNOUSERSITE=1` and `PYTHONDONTWRITEBYTECODE=1`, passes `[]` for `q8` and `["--turbo"]` for `turbo`, checks opposite-profile `--status` exit quirk (`1` on `q8 --turbo`, `0` on `turbo`), and verifies `--profile fast --lane 1` exits `2` on both clients with 0 POSTs. |
| **Lease & multi-session recall** | **CONDITIONAL PASS (see P1-1, P1-2)** | Multi-turn recall checks all 4 globally unique per-lane tokens (`CODE`, `CODENAME`, `NUMBER`, `CITY`, 27/27 unique across sizes `8,9,10`), `prompt_tokens` growth (unless P1-2 hits), `finish_reason == "stop"`, and per-lane `flock` lease contention (lane `9` locked with pre-seeded history → exit `1`, lane `9` `"already in use"` & unchanged hash, sibling lane `10` succeeds). See **P1-1** for `NANO_LEASE_END_MS` clock-domain bug and `--gpuq-verify` caveat. |
| **Exact raw outputs** | **PASS (JSON/batch); plain stdout supplemental** | Driver writes verbatim `.stdout` and `.stderr` to `logs/*.{stdout,stderr}`, validates exact keys (`{"profile", "replies"}`, rejecting `"context_length"` injection on legacy profiles, rejecting leaked `reasoning_content`/`token_ids`), exact lane ordering, usage arithmetic, and exact match between `rep["text"]` and persisted `<lane>.json` turns. Driver only invokes generation with `--batch` or `--json`; `test_routex_audit.py` additionally verified plain-text single-lane raw stdout parity between old and new clients. |
| **Disjoint session caches** | **PASS** | Each client gets isolated `HOME`, `cwd`, `XDG_*`, and `TMPDIR` under `<work-dir>/runs/<run-id>/clients/{unchanged,staged}/` (`0o700`), leaving `$HOME/.local/state/nano-delegate` untouched. `session_key` hashes `[os.getcwd(), profile, name]` (pairwise disjoint across `q8`/`turbo`/`fast`/`fast-turbo` and `cwd` vs `alt_cwd`). `snapshot_tree_hashes` proves zero cross-client writes; `slot_isolation` proves `alt_cwd` creates a disjoint session and leaks zero prior facts. On the server side, all 27 lanes across `8,9,10` share zero tokens (`CODE`/`CODENAME`/`NUMBER`/`CITY`) and every Turn 1/Turn 2 reply is checked for cross-lane/cross-batch leaks against all 27 facts. |
| **No GPUQ interaction from client** | **PASS** | AST + source inspection confirms neither `R` nor staged `nano_delegate.py` imports `subprocess` or invokes `gpuq`. Driver does not touch `gpuq` unless `--gpuq-verify` is explicitly passed (`default=False`). |

---

## 3. Independent Findings (P0 / P1 / P2)

### P0 Findings
- **None** for a safe default invocation (`--profile q8` or `--profile turbo`, omitting `--require-lease-env`, `--min-lease-sec`, and `--gpuq-verify`) with `--max-tokens 4096`.

### P1 Findings

1. **P1-1: `NANO_LEASE_END_MS` clock-domain mismatch (`time.time()` vs `CLOCK_MONOTONIC`) and `USAGE.md` `--gpuq-verify` / `--require-lease-env` failure outside the `gpuq` job.**
   - **Where:** `legacy_regression_driver.py:194` (`read_lease_env`), `:842` (`run_lease_checks`), and `batchreal/USAGE.md:45-53`.
   - **Detail:** Real producers/consumers of `NANO_LEASE_END_MS` in this repo (`B/integration/tools/m5n/nano-fast:36` and `B/integration/tools/m5n/m5n_fast_lease.hpp:11,16-19`) define `NANO_LEASE_END_MS` in **`CLOCK_MONOTONIC` milliseconds** (`time.monotonic()` / `std::chrono::steady_clock`). However, `read_lease_env()` compares `NANO_LEASE_END_MS` against `int(time.time() * 1000)` (`CLOCK_REALTIME` epoch ms). On a real monotonic lease, `remaining_ms` evaluates to `~ -1.798e12`, so `--min-lease-sec` **falsely refuses the run with exit `2`**.
   - **Operational corollary:** `$HOME/.local/bin/nano-swarm` and `nano-swarm-turbo` run `gpuq verify` *inside* the server's `gpuq run` job and do **not** export `NANO_LEASE_END_MS` to external shells. Running the optional "Lease-guarded run" command in `batchreal/USAGE.md` (`--require-lease-env --min-lease-sec 180 --gpuq-verify`) from a coordinator shell outside the `gpuq` job fails immediately with exit `2` (and `--gpuq-verify` violates client-side no-`gpuq` isolation).
   - **Fix:** Change `time.time()` to `time.monotonic()` in `read_lease_env()` (and `run_lease_checks()`), and do **not** pass `--require-lease-env`, `--min-lease-sec`, or `--gpuq-verify` when running from outside the `gpuq` server job.

2. **P1-2: False `FAIL` if `thinking_capped` triggers on Turn 1.**
   - **Where:** `legacy_regression_driver.py:725-730` (`run_batch_checks`).
   - **Detail:** If any lane exhausts `--max-tokens` inside reasoning on Turn 1 and recovers via `nano_delegate.py`'s `FINISH` retry (`reply["thinking_capped"] = True`), `rep1["usage"]["prompt_tokens"]` is the *second-request* prompt count (`orig_prompt + capped_token_ids + FINISH`, e.g. `>4100`), whereas `nano_delegate.py` persists only the final visible assistant text (`~15` tokens) to `<lane>.json`. Turn 2's `prompt_tokens` (`~140`) is then smaller than `rep1["usage"]["prompt_tokens"]`, causing `pt2 > pt1` to fail spuriously with `"turn2 lane <n> prompt_tokens did not grow"` despite successful recall and persistence.
   - **Fix:** When `rep1.get("thinking_capped")` is truthy and `isinstance(rep1.get("first_usage"), dict)`, read `pt1` from `rep1["first_usage"]["prompt_tokens"]`. (Also keep `--max-tokens 4096` as default; `thinking_capped` is unlikely at `reasoning_effort="low"` on Turn 1, but fatal to the check if it occurs without the fix.)

### P2 Findings (Minor / Edge Cases)

1. **P2-1 (`--json-report <work-dir>`):** `is_within(work_dir, work_dir)` returns `True` (`legacy_regression_driver.py:1437`), so passing the `--work-dir` directory itself as `--json-report` passes validation and crashes in `finally` with `IsADirectoryError`. Fixed in `suggested_legacy_driver.patch`.
2. **P2-2 (`Turn 1 confirm_ok` not gated):** `evaluate_turn1_confirmation()` computes `confirm_ok` (`code` + `codename`), which is recorded in `report.json`, but `run_batch_checks()` only adds `errs1` on `not ev["leak_free"]` (`line 690`). Minor/intentional tolerance for Turn-1 phrasing variation; Turn 2 still enforces full 4-token recall.
3. **P2-3 (`mid_run_lease_gate` placement & `--unchanged` symlink drift):** `mid_run_lease_gate()` only runs between batch sizes, not before `lease`/`slot_isolation`. Also keep `--unchanged` pinned to `R/src/tools/m5n/nano_delegate.py` (default) rather than `$HOME/.local/bin/nano-delegate` so the comparison stays valid across promotion.

---

## 4. Minimal Suggested Patch (`suggested_legacy_driver.patch`)

Generated and verified offline against a temporary copy in `routex/tmp/` (original `batchreal/legacy_regression_driver.py` untouched):
- Uses `time.monotonic()` in `read_lease_env()` and `run_lease_checks()`.
- Uses `rep1["first_usage"]["prompt_tokens"]` as the Turn-1 baseline when `rep1.get("thinking_capped")` is `True`.
- Rejects `--json-report` when it resolves to `work_dir` itself or an existing directory.

Apply only if the coordinator wants these fixes before the live run:
```bash
patch -p1 /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
  /srv/dev-bulk/builds/m5n/fast/agents/routex/suggested_legacy_driver.patch
```

---

## 5. Safe Concrete Invocation for Coordinator (Outside `gpuq`, Live Server Already Ready on `127.0.0.1:8137`)

Prepare a private `0700` work directory **outside** `P`, `R`, `B/integration`, `/tmp`, `/var/tmp`, and `~/.local/{state/nano-delegate,bin}`, `~/.pi`:

```bash
umask 077
mkdir -m 0700 -p /srv/dev-bulk/builds/m5n/fast/work-legacy-reg
```

### Option A: Single 10-lane regression (`--sizes 10`, `44` completions: `40` batch + `2` lease + `2` slot_isolation)

- **On `q8` (`nano-swarm` ready on `127.0.0.1:8137`):**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -B -u \
    /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
    --work-dir /srv/dev-bulk/builds/m5n/fast/work-legacy-reg \
    --unchanged /srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano_delegate.py \
    --staged /srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano_delegate.py \
    --profile q8 \
    --sizes 10 \
    --seed 20261228 \
    --max-tokens 4096 \
    --run-id reg-q8-10lane
  ```

- **On `turbo` (`nano-swarm-turbo` ready on `127.0.0.1:8137`):**
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -B -u \
    /srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py \
    --work-dir /srv/dev-bulk/builds/m5n/fast/work-legacy-reg \
    --unchanged /srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano_delegate.py \
    --staged /srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano_delegate.py \
    --profile turbo \
    --sizes 10 \
    --seed 20261228 \
    --max-tokens 4096 \
    --run-id reg-turbo-10lane
  ```

### Option B: Full `8,9,10` regression (`--sizes 8,9,10`, `112` completions)
- Same commands with `--sizes 8,9,10`.
- **Do NOT pass** `--gpuq-verify`, `--require-lease-env`, or `--min-lease-sec` when running from outside the `gpuq run` job (unless `NANO_LEASE_END_MS` is explicitly exported in matching timebase after applying the patch).

---

## 6. Cleanup Requirements

1. **Client artifacts (`--work-dir`):** After copying/archiving `runs/<run-id>/report.json`, `summary.txt`, and `logs/` if needed for evidence, remove the scratch `--work-dir` (or at least `clients/` under `runs/<run-id>/`):
   ```bash
   rm -rf /srv/dev-bulk/builds/m5n/fast/work-legacy-reg
   ```
2. **Real user state (`$HOME/.local/state/nano-delegate`):** Currently absent (`ls` confirmed non-existent); verify it remains absent/unmodified after the live run.
3. **Server-side retained session dir (`M5N_SESSION_DIR`):** `nano-swarm` / `nano-swarm-turbo` set `M5N_SESSION_DIR` to `/srv/dev-bulk/builds/m5n/release/work/production/sessions` (`q8`) and `sessions-turbo` (`turbo`), both currently empty. Inspect/clean only after stopping the server cleanly if disk spill files were written during the regression.
4. **Read-only trees:** Verify `PROTECTED.sha256` (`1737/1737`) after the regression and confirm no `__pycache__` was created in `R` or `B/integration`.

---

## 7. Verification Summary (CPU-Only Offline)

1. **Supplemental audit test suite:**
   ```bash
   cd /srv/dev-bulk/builds/m5n/fast/agents/routex && umask 077 && VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 python3 -B -u test_routex_audit.py 2>&1 | tee test_routex_audit.log
   ```
   - Result: **`Ran 7 tests in 7.327s — OK`** (`EXIT=0`).
   - Verified: installed symlinks & zero-`gpuq` AST/env isolation, proxy-stripped routing & plain/batch raw stdout parity across `q8`/`turbo`, disjoint session keys across all 4 profiles + `cwd`/`alt_cwd` + real `HOME` untouched, reproduction of P1-1 (`CLOCK_MONOTONIC` lease mismatch), reproduction of P1-2 (`thinking_capped` Turn-1 false failure), P2-1/P2-2 behavior, and full PASS of the patched copy in `tmp/`.
2. **Protected manifest check:** Verified `sha256sum --quiet -c /srv/dev-bulk/builds/m5n/fast/PROTECTED.sha256` (`1737` entries) passes after writing all deliverables.
