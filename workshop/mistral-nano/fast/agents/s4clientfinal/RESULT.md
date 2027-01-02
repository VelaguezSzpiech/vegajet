# Independent Final Verification: `s4links` 2 P0 + 3 P1 Fixes

- **VERDICT:** `PASS`
- **P0 count:** `0`
- **P1 count:** `0`
- **Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only, no builds, no GPU/gpuq/network/live services, no source or live edits.
- **Deliverables & logs:**
  - `/srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/RESULT.md` (this report)
  - `/srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/verify.log` (upstream unit tests)
  - `/srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/check_all.py` (targeted offline checks)
  - `/srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/targeted.log` (162/162 `[PASS]`, 0 failures)

---

## Reviewed Source Snapshots (`P=/srv/dev/projects/m5n-fast`, read-only, not installed)

| File | SHA-256 |
| --- | --- |
| `tools/m5n/nano.py` | `19d68f14e0ffbd6cd12ce1c8bc0bc97216c46b28dfddd3b749d549d7f2dd22ff` |
| `tools/m5n/nano_delegate.py` | `353d413a607114bca98dea9cf29c8ddf2f2617750cce2114472572ca716ca77e` |
| `tools/m5n/nano-fast` | `2b23f310950c47deb8e2cca40c94f0bbdfc1835c477cee31bec2687bd4307a20` |
| `tools/m5n/pi-nano` | `16b3da815050645eac36c2f7678b8fe872d2d8b7e3646476f0df28002635d55a` |
| `tools/m5n/pi-swarm` | `075611022f8cb313b8db2152708426f6b234c3511498de268784e1117649ab94` |
| `tools/m5n/nano-swarm.ts` | `836d9911df6acd1507e331019dfce377787e271351dc81ace8d86fbd34186cca` |
| `tools/m5n/nano-budget.js` | `63e347f2b90fc87d0f484bf34903ac16427da2c2af0e0ec6b9b8393b76cb23cb` |

---

## Resolution Status of `B/agents/s4links/RESULT.md` Findings

| ID | Finding | Status | Concrete Evidence (`P/tools/m5n/`) |
| --- | --- | --- | --- |
| **P0-1** | `nano.py` rejected `--lanes 10` | **RESOLVED** | `nano.py:531` allows `choices=(*range(1, 9), 10)`. Lines `557-569` enforce: `a.lanes == 10` requires `a.swarm and (a.archive or a.independent)`; `FAST_PROFILES` require `a.lanes == 4`; `STAGED_PROFILES` require `a.lanes == 10` plus `--swarm --independent --retain-two --share-prefix --wide-verify`. All 16 `nano-fast` launcher names/aliases (including `nano-swarm-stage-turbo-max` and `*-concise`) parse and pass `nano.main()`; wrong lane counts (`4`/`8`/`9` on staged, `10` on fast, `10` without swarm/independent) exit `2` (`targeted.log`). |
| **P0-2** | `nano.py` did not resolve `MODEL` symlink, mislabeling original weights as `"custom"` | **RESOLVED** | `nano.py:316-322` (`weights_label`) resolves both `model` and the canonical `HERETIC` and `MODEL/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf` paths before exact equality checks. `serve()` (`nano.py:327-328`) unpacks `(model,) = pathlib.Path(a.model).glob("*.gguf")` (rejects 0 or >1 GGUF files). Symlinked `MODEL` dir (`/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4` -> `$MNT/ai-active/models/mistral/nemochonk-nano-95b-q8-mxfp4`) advertises `"weights": "original"`; `HERETIC` advertises `"heretic"`; `MODEL/alt.gguf`, `MODEL.resolve()/alt.gguf`, `HERETIC.parent/alt.gguf`, and unrelated GGUFs advertise `"custom"` (`targeted.log`). |
| **P1-1** | `nano_delegate.py` raised unhandled `KeyError: 'weights'` with `--heretic` on server omitting `weights` | **RESOLVED** | `nano_delegate.py:72-73` uses `info.get('weights', 'original')` in both the comparison and the error message. Offline checks confirm clean exit `1` for `--status` and exit `2` with formatted message for request dispatch on missing `"weights"`, `"weights": "custom"`, and `"weights": None` (`targeted.log`). |
| **P1-2** | `nano.py` defaulted missing `nano_weights` to server weights, letting unflagged callers hit Heretic | **RESOLVED** | `nano.py:311-313` (`check_weights`) and `nano.py:423` default missing `nano_weights` to `"original"`. Offline HTTP `Handler` tests confirm unflagged `POST /v1/chat/completions` returns `400` (engine not called) against `"heretic"` and `"custom"` servers, `400` for mismatched explicit `"nano_weights"`, `200` for `"heretic"` with `"nano_weights": "heretic"`, and `200` for unflagged requests against `"original"` (`targeted.log`). |
| **P1-3** | `nano.py` skipped `check_backend()` when `--concise-scale` was omitted on staged profiles | **RESOLVED** | `nano.py:218-219` calls `check_backend(a.profile, ready)` unconditionally whenever `a.profile in FAST_PROFILES + STAGED_PROFILES or a.concise_scale is not None`. Offline `Engine.__init__` tests with `concise_scale=None` across all 6 profiles in `FAST_PROFILES + STAGED_PROFILES` accept matching `VJ_M5N_READY` and reject bad `fast_arena`, `lanes`, `positions`, `concise_sha256`, `int8_rows`, and `tail_permille` (`targeted.log`). |

---

## Launcher Argv, Alias & Geometry Verification vs Golden

- **`nano-fast` launcher names/aliases (`P/tools/m5n/nano-fast:12-36`):**
  - Fast (4 lanes, depth 7, `cd /srv/dev-bulk/builds/m5n/fast/production`): `nano-fast`, `nano-fast-concise`, `nano-fast-turbo`, `nano-fast-turbo-concise`, `nano-fast-turbo-max`, `nano-fast-turbo-max-concise` -> `fast` / `fast-turbo` / `fast-turbo-max`, banks `q8` / `turbo` / `turbo-max`.
  - Staged (10 lanes, depth 2, `cd /srv/dev-bulk/builds/m5n/fast/swarm4/staged`): `nano-swarm-stage`, `nano-swarm-stage-concise`, `nano-swarm-stage-turbo`, `nano-swarm-stage-turbo-concise`, `nano-swarm-turbo-max`, `nano-swarm-turbo-max-concise`, `nano-swarm-stage-turbo-max`, `nano-swarm-stage-turbo-max-concise`, `nano-swarm-concise`, `nano-swarm-turbo-concise` -> `swarm-stage` / `swarm-stage-turbo` / `swarm-turbo-max`, banks `swarm-q8` / `swarm-turbo` / `swarm-turbo-max`.
  - Forbidden golden names without `-concise` (`nano-swarm`, `nano-swarm-turbo`): exit `2`.
  - `--preload` rejected on staged profiles and rejected with `--heretic` in either flag order; `NANO_CONCISE_SCALE=0` overrides `*-concise` default `0.85`; `nan`, `inf`, `-0.1`, `1.1`, `1e-100` rejected.
  - All 16 launcher argv invocations pass `nano.main()` cleanly.
- **Request aliases (`P/tools/m5n/nano.py:122-135`):**
  - `request_scale()` now accepts both `swarm-stage-concise`/`swarm-stage-turbo-concise` and the shorthand aliases `swarm-concise`/`swarm-turbo-concise` (and `nano-*` model equivalents) on `swarm-stage`/`swarm-stage-turbo`, while rejecting cross-profile aliases (`swarm-concise` on `fast` or `q8`).
- **Cross-file parity (`targeted.log`):**
  - `pi-nano` == `pi-swarm` == `nano_delegate.PROFILES`; `nano-swarm.ts` `names` == `{"q8", "turbo"} | PROFILES`.
  - Adapter fingerprint `96f2893034c59200` matches across `nano.py`, `nano_delegate.py`, `pi-nano`, and `m5n_concise.hpp`.
  - `nano-budget.js` lists all `FAST_PROFILES` and `STAGED_PROFILES`.
- **Service geometry vs golden (`P/tools/m5n/vj_m5n_engine.cpp:441-450,4941-4949,5548-5571` vs `R/src/tools/m5n/vj_m5n_engine.cpp:392-395,3884,4452`):**
  - Golden (`M5N_LONG_SWARM`, `M5N_TEN`): `lanes = 10`, `ctx_rows = (250880 * 10) / 10 = 250880`, no `fast_arena`/`concise_sha256`/`int8_rows`/`tail_permille` keys.
  - Staged (`M5N_SWARM4`, no `M5N_FAST_ARENA`, `M5N_TEN`): `fast_arena = 0`, `lanes = 10`, `positions = 250880`, matching golden slot geometry and `check_backend()`.
  - Fast (`M5N_FAST_ARENA`): `fast_arena = 1`, `lanes = 4`, `positions = vm::arena::limit = 1048576`, matching `check_backend()` and `FAST_LIMITS`.
- **Golden client path & no-breakage check:**
  - `P/tools/m5n/nano-swarm` is byte-identical to `R/src/tools/m5n/nano-swarm`.
  - Golden `nano-swarm`/`nano-swarm-turbo` argv (`--profile q8|turbo --swarm --independent --retain-two --share-prefix --metrics --wide-verify --draft-map ... --depth 2`, no `--lanes`) parses cleanly under `P/tools/m5n/nano.py` with `lanes = 10` and `concise_scale = None`.
  - `Engine.__init__` skips `check_backend()` for `q8`/`turbo` when `concise_scale is None`, so legacy golden `VJ_M5N_READY` JSON continues to succeed.
  - `nano_delegate.py` succeeds on golden `q8` both without `"weights"` and with `"weights": "original"`; `P/nano.py` `q8` accepts unflagged POSTs (`nano_weights` absent -> `"original"`) and rejects `swarm-concise` (`400`).
- **Staged-only status (not installed):**
  - `$HOME/.local/bin/nano-swarm` and `nano-swarm-turbo` still point to `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano-swarm`.
  - `$HOME/.local/bin/nano-fast` still points to `/srv/dev-bulk/builds/m5n/fast/production/nano-fast`.
  - `$HOME/.local/bin/nano-delegate` still points to `/srv/dev-bulk/builds/m5n/nano-delegate`.
  - `/srv/dev-bulk/builds/m5n/fast/production/` contains only `q8/` and `turbo/` (no `turbo-max/`, `swarm-q8/`, `swarm-turbo/`, `swarm-turbo-max/`).
  - `/srv/dev-bulk/builds/m5n/fast/swarm4/staged` does not exist yet.

---

## Non-Blocking Notes

1. `P/tools/m5n/nano-fast:18` (updated at `04:00:14`) adds `nano-swarm-stage-turbo-max` (`-concise`) as a launcher alias mapping to profile `swarm-turbo-max`, and points 10-lane staged launchers at `/srv/dev-bulk/builds/m5n/fast/swarm4/staged`. Client tools accept `swarm-turbo-max` (`-concise`), not `swarm-stage-turbo-max`, consistent with how `nano-swarm-concise` maps to `swarm-stage`. When populating `swarm4/staged`, ensure `SHA256SUMS`, `early-vrmem`, `freq64.ids`, `monitor.py`, `nano.py`, `m5n_tok.py`, and the three `swarm-*` bank directories are present.
2. In `nano.py:218-223`, `self.fast` check duplicates part of `check_backend()`, and Python equality treats `bool` as equal to `int` (`True == 1`, `False == 0`) for `fast_arena`/`int8_rows`/`tail_permille`; the C++ engine always prints `%d`.
3. In `nano_delegate.py:251-257`, `--status` without `--profile`/`--heretic` prints `"weights": "heretic"` and returns `0` if a `q8` server ever ran Heretic weights (unchanged from golden); actual inference requests remain blocked by `nano.py:423`.

---

## Verification Commands & Results

All commands ran offline with `VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/tmp`:

- `python3 -B /srv/dev/projects/m5n-fast/tests/test_m5n_nano.py` -> `EXIT=0` (all assertions pass, including `Canonical weight names`, `Every Fast and staged launcher CLI and weight opt-in`, and `Published request aliases`). See `verify.log`.
- `python3 -B /srv/dev/projects/m5n-fast/tests/test_m5n_delegate.py -v` -> `Ran 15 tests in 0.172s — OK`, `EXIT=0`. See `verify.log`.
- `node --test /srv/dev/projects/m5n-fast/tests/test_m5n_pi.mjs` -> `7/7 pass, 0 fail, 0 skipped`, `EXIT=0`. See `verify.log`.
- `python3 -B /srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal/check_all.py` -> `162 [PASS], 0 failure(s)`, `RC=0`. See `targeted.log`.

No builds were run, no live services were contacted, and no files outside `/srv/dev-bulk/builds/m5n/fast/agents/s4clientfinal` were modified. No performance claims are made.
