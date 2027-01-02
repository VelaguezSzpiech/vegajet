# Offline Recheck of `swarm4/analyze.py` & `integrity.py` vs `s4score/RESULT.md`

**VERDICT: FAIL (unresolved P1 items remain; promotion blocked)**
- **P0:** 0
- **Unresolved P1:** 3 active in `analyze.py` / `integrity.py` (plus locked `score.py` remains intentionally unchanged with its documented defects)
- **Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU & local read-only files only. No builds, no waiting, no GPU/gpuq, no writes in `swarm4/` (confirmed no `swarm4/__pycache__`). No performance claims.
- **Snapshot observed:** `B/swarm4/live.log` had `S4_ARM=92`, `S4_DONE=91`, no `S4_COMPLETE`.

## Verified Inputs (Read-Only)
| File | SHA-256 |
| --- | --- |
| [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py) | `02619a17026da0e163fc73bbcc80b52d75586ea904b313c2cb8f3d34b363434a` |
| [integrity.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/integrity.py) | `0f5c89a9060fb3231cd37051dd59037b72d1ee0c8c659a8b5db0bce2bef8d7dc` |
| [before-audit.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/before-audit.py) | `1930da77c6a31c6a813416063a50efb4ca6bb41d1edaebe5d4f18b2bd54729e9` |
| [score.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/score.py) (locked, unchanged) | `d992e467288c4fdeca8e6bb308f13c3067ed02dff717113a8c069b37596524b8` |
| [quality.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/quality.py) | `a78b0f0b305e751522c3b7d5283e9c66af729a336deae3a581218bcd3421a890` |
| [replay.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/replay.py) | `8a5a12e32c43281f10a5b96512799e4766069375afb1f06bcc5e78798104d77e` |
| [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan) | `e700d92dd99819fb5a080ba11d69ef80350d5413343543cefea1ac0590ed44df` |

Reference baseline: [s4score/RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s4score/RESULT.md).

## Verification Deliverables (Under `s4gates/` Only)
- [verify_gates.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s4gates/verify_gates.py) — independent offline verification script (AST/hash checks, read-only `live.log` snapshot check, and 11 synthetic 173-turn sandbox tests executing copied `analyze.py` + `integrity.py` under `s4gates/tmp/sbx/`).
- [verify.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4gates/verify.log) — captured output (`VJ_ALLOW_GPU=0 python3 -IB verify_gates.py`, exit code `0`).

## Unresolved P0 / P1

### P0
None.

### P1 (Unresolved)

1. **`concise` still masks `eos -> length` regressions and heavy capping (`caps` ungated)**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L125-L134), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L171-L184), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L194)
   - **Evidence:** `caps` is written to `times.json` and never checked in `eligible`. `win` checks `num1 >= num0` and `bool(s)` (`pairs >= 1`), plus mean deltas on `paired` (`s`) and `all` (`incl`). A row regressing from `eos` to `length` is masked if another row moves `length -> eos`, and almost all rows can be capped/blank.
   - **Reproduced in `verify.log`:** `CONFIRMED P1 [concise caps/regression masked]: 9/10 rows in caps (row0 eos->length), pairs=1, yet concise_249984-C10=True and eligible=True`.

2. **8K (`8160`) `concise` is still a mandatory promotion gate**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L171-L184), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L189-L194)
   - **Evidence:** Owner requirement is mandatory promotion gates on **BOTH `8×250K` and `10×250K`**, with `8K` supplemental. While `speed_*` and `native_*` are gated only when `p == 249984`, `ok['concise_8160-C8']` and `ok['concise_8160-C10']` are still inserted into `ok` and therefore required by `decisions[a]['eligible'] = all(ok.values())`.
   - **Reproduced in `verify.log`:** `CONFIRMED P1 [8K concise gates promotion]: q8 concise_8160-C8=False flips eligible=False even though both 250K cohorts pass`.

3. **Unscoped `parity: true` overclaims coverage for `q8` and `turbo`**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L123), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L166), [integrity.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/integrity.py#L45)
   - **Evidence:** Under owner scope, `q8`/`turbo` only require teacher, recall, and speed (and must never claim checks beyond data), and `integrity.py:45` only schedules/requires `k=0` for `('direct', 'prose', 10)` at `249984` and `8160` (2 turns each; no `code`, `edit`, `C8`, `recall`, `answer`, or `native`). However, `analyze.py:166` emits an unqualified `ok['parity'] = True` identical to `max`, and `parity.json` records only integer token counts (`exact`, `checked`) without listing the covered keys.
   - **Reproduced in `verify.log`:** `CONFIRMED P1 [parity overclaim label]: q8/turbo emit checks['parity']=True with only 5120 tokens (direct prose C10 at 250K+8K) and parity.json omits covered keys`.

4. **Locked `score.py` remains intentionally unchanged (out of scope to edit; still unsafe for promotion/offline use)**
   - **Refs:** [score.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/score.py#L13), [score.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/score.py#L29-L32), [score.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/score.py#L38-L43)
   - **Evidence:** Per owner constraint, `score.py` is locked and must stay unchanged (no further launch). Confirmed unchanged: auto-submits `bash submit-wave` when `live.log` is absent, checks substring `'S4_COMPLETE '`, validates `runs[0]` metadata only in `merged`, and enforces `len(q['ids']) == 256` (rejecting short native `max` answers observed in `live.log` snapshot: `[(49, 'max', 8, 5, 146, 'eos'), (50, 'max', 10, 5, 146, 'eos')]`). `analyze.py` / `integrity.py` bypass `score.py` and keep `max` exempt from `native_249984-*` while gating `native_249984-*` completion and wall rate for `q8` / `turbo`.

## Status of `s4score` P1 #1–#8 Against Owner Requirements
| `s4score` P1 | Current Status |
| --- | --- |
| P1 #1 (`concise` drops `caps`, pools cohorts) | **Unresolved** — per-cohort split added, but `caps`/regressions remain masked and `8160` concise still gates `eligible`. |
| P1 #2 (8K speed gate & `turbo0` 8K) | **Superseded / Resolved for speed** — `249984` C8 & C10 are mandatory speed gates; `8160` speed is supplemental. (Note: `concise` at `8160` still gates `eligible`, see P1 #2 above.) |
| P1 #3 (raw `k=0` parity coverage) | **Resolved for `max`; Unresolved label scope for `q8`/`turbo`** — `max` enforces 100% self-parity on all `direct` 256-visible workloads, `C10` `recall` (`sc=0, 0.85`) plus `C8 k=2 == C10 k=0[:8]`, and `.85` `answer` in full; `q8`/`turbo` still emit unqualified `parity: true` from prose-C10-only (P1 #3 above). |
| P1 #4 (controls skip `visible`; no `reference` gate) | **Resolved** — verified in `verify.log`. |
| P1 #5 (`widths` empty/incomplete passes) | **Resolved** — `set(widths) == {20, 30}` asserted; `truth.i32` size checked (`integrity.py:14`). |
| P1 #6 (`ZeroDivisionError` in harmonic mean) | **Resolved** — returns `None` and sets `speed_*=False` when `min(v) <= 0`. |
| P1 #7 (`vr < 126` exceeds `122`) | **Resolved** — `integrity.check_health` enforces `hw['vr'] < 122` and per-turn `t['vr'] < 122` (note `analyze.py:91` still contains dead/misleading `< 126`). |
| P1 #8 (`score.py` defects) | **Unresolved (locked by owner)** — unchanged; bypassed by `analyze.py` / `integrity.py`. |
