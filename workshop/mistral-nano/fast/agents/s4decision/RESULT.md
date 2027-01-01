# Independent Offline Recheck of `s4gates` 3 Active P1 Items

**VERDICT: PASS (0 P0, 0 active P1 in `analyze.py` / `integrity.py` / `quality.py` / `live.plan`)**
- **P0:** 0
- **Active P1 (in gate/analysis scripts):** 0 — all 3 active P1 items from [s4gates/RESULT.md](file:///srv/dev-bulk/builds/m5n/fast/agents/s4gates/RESULT.md) are **RESOLVED**.
- **Promotion / Golden decision:** **No automatic promotion.** Golden (`3254e2a4`) is staying (measured staged `q8` and `turbo` slower vs golden; no changes made to `3254e2a4`).
- **Locked `score.py`:** Unchanged and **never executed** (climb record only; cannot deploy anything; documented `len==256` check must reject native `max` #5 length-146 `eos` rows).
- **Mode:** Strictly offline (`VJ_ALLOW_GPU=0`), CPU & local read-only files only. No builds, no subagents, no network, no GPU/`gpuq`, no waiting for live completion, no writes outside `s4decision/` (confirmed no `swarm4/__pycache__`). No performance claims.
- **Snapshot observed:** `B/swarm4/live.log` had `S4_ARM=111`, `S4_DONE=111`, `S4_COMPLETE=[]`.

## Verified Inputs (Read-Only)
| File | SHA-256 | Status vs `s4gates/RESULT.md` |
| --- | --- | --- |
| [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py) | `47eb185221ab99119aed408a24c39dd378ead77b1a5b9baa9ed2a2c7aabe4e97` | Updated |
| [integrity.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/integrity.py) | `4e93fec36845b442c9fd2cb6b254048956a05c44923eae4b72ce8329ea5973b1` | Updated |
| [quality.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/quality.py) | `09c901662c03c0decfe8c33752de376caf99fc007a48b4f50cef82d26dd323b0` | Updated |
| [live.plan](file:///srv/dev-bulk/builds/m5n/fast/swarm4/live.plan) | `e700d92dd99819fb5a080ba11d69ef80350d5413343543cefea1ac0590ed44df` | Unchanged |
| [score.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/score.py) (locked) | `d992e467288c4fdeca8e6bb308f13c3067ed02dff717113a8c069b37596524b8` | Unchanged, unexecuted |
| [before-audit.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/before-audit.py) | `1930da77c6a31c6a813416063a50efb4ca6bb41d1edaebe5d4f18b2bd54729e9` | Unchanged |
| [replay.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/replay.py) | `884c4dbd365049465e3f83de8318e3cce9ccceb768c800561c46009555df6ae5` | Info: changed during live run (out of 4-file scope) |

## Deliverables (Under `s4decision/` Only)
- [verify_decision.py](file:///srv/dev-bulk/builds/m5n/fast/agents/s4decision/verify_decision.py) — independent offline verification script (SHA-256 & AST static audit, `live.plan` `k=0` scope check, read-only `live.log` snapshot check, and 15 synthetic 173-turn sandbox tests executing copied `analyze.py` + `integrity.py` under `s4decision/tmp/sbx/` with a lightweight offline `quality.py` stub so no 671 MB `.f32` traces are loaded).
- [verify.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4decision/verify.log) — captured output (`VJ_ALLOW_GPU=0 python3 -IB verify_decision.py`, exit code `0`, `ALL_DECISION_CHECKS_PASSED`).

## Recheck of the 3 Active P1 Items from `s4gates/RESULT.md`

### P0
None.

### Active P1 (in `analyze.py` / `integrity.py` / `quality.py` / `live.plan`)
None. All 3 previously active P1s are **RESOLVED**:

1. **`concise` caps and `eos -> length` regressions now block promotion** — **RESOLVED**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L187-L190), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L199)
   - **Finding:** `win` now requires `bool(s and not regress and len(g)==c and num0==num1==c and ...)` on `249984-C8` and `249984-C10`, so any capped row (`ended != 'eos'`), whitespace/blank visible text, or `eos -> length` regression in either `scale=0` or `scale=0.85` at 250K sets `concise_249984-C{c}=False` and `eligible=False`.
   - **Verified in `verify.log`:**
     - `RESOLVED P1#1 [caps + eos->length regression]: 9/10 capped (row0 regressed), pairs=1 -> concise_249984-C10=False, eligible=False`
     - `RESOLVED P1#1 [scale=0 cap, no regression]: capped_0=1, pairs=7/8 -> concise_249984-C8=False, eligible=False`
     - `RESOLVED P1#1 [whitespace visible on eos]: capped_85=1, regressed=[2] -> concise_249984-C10=False, eligible=False`

2. **8K (`8160`) `concise` is now supplemental; mandatory promotion gates are 250K C8/C10 only** — **RESOLVED**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L190-L198)
   - **Finding:** `ok` includes `concise_249984-C8`, `concise_249984-C10`, `speed_249984-C8`, `speed_249984-C10`, `native_249984-C8`/`C10` (for `q8`/`turbo`), and `visible_250k` only. No `concise_8160-*`, `speed_8160-*`, or `native_8160-*` keys enter `ok`; `8160` metrics and `caps` remain recorded as supplemental in `promotion.json` / `times.json`.
   - **Verified in `verify.log`:**
     - `PASS: analyze.py restricts concise/speed/native ok keys to p==249984`
     - `RESOLVED P1#2 [8K concise supplemental]: 8160 C8/C10 regress+cap+slower, yet q8.eligible=True (250K C8/C10 pass)`
     - `PASS [speed 8K slower]: q8.eligible=True (8K supplemental)`
     - `PASS [speed 250K C8 slower]: speed_249984-C8=False, eligible=False`

3. **Raw exact labels now scope `q8`/`turbo` to C10 prose only vs `max` all matched direct, active, and recall cases** — **RESOLVED**
   - **Refs:** [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L125), [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L166-L171), [integrity.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/integrity.py#L51-L58)
   - **Finding:** Unqualified `ok['parity']` is removed.
     - `q8` and `turbo` emit `ok['self_direct_prose_c10_only']` matching exactly their 2 scheduled `k=0` turns in `live.plan`: `direct prose C10` at `249984` and `8160`.
     - `max` emits `ok['self_max_direct_recall_and_active_english']`, `ok['raw_recall']`, and `ok['all_raw']` matching all 18 scheduled `k=0` turns in `live.plan`: 12 `direct` (`prose`/`code`/`edit` × `C8`/`C10` × `249984`/`8160`), 2 `recall` (`facts` `C10` `249984` `sc=0/0.85`), and 4 active `answer` (`think_mix` `sc=0.85` × `C8`/`C10` × `249984`/`8160`), plus `eight_vs_ten_raw` (`max recall C8 k=2 == C10 k=0[:8]` for `sc=0/0.85`).
     - `parity.json` now records `covered_cases` (each entry has `arm`, `op`, `label`, `prefix`, `c`, `scale`, `raw_turn`, `tokens`) and `cross_width`.
   - **Verified in `verify.log`:**
     - `PASS: live.plan base k=0 count=0`, `turbo0 k=0 count=0`, `q8 k=0 count=2`, `turbo k=0 count=2`, `max k=0 count=18` (`total=22`)
     - `PASS [baseline]: all 5 arms eligible=True; no 8160 gate keys; scoped parity labels & covered_cases match exact tokens (q8=2, turbo=2, max=18, total=22)`
     - `PASS [max active answer mismatch]: self_max_direct_recall_and_active_english=False, eligible=False`

## Additional Checks & Non-Blocking Notes
- **`quality.py`:** Now writes `quality.json` with `allow_nan=False` ([quality.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/quality.py#L34)).
- **`integrity.check_health` tightening:** Previously noted P2 gaps are now closed ([integrity.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/integrity.py#L77-L80)) — verified in `verify.log` that `blocks=0`, `post.ras < pre.ras`, `vr=0`, and `vr=122` each force `hw['ok']=False` and `eligible=False` for all arms.
- **Short native handling:** Read-only `live.log` snapshot confirmed `[(49, 'max', 8, 5, 146, 'eos'), (50, 'max', 10, 5, 146, 'eos')]`. In synthetic checks, `max` len=146 `eos` stays `eligible=True`, while `q8` len=146 `eos` sets `native_249984-C8=False` and `eligible=False`.
- **No automatic promotion:** Static AST audit confirmed `analyze.py`, `integrity.py`, and `quality.py` import no `subprocess`/`shutil`/network modules; [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L202) prints `'no automatic install'`.
- **Locked `score.py` (out of scope, intentionally unchanged, climb record only):** Unexecuted; static check confirmed `submit-wave`, substring `'S4_COMPLETE '`, `len(q['ids'])==256` (rejects native `max` #5 len=146), and `runs[0]`-only metadata remain. Bypassed by `analyze.py` / `integrity.py`.
- **INFO (non-blocking):**
  - [analyze.py](file:///srv/dev-bulk/builds/m5n/fast/swarm4/analyze.py#L91) still contains redundant `data['vr']<126`, tightened to `0<hw['vr']<122` by `integrity.check_health`.
  - Raw exact parity (`self_direct_prose_c10_only`, `self_max_direct_recall_and_active_english`) covers both `249984` and `8160` scheduled `k=0` turns (exact determinism check, not speed/concise); verified a 1-token mismatch in `q8` `8160` `direct prose C10` flips `self_direct_prose_c10_only=False` and `eligible=False`.
  - `replay.py` changed hash during the live run (`8a5a12e3...` -> `884c4dbd...`); outside this 4-file recheck scope.
