I read both engines' DEAD_ENDS/LEARNED, the loop scripts, the simulator docs and the proposal log. Report below; all card figures are quoted from the files with date and build.

## 1. Is the bottleneck real today?

The loop's cost is **not** per-run latency. `hy41-flash/CARD-LOG.tsv`, last 40 rows (12-27 12:39→18:25, builds `bab54646`,`8c872fe2`): 21 `spd` runs, 67–96 s on the cards each, ~2.7 min wall per run. That refutes "20–30 minute cycles" for probe work today.

Real costs, in order:

- **Load time eats the job.** `180 s` cap (`card.sh:9`, `t -le 180`), load `126/130/131/133 s` (LEARNED 12-25 15:25 `few1`, 20:32 `raw4`, 23:35 `raw8`, 12-26 01:42 `climb11`), leaving ~50 s of measurement. `VJ_HY41_LOAD=fast` gives **31.0 s, hash-equal** (LEARNED 12-26 02:51, `far3`) — and `card.sh`'s env line still sets only `VJ_ALLOW_GPU`/`VJ_VA_SLIDE`. The remedy lives in a prose line at the bottom of `COMMON.md`, not in the script. MEASURED (31 vs 131), but not re-measured on build `8c872fe2`.
- **Runs that die before launching.** 10 of 172 explained failures are the rule-9 start-up fault, still present *with* the VA slide: `needle3`, 12-27 02:06. This is driver/runtime, not ours.
- **Queue stall.** A HOLD cost six consecutive runs (`whole14`–`whole20`, 12-25 06:23–09:47). `ds41-iq1m/card.sh` retries `seq 20` × `sleep 60` and breaks only on `CARDS_DOWN`, not on the HOLD latch: 20 min of silent wall time per event.

Cause groups, `hy41-flash/EXPLAINED.tsv`, all 172 rows, tallied by primary cause (2.4 h of my reading, ±1): heat guard stops 25; time/lease limit incl. planned 58 s stops 38; queue closed/HOLD/cancelled 31; gate, manifest, VGPR/SGPR 20; accuracy rule 17; program or host bug 25; script/config 6; start-up CPF fault 10. Cooling removes the first 25; nothing else.

**Cardless-catchable: 38–44 rows (~25%)** — all 20 of the gate/manifest class (missing kernel in `hsaco_gates`, byte-less `SHA256SUMS`, 115 registers, SGPR spills), all 6 script/config, and ~15 of the 25 program bugs (`rows3` thresholds shared per card, `whole13` counter overlap, `acc1` capture-by-reference, `merged-long-a` unzeroed buffers — each later found "on the CPU with the real kernels").

Time claims: **"2-minute reload" true as measured, self-inflicted** (31 s available). **"20–30 minute cycle" false today for probes, true for a HOLD and for whole-model jobs with the slow loader.** **"278 files rebuilt" not verified** — no script I read emits it; `m5n/build_engine.sh` compiles ~37 kernels + ~96 packed objects via `xargs -P 4`; check with `ninja -n | wc -l` before optimising it.

## 2. Fixes, best first

**F1 — default the fast loader.** `hy41-flash/card.sh`, the `env VJ_ALLOW_GPU=1 VJ_VA_SLIDE=1 python3 …` word inside the `gpuq` wrapper: add `VJ_HY41_LOAD=fast`. Why: the load is a pure host→card stream; gfx906/PCIe3 has nothing to do with it. Gain: measurement window 49→149 s per job = 3.0× cases. Arithmetic: step 7850 µs = 127 tok/s (`GAPS-REAL.md`); the kept sprint of 21 runs bought 96.7→114.7 tok/s at 8K (LEARNED 12-27 18:16) ≈ **0.9 tok/s per measured run**; 2–5 whole-model runs per day currently lose their window, so +2–4 tok/s/day, discounted 0.7 → **+1.5–3 tok/s/day**. Exact. Refute: one dual-env run, compare the `loading … s` line and weight hash; **stop if fast ≥ 90 s or hashes differ.**

**F2 — make the queue refusal a 30-second decision.** `ds41-iq1m/card.sh`, the `for k in $(seq 20)` retry block: read `gpuq status` for the hold latch and break; unify with hy41's 4×15 s. Also fixes `--desc` on `nano` (proposal 20261228-125241-0). Gain: 10–18 min per HOLD event; the 12-25 event cost 6 runs ≈ 5 tok/s of progress. Realistic: ~1 event/week → **+0.7 tok/s/week**. Exact. Refute: stub `gpuq` returning `closed`, measure wall time; **stop if > 2 min.**

**F3 — one pre-queue dry load, and a strict manifest check.** `hy41-flash/card.sh`: (a) require the engine's existing `--check-only` whenever the argv contains `--mod` (`core/work/engine_check_only.log`, 18774 launches, already proven); (b) in the `SHA256SUMS` check, add `awk 'NF!=3{exit 1}'` — today `awk '{print $1"  "$NF}'` accepts a 2-field line, which is exactly how `p0b` and `far-p2112-c` died; (c) compare `--mod` `.hsaco` names against `hsaco_gates.txt` (catches `cut2`, `far-p2112-b`). Catches 7 of the 20 gate-class failures that occurred *after* the check-only existed. Gain: 7 runs ≈ **+6 tok/s**, realised ~+2/week. Exact. Refute: run the three checks over the last 30 `CARD-LOG` entries; **stop if they flag 0 of the 7 known-bad runs.**

**F4 — make the forecast error measurable.** `irongate/sim/calib.py:12`: `S` is a deleted session scratchpad (`/tmp/claude-1000/s/004247853335/`), so calibration cannot run; `card_gate.py` meanwhile pins proofs to the newest `VERSIONS` line, `d6476e8ccf61`, whose own note reads "TIME INVALID". Replace with `os.environ.get('IRONGATE_CALIB_DATA', …)` and add a `valid_for_time: yes/no` field the gate reads. Gain: not tok/s directly; it turns the 200 µs gate from a coin flip into a band. If it removes 1 in 6 refuted runs ≈ **+0.15 tok/s per run**, ~+1/week. Exact. Refute: refit; **stop if held-out error exceeds the README's 4.7 %.**

*Discounting:* history says fused ideas deliver about a fifth of forecast (`LEARNED`, `raw5`/`raw6`: +258 predicted, 258 slower). F1–F3 are plumbing, not fusions, so I apply 0.6–0.75, not 0.2; F1's 100 s/run is measured, not modelled. Others: all four are engine-agnostic — M5N and DeepSeek use the same gpuq, the same gate pattern and the same offline-calibration idea.

## 3. Looks like a bottleneck, not worth work

Heat stops (25 rows) — cooling solved; do not engineer there. The 180 s cap — it is what keeps the other team alive; today's probes use 67–96 s of it. The pre-grant `sleep 10` — `OPUS-LOOP.md` states it does not prevent the CPF fault. The start-up fault itself — hardware/driver; count starts with and without `VJ_VA_SLIDE`, do not hunt code. Rebuild wall time — unmeasured ("278" unverified), and builds run beside card jobs. More agents — the loop is gated by card slots; loading cores 9–11 once cost a step 12.4→17.9 ms.

## 4. Could not check

No shell/search, so I counted rc values only in two 40-row windows (19/40 failed early on 12-24/25, 7/40 on 12-27) — the full 476-row hy41 and 968-row ds41 logs are untallied. **`ds41-iq1m` has no root `EXPLAINED.tsv`**: its `card.sh:6` writes `$LANE/work/EXPLAINED.tsv`; I used `FAULTS.tsv` (8 rows, all UTCL2 page faults) and `DIAGNOSIS.md` instead, and did not open ~30 lane files. `calib.py` read only to line 40. The "278 files" source is unknown. Whether `VJ_HY41_LOAD=fast` survives in build `8c872fe2` is unverified — F1 starts with that check. I measured nothing on cards.

## Proposals: grouping and top ten


Ten most useful: (1) `calib.py` deleted path — unblocks calibration; (2) `hy41_hazard_check.py` 2 M-state exit → run per symbol; (3) `loop.py:84` float threshold, `2.05−1.05` rejected — sits inside the gate; (4) `build_engine.sh` n32bank overlay of 3 of 14 kernels plus lane headers — fresh builds still differ from shipped modules; (5) `rowdown.hip` missing `amdgpu_num_sgpr(32)` — strict gate and independent checker disagree on every expert kernel; (6) GPUQ hold release / `nano --desc`; (7) `hy41_work_score.py` stops at first `s_endpgm`, mis-crediting Down; (8) `spf replay.py` silently forces `VJ_HY41_SCREEN_ROWS=1`; (9) thermal guard signals only the bash wrapper, so probes keep launching after STOPPED; (10) `news.sh` unary-operator error printed by every ds41 run's tail.
