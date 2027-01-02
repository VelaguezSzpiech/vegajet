I read the entry docs, the two post-repair retest logs, the MRI trace CSVs, the thermal/fan/queue config and the live install. Report follows.

---

# Qwen4-35B-A3B swarm — audit

## 1. State: what exists, what was measured

The swarm engine is installed and certified. `/srv/dev/opt/vegajet-qwen4/current` → `8b0dc9d6-swarm-ablit-thermal` (COMMIT `8b0dc9d6`), kernels of `k10`, TP=3, 30 chats × 122,880 tokens, parked chats on SSD. Exactness stands: 106,992 tokens bench and 35,872 tokens live with 0 differences (`HANDOFF.md`), and the post-repair rerun reports "EXACT: 50595 tokens compared … 0 runs differ" (`swarm/log/retest2.log:73`).

Measured speed at ~118 K context, 30–60 s runs, per chat / without heat pauses / paused seconds (`swarm/log/retest2.log:53,56`, `swarm/log/retest.log:53,56`, last RESULT):

| chats | wall | no pauses | paused |
|---|---|---|---|
| 30 | 32.1–32.5 | 50.3–50.4 | 10.8 s of 30 (36 %) |
| 16 | 52.0 | 71.4 | 8.2 s of 30 (27 %) |
| 8 (+3 drafts) | 91.9 | 112.9 | 5.6 s of 30 (19 %) |
| 4 | 128 (HTTP only) | 155–160 (bench) | none measured |

Prefill of 118,016 tokens now takes 127–132 s at ~1,260 tok/s (`retest2.log:11`), against 160–180 s in `HANDOFF.md`. Step 19.4 ms at 30 chats; a 4-second run on cold cards gives 51.3 tok/s with step 19.58 ms and 0 pauses (`swarm/log/smoke27.log`). There is **no post-repair bench run at 4 chats and none at 1 chat**.

## 2. Findings

**F1 — the live install is not the certified build. MEASURED.** `current` resolves to `8b0dc9d6-swarm-ablit-thermal`, a folder `HANDOFF.md` never names; its README says "This thermal release includes host changes in source.tgz" and "The original host … remain in ../8b0dc9d6-swarm-ablit. CPU tests only." So the host that passed `live_test.py` is not the host now serving users. Gain: none, risk only. Effort: 1 h (compare `source.tgz` with the plain build, rerun `live_test.py`). Risk: a hot-host change is unvalidated; revert is one `ln -sfn`.

**F2 — the live heat guard is looser than the owner's rule. MEASURED.** `/etc/workstation/llm-thermal.conf:1-4` sets `JUNCTION_PAUSE=88`, `HBM_PAUSE=71`, resume `78/64`; `GPUQ.md` repeats it. The owner's rule is 82 °C core / 69 °C memory "stays"[quote removed]"C 0c:82/65 48:82/70"). If the live host reads that file, it runs 6 °C hotter than everything measured, and hotter than the point where card 45 previously produced memory errors (`COMMON.md` UPDATE 1, SAFETY). Max gain: a few % from later pausing; max loss: UE on a card. Effort: 1 h to set 82/69 and take one 60 s run at 30 chats. Risk: medium — but the current state is the larger risk. **Verify which limit the live binary actually loads before changing anything.**

**F3 — what heat costs now, and what cooling would give. Post-repair MEASURED at 8/16/30; 4 chats DERIVED.** Loss ≈ pause share, verified three ways: 50.4 × (1 − 0.356) = 32.5; 71.4 × 0.725 = 52.0; 112.9 × 0.813 = 91.9.

| chats | pause share | wall | pause-free | gain if cooling held the no-pause speed |
|---|---|---|---|---|
| 30 | 36 % | 32.1 | 50.3 | +57 % |
| 16 | 27 % | 52.0 | 71.4 | +37 % |
| 8 | 19 % | 91.9 | 112.9 | +23 % |
| 4 | ~15–18 % (DERIVED: 128/157) | 128 | ~157 | +23 % |

That is 963 → 1,508 tok/s in total at 30 chats, +545. Before the fan repair the same program at 30 chats paused 32.0 s of 60 (53 %, `swarm/log/clk3.log` via `LEARNINGS.md`); now 36 %. The remaining pause is **not** the fan curve: at 30 chats junction sits at 82 while card 48's HBM sits at 68–70 (`retest2.log:53`, "48:81/68"), and resume needs HBM ≤ 64. One blower at 200 W/card cannot get there — this is the hardware the owner is already buying. Do not promise the full +57 %: the achievable ceiling is the no-pause column, and only a measurement at 30 chats for 60 s tells how close a new fan gets.

**F4 — one hidden sensor can still kill a live session. MEASURED.** The VrMem1 trip on card 48 is 128 raw and a run hit exactly 128 (`HANDOFF.md`), latching a HOLD at 14:35:12 on 27 Dec; `retest.log` ends "gpuq: disconnected; check gpuq status before retrying". The engine's heat guard watches junction and HBM only. Gain: availability, not speed. Effort: hours to add the sensor to the guard with its own hysteresis. Risk: low.

**F5 — at 1–4 chats the step is fixed cost, not weights. Step budget, 118 K (`swarm/mri/trace_parts.csv`, 25 Dec build; today's step is 22 % shorter, so use for shape).**

1 chat, 6.09 ms step: exchange 1.08 (attn 540 µs + experts 543 µs, card 1 alone 1,624 µs = waiting), mixers 1.01, experts up 0.84, router 0.40, full attention 1.33 (select 259, values 323), linear attention 0.89, head 0.24 (floor 161). Fixed per-step parts (exchange, mixers, router, select) are 2.75 ms = **45 % of the step**. Weight floor per token is ~1.0 GB per card ÷ 840 GB/s ≈ 1.19 ms (`COMMON.md` derived budget), i.e. under 20 % of the step.

4 chats, 9.29 ms step: mixers 1.51, exchange 1.21, experts+router 2.38, full attention 2.28, linear attention 1.23, head 0.31.

**Ranked gaps, 30 chats, corrected critical path (`LEARNINGS.md`, sum 20.18 ms; final step 19.4):** mixers 3.04 vs floor 0.21 → **2.83**; experts up+down 4.83 (reading alone 4.3, or 2.7 if each expert were read once, `LEARNINGS.md`) → ~2.2; exchange 2.81 → ~2.7; index scan 0.68 at 2.5 K but 2.75 at 118 K vs a 1.39 ms floor (30 × 29,520 × 132 B × 10 ÷ 842 GB/s); linear inputs+output 2.40 vs 0.47.

The mixer gap is worth 1.5 ms at 30 chats (+8 %) if it is halved. Small rewrites are closed (`DEAD_ENDS.md`: pair rewrite measured 40.83 → 39.67 µs; shared-ticket pair forecast worse). What is *not* closed: `DEAD_ENDS.md` note of 26 Dec 02:05 reopens "mixer through group memory" (and "router single read") because they were refuted only by a forecast made before the simulator fix `d6476e8ccf61` — reopening by that note, not by me. Effort: hours for a re-forecast, days to build. Risk: the simulator has been wrong by 17–20 % on exactly these kernels three times.

**F6 — the pi client is still capped at 32 K. MEASURED.** `~/.pi/agent/models.json` sets `"contextWindow": 32768` for `qwen4-35b-a3b` while the server takes 122,880. Effort: minutes.

## 3. Contradictions and outdated claims

- `current/README.md` prints 338/94/62/46/29 tok/s as "Measured (27 December, this release)" — those are the **pre-repair** gate numbers, taken while the blower was capped at 40 %. Post-repair reality is 325/128/76/52/32. The README understates its own engine by up to 36 %.
- Same README, and `GPUQ.md`, say pause at 88/71; `HANDOFF.md` and every bench log say 82/69.
- `TRIALS.md` §3: "gpuq accepts only a 200 W cap … any other value locks the cards" — outdated, `GPUQ.md` now accepts 160–200 W with `--power-cap`.
- `TRIALS.md` §1: 28 tok/s at 30 chats, drafts off (25 Dec, pre-repair, pre-kernel work). Not comparable to 50.3.
- `HANDOFF.md` opens "the swarm engine is LIVE" and later says "The server is NOT running". Live means installed.
- `HANDOFF.md` gives 1 chat 338 pre-repair and 325 post-repair: the big-chat gains are real, the 1-chat figure moved the wrong way and is unexplained.
- 4 chats improved 94 → 128 (+36 %) while 8 chats only 62 → 76 — larger than pauses can explain; the two campaigns may not use identical tests. Treat the 4-chat end as unverified.

## 4. What I could not check

- Whether the server is running now, and whether `~/.local/bin/vegajet-qwen4` still points at `current` — no shell in this session.
- Which thresholds the live binary actually loads: 82/69 hardcoded or 88/71 from the conf.
- Blower RPM during the retest. `FANS.md` warns a Vifte update can undo the `/opt/vifte` fix, and no log records RPM; the whole post-repair analysis assumes the blower was no longer capped.
- Post-repair exactness at 8 and 4 chats (the 8-chat arm in `retest.log` was cut off before its EXACT line; `retest2.log` covers only 30 and 16).
- Contents of `source.tgz` in the thermal build — could not unpack it, so the "host changes" are unread.
