I have enough. Here is my report.

---

# GPU queue, failures and way of working — auditor report

## 1. State: what exists and what was measured

Two card ledgers are the only run records:

- `/srv/dev/projects/hy41-flash/CARD-LOG.tsv` — 476 runs, 12-24 21:58 → 12-27 18:25.
- `/srv/dev/projects/ds41-iq1m/CARD-LOG.tsv` — 968 runs, 12-24 15:03 → 12-27 02:44 (DeepSeek parked).

1,444 runs = 3,298 card-jobs (card 0: 1,044, card 1: 1,189, card 2: 1,065); 937 runs claimed all three cards. Failures (rc≠0): hy41 185/476 (39 %), ds41 397/968 (41 %) — in card-jobs, 497/1,258 and 877/2,040 (40 % / 43 %).

| day | hy41 runs / fail | ds41 runs / fail |
|---|---|---|
| 12-24 | 32 / 15 | 603 / 255 |
| 12-25 | 222 / 81 | 267 / 120 |
| 12-26 | 133 / 57 | 96 / 22 |
| 12-27 | 89 / 32 | 2 / 0 |

Cause split (from `card.sh` exit codes and `card_gate.py`): hy41 31×rc=6 preflight, 24×rc=75, 7×rc=5 lane-busy, 113×rc=1 program failure. ds41 290×rc=1, 31×rc=2 bad invocation, 14×rc=75, 7×rc=124 timeout, 4×rc=143 SIGTERM, 4×rc=90 "change not active".

Conditions: every hy41 speed number above 8K is a `card.sh live` server run (6 h cap, `HANDOFF.md`), not a 180 s test. Latest installed hy41 build bab54646: 114.7 tok/s raw / 162.7 drafted at 8K, 111.5 / 225.7 at 980 K. ds41 parked at 81.9 tok/s drafted at 1M (`TRACK.md`: "today 81.9 = 12.2 ms per word"). Chats/drafts: hy41 drafts equal raw at every tested depth; ds41's scoreboard is real prose only.

Faults: 7 distinct page faults in `FAULTS.tsv` (12-25 03:05 → 12-26 00:25). The fault guard's store `/var/lib/gpuq-faults/` holds 15 lane blocks — 6 ds41, 8 hy41, 1 m5n — **all cleared with a written cause**. `resets.log` has 12 entries, all card 0, all 12-25, including one failure (`ret = -22`, 09:52:53) after which the boot id changes (PC restarted).

## 2. Findings

**F1 — "FULL FANS" drove the wrong fan wire until 12-27 12:52.** `gpuq-hyper/hyper.py:29` `FANS = {'/lpc/it8686e/control/3': 'MI50 blower'}`; the pre-fix copy `hyper.py.bak-20261227-swap:29` says `control/2`. `/etc/workstation/GPUQ.md` ("Fans") states the blower is it8686 channel 4 = `control/3`. So from 12-25 to 12-27 every hyper tick pushed a case fan while the real blower stayed on a curve that capped at 40 %. Consequence is measured: `hy41-flash/HANDOFF.md` "Measuring copy after the repair: reading 200K 239 tok/s, 1M 222 tok/s (182 and 179 before)" = **+31 % / +24 %**. Label: MEASURED (wiring, speed delta), DERIVED (attribution). Gain: every pre-12-27 long-context number in both ledgers is heat-limited, so up to ~25 % on all reading/writing figures is already banked, not gained. Effort: half a day (verify the service runs the new file, re-certify). Risk: low.

**F2 — the 82 °C runner stop makes long loads structurally impossible.** `COMMON.md` 10:25: "Loads over about 110 s of steady decode reach 82 C and stop (real24b, 138 s)"; 38 runs across both logs exited rc=75 at junction 81–83 °C (24 hy41, 14 ds41; e.g. `hy41-flash/CARD-LOG.tsv` 12-25 03:07 `ffn pack_ab2` j=82). `DEAD_ENDS.md`: "A card.sh test run (180 s) cannot read 64K." Label: MEASURED. Cost: 38 × 3 = 114 card-jobs (3.5 %) thrown away, and 64K/1M evidence only obtainable in the 6-hour server lane. Effort: one day of break tuning. Risk: medium — loosening meets the 95 °C/80 °C hardware guard.

**F3 — most ds41 failures were never explained; hy41's fault history is not in the repo.** Only 8 of ~30 ds41 lanes have `work/EXPLAINED.tsv` (main 11, clprefill 25, clmega 12, clctx 10, dsmoe 8, flow 4, clrace3 4, csa 3 = 77 lines) against 397 failures; `card_gate.py:5` `START = '12-25 00:05:55'` exempts everything earlier, i.e. all 255 failures of 12-24. hy41 keeps `EXPLAINED.tsv` (172 lines vs 185 failures). Meanwhile all 8 hy41 faults exist **only** as root-owned `/var/lib/gpuq-faults/lane-*.json`, and there is no hy41 `FAULTS.tsv`. Re-diagnosing 20 % of 383 unexplained failures at 30 min ≈ 38 h human time. Effort: days. Risk: dead ends get re-run.

**F4 — the 3-run/hour cap burns agent time, not card time.** `GATE-REFUSALS.tsv`: 246 refusals in two days, 145 (59 %) are "this lane has finished 3 card runs within the last hour"; clctx alone 107, in polling loops — 12-26 00:21:58→00:49:17, 24 refusals at ~46 s, and 17:38→18:26, 46 refusals at ~68 s. Worse, `card_gate.py:39` counts only rows containing `peak memory`, so runs that die before telemetry never count while successful lanes get blocked. Label: MEASURED. Cost ≈ 1.8 h of agent time for one lane, no card-time saving. Effort: hours (backoff, count every row). Risk: low.

**F5 — distrust card 0, not the x8 card.** 7 of 8 `FAULTS.tsv` rows are `<pci-0c>` (card 0) — the 8th is card 1. All 12 `resets.log` entries are card 0. Card 1 (the Gen3 x8 slot) shows one fault. Label: MEASURED (counts), DERIVED (routing conclusion). Gain: none directly, but it removes "x8 explains our instability" as a hypothesis and argues for keeping card 0 for CPU-cheap screens. Effort/risk: none.

**F6 — reset policy is already optimal; the queue pays for it.** `gpuq-noreset/cardreset.py:4-6`: of 79 December resets, 51 alone → 43 worked (84 %), 28 beside another → 14 worked (50 %), 8 of 28 froze the PC. `WAIT_IDLE = 660` blocks all card jobs per reset. Cost ≈ 2 h of card time in December plus two freezes. Label: MEASURED. Risk: a 4 % freeze risk remains.

**F7 — fixed load and pause costs dominate short tests.** `COMMON.md` (12-26): `VJ_HY41_LOAD=fast` → "31 s instead of 131, same bytes (hash MEASURED equal in far3)"; and since 11:43 every hy41 card program waits 10 s before starting. Arithmetic: 100 s saved per model load, plus 10 s × 476 runs = 1.3 h of card time per project, ~5.7 h of the 3,298 card-jobs across 4 days if both projects pay it. `gpuq-batch` (load once) is available and used by ds41 (`card.sh:36`). Label: MEASURED. Effort: hours. Risk: low.

**F8 — IronGate cannot replace card runs.** `irongate/sim/calib.py:12` hard-codes `/tmp/claude-1000/s/004247853335/scratchpad/`, so the README's own "Repeat: `python3 calib.py`" cannot run: the 4.7 %/15.1 % table cannot be re-measured. The README also says those numbers are "BEFORE any tuning" and belong to "the version before" 8a40d2d72d96, with known misses 15–30 % too fast and "in the older blind test nearly all forecasts are too FAST". `irongate-loop/SKILL.md`: "The simulator misses real faults (csaquad: bit-equal there, wrong on the card)". Verdict: safe to reject, unsafe to accept — keep the 41-pair one-card SCREEN. Label: MEASURED (broken path). Effort: hours to fix calib. Risk: an accept without a card run costs a fault, i.e. up to 11 min of queue plus reset risk.

**F9 — a fifth of hy41's evidence is gone.** 104 of 476 hy41 rows point at logs that no longer exist: 75 in deleted `kexp|dsexp|q8|flow|math|balance|plain2/work` folders, and all 29 `live` rows (`hy41-flash/live/` is gone) — those are the only 3-card runs of the installed engine. ds41: all 968 logs resolve. Effort: zero (stop deleting). Risk: the lead cannot check the live-engine runs.

**Unhandled items from `.local/state/climb/proposals.md` (108 entries, 12-26 → 12-28):** calib.py path breakage (`022206-4`, still broken — verified); `vifted` "deactivating" makes `hold_diagnose.py` refuse the documented "release without asking" path (`125241-0`); the Nano launcher passes `--purpose` not `--desc` and is refused by the mandatory-description rule (`125241-0`, affecting the live Mistral session); thermal SIGINT reaches only the bash wrapper, so later probes still launched after STOPPED (`031857-9` — consistent with the rc=75 rows continuing); `supervise.py` leaves the OpenCode child running (`193357-1`).

## 3. Contradictions and outdated claims

1. **Thermal stops disagree four ways.** `/etc/workstation/GPUQ.md`: pause 88 °C junction / 71 °C HBM, agent HBM stop 75, guard 95/80. `hy41-flash/COMMON.md`: "Heat stops 82 C junction / 72 C memory stay". `hy41-flash/HANDOFF.md`: "Hard pause at 79 or 70, the guard ends the engine at 81 or 72". `mi50-lead/SKILL.md`: "memory 75, junction 82". Only the 82 figure matches the measured rc=75 temperatures.
2. **Hyper threshold:** `gpuq-hyper/hyper.py:30` `on_at: 3` and `GPUQ.md` "3 or more jobs" vs `hy41-flash/COMMON.md`: "Full blower speed while 5 or more jobs wait".
3. **Power cap:** `GPUQ.md` and installed `/usr/local/libexec/gpuq/broker.py:291` (`160 <= value <= ceiling`) accept 160–200 W, but `gpuq-coordinator/OPERATIONS.md` last bullet says the cap range is "NOT INSTALLED, only staged in next/ … The installed monitor still needs exactly 200 W", and the staged version was 100–200 W. `switch-20261225-cap.log` shows a pause that never reached "switched and checked".
4. **p8 is both closed and first:** `TRACK.md` TRACK 2 "Dense layout p8 first" vs `ds41-iq1m/DEAD_ENDS.md` "Dropped 25 Dec 14:45" vs the 26 Dec correction in the same file: "The p8 layout is NOT a dead end; partly written 64-byte lines are." The newer line wins — card runs were spent on p8, dense-r64, dqlines1 before that.
5. **The enforced track file is stale.** `/srv/dev/projects/ds41-iq1m/TRACK` still reads `RAW+DRAFTS+PROMPT+LONG main clrace3 clprefill clctx astra1 astra2 astra3`, while `TRACK.md` records the user parking everything on 26 Dec 20:11. Card runs continued 21:42–23:40 on 12-26 and into 12-27.
6. **Who may clear a lane block:** `GPUQ.md` "[quote removed]" vs `hy41-flash/COMMON.md`: "[quote removed]"
7. **Reboots:** `mi50-lead` and `hy41-flash/COMMON.md` "[quote removed]" vs the `agent-reboot` block in `GPUQ.md` allowing any session to request one with owner approval.
8. **Two worth-thresholds on one queue:** hy41 needs 0.2 ms per step (`COMMON.md` "Nothing under 0.2 ms"), ds41's gate `MIN_US = 1000`.
9. **Admission vs reality:** `hy41-flash/sprint-1227b/ADMIT.closed` says session G was "finished by 2026-12-27T17:40Z", yet `live/server` runs continue at 17:47, 17:56, 18:14, 18:25.
10. **Two copies of the queue rules drift:** `gpuq-coordinator/GPUQ.md` (30 lines) lacks the `--desc` rule, hyper mode and the fault guard. `OPERATIONS.md` itself warns the block is duplicated in nine harness docs that must change together.
11. **Double-counted fault:** `FAULTS.tsv` lists `clrace3/long2_m12k` and `main/prose12c` 4 s apart with the same pid 1253970 and the same address 0x1226f5c00000 — one fault, two rows (+12.5 % on any naive count).
12. `hy41-flash/HANDOFF.md`: "The blower is at 100 % by its own curve" — true only outside hyper mode, and false for the 12-25→12-27 windows where the queue was long.

## 4. What I could not check

- `/var/lib/gpuq/jobs.db` and `/var/lib/gpuq/recover.log`: permission denied. So no queue-wait times, no hold counts, no proof that the 3/hour cap ever cost a needed run.
- The 79-reset figure exists only in `cardreset.py`'s docstring; `resets.log` holds 12 entries, so resets made outside this tool are not countable from files I can read.
- Whether the running `gpuq-hyper` service has loaded the fixed `hyper.py` (no systemd access).
- Whether ds41's `card.sh` sets a fast-load equivalent of `VJ_HY41_LOAD` (I found none).
- I did not open `$MNT/g`, `.env` files, saved chats, or the bulk build trees (`/srv/dev-bulk`), so the `m5n` lane entry in the fault store is only counted, not read.
