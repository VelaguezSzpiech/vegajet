I've read the fan/guard/heat surface (about 35 files). Findings below; every claim carries a path and a figure.

# 1. State: what exists, what was measured

Five software actors touch heat: `mi50-guard` (`$HOME/local-ai/scripts/guard.py`, runs `--interval 1`, all other limits are code defaults), Vifte's floor (`/opt/vifte/vifte/live_safety.py`), its fail-safe (`live_failsafe.py`), the curve file (`/var/lib/vifte/Configurations/Live cooling.json`), the queue boost (`/srv/dev/projects/gpuq-hyper/hyper.py`), the hidden-sensor watcher (`scripts/vrmem1_watch.py`), plus each engine's own pause logic.

Measured, before the fan repair (2026-12-25 13:41–14:51, 70 min, 958 samples at `gpu_busy≥80` on 0c, `run/log.csv`): junction max 83 C, HBM max 70 C, edge max 61 C, VR gfx 42–60 C, VR mem 33–44 C, `power1_input` 64–234 W, blower channel reading 46–2,472 RPM. Same period, other cards (`/srv/dev/projects/hy41-flash/hwlog.tsv`, 10,728 samples, 12-25 13:49 to 12-26 23:58): HBM max 0c 69, 45 66, 48 71 C; cap column always 200.

Measured, after the repair (2026-12-27 13:14–14:11 and 12-28 12:38, `run/log.csv`): junction max 78 and 76, HBM max 65, edge avg 49.9 C (was 54.6), VR gfx avg 47.5 C (was 53.4), RPM 3,401 avg at load, max 3,515. Swarm `retest` (27 Dec, live engine, 118k context, 30/16/8/4 chats, heat pauses active, `swarm/log/retest.temps`, 650 samples at 0.5 s): junction pegged at 82 on 0c and 48, 80 on 45; HBM max 48 = 70, 0c = 66, 45 = 64. Bench with pauses 30×1 = 32.5 tok/s vs 51.7 without (`/srv/dev/projects/qwen4-race/HANDOFF.md`); 36 % of the time paused.

Repair effect on speed: 30×1 with pauses 28 (`HANDOFF.md` old table) → 32.5 (27 Dec retest) = **+16 %**.

# 2. Findings

**1. The chip junction, not HBM and not the VR, is what limits all three cards — before and after.** Everything else is 6–40 C from its limit. `run/log.csv` before: junction 83 / HBM 70 / VR mem 44. `swarm/log/retest.temps` after: junction ≥82 in 6 of 6 phases; HBM ≥69 on 5 of 650 samples (card 48 only). Old trip record `run/TRIPPED.cleared-20261222-093029-owner`: `junction=90.0 ... edge=66.0 mem=67.0 (limits ... 80.0C, junction 90.0C)` — junction hit first with 14 C of margin on edge and 13 C on HBM. MEASURED.
Gain ceiling: pauses cost 19.2 tok/s per chat at 30 chats (51.7→32.5, +59 % if all removed). Effort to test: half a day. Risk: none; it is the ceiling every other item must be judged against.

**2. A better fan will not remove the 82 C pauses by itself — check before buying.** The blower is already at 100 % through the whole load (`run/log.csv` after: avg 3,401 RPM, max 3,515; `run/offline-parity-8122db-offline-flagoff.fan.csv`: duty 46 %→2,045 RPM, 100 %→3,479). Making the curve earlier was already tried and gave nothing: 100 % from 53 C instead of 62 C → 30×1 32.1 vs 32.5 tok/s, 16×1 52 vs 52, VrMem1 peak 125/128 (`HANDOFF.md`, "Steeper blower curve … not saved"). So software has no headroom left and the 40 %→100 % step (≈1.9× RPM) bought only 1 C of junction, 4 C of HBM, 5 C of VR gfx. DERIVED. The gain is in per-card airflow or lower power, not in a faster single blower. Effort: 2–4 h to decide. Risk: buying a fan that repeats the 27 Dec result.

**3. Card 48's memory voltage regulator is a live trip, 43 minutes after the repair.** `run/TRIPPED.cleared-20261227-143722-owner`: `hidden VrMem1 raw=128 limit=128 uid=<machine-id>`, epoch 1798378512 = 13:35 UTC / 14:35 local, i.e. after the 12:52 fix. Today `run/vrmem1` reads 118 at idle and `run/vrmem1.devices` reads `<machine-id>=41 <machine-id>=41 <machine-id>=118` — card 48 idles 77 raw above the other two and only 10 below the trip, against the 111 idle documented in `$HOME/local-ai/RIG-POLICY.md`. MEASURED. No engine watches this sensor (`HANDOFF.md`: "[quote removed]"). Gain: not speed, but this is the only sensor that has already killed a bench run post-repair. Effort: hours to raise the watcher margin or map raw→°C; a day to find why idle raw rose 7 since 12-11. Risk: a repeat trip on any long run.

**4. The guard's junction trip was silently relaxed 90 → 95 C on 27 December.** `scripts/guard.py.bak-20261227-swap:326` `--jct default=90.0`; `scripts/guard.py:327` `--jct default=95.0`, in the same commit as the fan swap. `/etc/systemd/system/mi50-guard.service` passes only `--interval 1`, so the code default is what runs. Now the engine pauses at 82 and the guard kills at 95 — a 13 C band in which 36 % of the time is spent. MEASURED. Gain: none; this is a safety regression hidden inside a cooling fix. Effort: 1 h + owner decision. Risk: allowing junction to 95 C is 1 C above the firmware-adjacent region for a 6-year-old card.

**5. The guard no longer has a curve, and two processes write the same PWM channel.** `guard.py:126` `BLOWER_CURVE_C_PCT` (40 %@35 C … 100 %@55 C) and `target_blower_pwm` (`155`) are never called from `main`; the guard only writes 255 on a trip (`363`, `374`). `/etc/workstation/FANS.md` presents that curve as live. Real control is Vifte (`live_safety.py`), which the guard then races when it trips. Also `guard.py`'s warn at HBM 75 (`416`) fires after the engine has already paused at 69. DERIVED. Effort: 1–2 h. Risk: two writers on `pwm4` means the last writer wins, at the worst moment.

**6. Every heat limit in the rig, and where they disagree.** All on the same three cards:

| Where | Pause/target | Trip/kill |
|---|---|---|
| `/etc/workstation/llm-thermal.conf` | 71 C HBM, 88 C junction (resume 64/78) | — |
| Live engine README (`8b0dc9d6-swarm-ablit-thermal/README.md:60`) | same 88/71 quoted as operative | — |
| `HANDOFF.md`, and the measurement | **82 C junction / 69 C HBM** | — |
| `scripts/guard.py:320,327,328` | warn 75 C edge/HBM, 80 junction | 80 edge/HBM, **95** junction, 80 VR |
| `live_safety.py:27,30,172` | ramp 45→20 % … 62→100 % HBM; 58→20 % … 70→100 % junction/VR | ceiling 62 HBM / 70 junction → 100 % |
| `Live cooling.json`, "MI50 shared blower · hottest GPU" | 30 % at 48 C, 60 % at 55 C, 100 % at 62 C junction | — |
| `mi50-fan-curve-header4-c801e5` (unused script) | 43 C start, 35 % floor | 75/80/85 C steps, 255 at 85 |
| `RIG-POLICY.md` | agent HBM stop 75 C | firmware 94 C; VrMem1 raw 128 |

Three disagreement classes: the **64/71/75/88** figures in the config and RIG-POLICY are not what pauses jobs (measured 82/69); the Vifte JSON curve saturates the blower at 62 C while `AUX_RAMP` allows 20 % at 58 C — two floors for one fan; and the unused `mi50-fan-curve-header4-c801e5` targets `GPU_PCI <pci-0b>`, which is not one of the three BDFs. Effort to unify: 3–4 h, 1 day of validation. Risk: tuning against the wrong number gives the 27 Dec result again.

**7. What a new fan must achieve, and what breaks if it does not.** Must: 12 V 4-pin PWM on it8686 channel 4 (`FANS.md`), deliver ≥ the measured 3,461–3,515 RPM at 100 % (`final-checks-...fan.csv`, `run/log.csv`), start reliably at 35 % (the 4 s kick-start, `live_safety.py:199`) and again from 0 % (`197` returns 0.0 at idle), report a tach on `fan4_input`, and hold RPM > 300 whenever any card is busy (`guard.py:431`, `live_safety.py:161`). Breaks if fitted elsewhere: a fan on it8686 ch2/ch5 or the it8792 leaves `fan4_input` at 0 → guard trips after 6 s (`435`) and kills inference; `hyper.py:29` `control/3` and `live_failsafe.py:20` would drive an empty header silently, and `hyper.py:110` requests 100 % on a 40 %-clamped channel without an error; a fan whose minimum duty is above 40 % (`guard.py:167` floor `max(102,…)`) will stall-trip. Effort: 2 h to write the checklist. Header current, static pressure and duct data are in no file I could read.

**8. The clock-pin detector cannot see the real pin.** 3,991 of 10,728 `hwlog.tsv` samples sit at sclk 925 MHz with mclk 1140 — the guard requires `mclk ≤ 400` (`guard.py:396`), so this state never trips it. Whether 925 is throttling is not decidable from these files (the deliberate 1,282 MHz experiment confounds the histogram). MEASURED / GUESS on cause. Effort: 1 h to add the `sclk≤1000, mclk=1140` case as a warning. Risk: low.

# 3. Contradictions and outdated claims

- `hwlog.tsv` ends 2026-12-26 23:58 (epoch 1798324708): it is pre-repair data and cannot describe today.
- `HANDOFF.md` gives `current` → `8b0dc9d6-swarm-ablit`, but `current` resolves to `8b0dc9d6-swarm-ablit-thermal` (a separate directory exists for both). The live build is not the one documented.
- `llm-thermal.conf` 71/88 versus `HANDOFF.md` 69/82 and the retest showing 82: the config is documented as operative in two places and is not what pauses.
- `RIG-POLICY.md` (11 Dec) says the guard trips at 95 C junction; the 22 Dec trip printed 90.0. Doc ahead of code, code then changed to match, no note.
- `FANS.md` "12 % (about 520 RPM)" against `run/log.csv` showing 2,472 RPM on that same header while it was driven to 100 %; after 27 Dec nothing logs `fan3` any more, so the current case-fan speed is unverifiable and the "which fan is which" evidence is now one-sided.
- `FANS.md` says ch5 has no tach; `Live cooling.json` pairs `control/4` with `/lpc/it8686e/fan/4`.
- Newer evidence closed two older claims: the "clock drops when hot" hypothesis is refuted in `HANDOFF.md` ("steps grow … not because of heat or clock"), and the steeper-curve idea was measured and closed 27 Dec. I do not reopen either.

# 4. What I could not check

Per-header current limit, connector type, duct geometry and the blower's airflow/static-pressure spec: no file states them; they must come from the X399 AORUS PRO manual and a measurement. VrMem1 raw units are not mapped to °C (GOLDEN G-HW-14/16 not read). Per-card VR and junction during the 12-25 window: I read `run/log.csv` (card 0c) and not `log-0000_45_00.0.csv` / `log-0000_48_00.0.csv` in that period. Whether the 13:35 VrMem1 trip was heat-caused: no VR or ambient record at that instant. `$MNT/g` skipped as instructed.

# 5. Thirty-minute acceptance test (run identically before and after)

Setup: 10 min idle (all HBM ≤45 C), `gpuq-safety` active, blower set to manual through Vifte so the **fan** is under test, not the curve; power cap 200 W; log 1 s samples of 3× junction/HBM/edge, 3× VR gfx/soc/mem, `power1_input`, sclk/mclk, `fan4_input`, `run/vrmem1`; record room temperature (±2 C or repeat).

- **A, 0–2 min, fan sweep:** 0, 10, 20, 35, 50, 75, 100 % for 15 s each. Pass: >300 RPM within 6 s at every duty ≥20 %; ≥3,400 RPM at 100 % (or ≥0.9× the new fan's spec); no `TRIPPED`.
- **B, 2–6 min, restart:** 0 % for 60 s, then demand 35 %, three times. Pass: spins up inside the 4 s kick window every time, never 0 RPM while a card is busy.
- **C, 6–26 min, soak:** the same fixed load both times — 30×1 at 118k (`swarm/final_run.sh`), 20 min. Pass: junction max ≤79 C every card, HBM ≤66 C, VR gfx ≤60 C, paused time ≤15 % (from 36 %), VrMem1 raw peak ≤120, RAS 0 UE / 0 DE.
- **D, 26–30 min, fail-safe:** `systemctl stop vifted`; `live_failsafe` must read back 255 on ch4 and 102 on ch3, then restart and confirm the curve re-applies.

A fan that fails A, B or C is not an improvement over the 27 Dec repair, whatever its spec sheet says.
