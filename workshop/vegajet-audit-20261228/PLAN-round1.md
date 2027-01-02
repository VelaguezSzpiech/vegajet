# Local model audit and plan, 28 December 2026

Eight read-only DeepSeek agents audited the setup (`reports/`). The lead checked the claims this plan rests on against raw logs.
No GPU runs were started and no engine was changed. Labels: **MEASURED**, **DERIVED** (arithmetic on measurements), **REPORTED** (an agent's finding, not rechecked).

## The answer in short
1. **Cooling is the biggest speed gain left** for long and many-chat loads, larger than any known kernel idea.
2. **Protect the work first.** There is no backup, and the system disk fell from 22 to 15 GB free during the audit.
3. **The heat limits were raised on 28 December**, and the installed Qwen4 and Hy4.1 builds that use them are marked "CPU tests only".
4. **One program that fixes every model automatically is not realistic.** Shared parts are, and a first version already exists (`vegajet-universal`).

## Where each model stands

| Model | State | Best current figures | Biggest loss |
|---|---|---|---|
| Qwen4-35B-A3B | installed | 30 chats at 118K: 32.5 tok/s per chat with heat pauses, 50.4 without. 16 chats: 52.0 / 71.4. 8 chats with drafts: 91.9 / 112.9 (MEASURED 27 Dec, after the fan repair) | heat pauses |
| Hy4.1 Flash | installed | 8K: 114.7 raw, 162.7 with drafts. 980K: 111.5 with drafts, reads 225.7 tok/s (project handoff) | heat when reading; search of the long context when writing |
| Mistral 5 Nano | another session is working on it | 10 chats at 250K: 80.3 tok/s per chat, 78.3 slowest (project handoff, 28 Dec) | dense matrices, 6.8 of 18.2 ms |
| DeepSeek IQ1_S | parked by the owner | about 76 tok/s with drafts at 1M (handoff; the older 81.9 included repeating text) | no single part is worth 1 ms |

## Phase 0: protect what exists (no GPU needed)

**0.1 Stop the system disk filling up.**
- 15 GB is free. Qwen4 may store up to 24 GB of saved chats on that same disk, so normal use could fill it.
- Lower that limit (`--park-gb`) or move the folder. This changes the live launcher, so it needs the owner's yes.
- What used the 7 GB during the audit is not known. Recently written large files explain only about 1.5 GB.

**0.2 First backup.**
- `/srv/backup` does not exist. The Git histories of the engines are about 0.8 GB in total, with thousands of commits that are on no remote.
- IronGate (6.6 MB) is not in Git at all. Put it in Git first.
- Back up: Git histories, IronGate, handoffs and notes, installed engine folders, agent memory. Not the models.
- Target today: the INTENSO drive (34 GB free, a different physical disk). The Hitachi, Toshiba, Samsung 850 and USB drives are mounted read-only. Never use `$MNT/g`.
- Then a second copy on an external disk. `restic` is already installed.
- **Done when** one repository and IronGate have been restored to an empty folder and match.

**0.3 Free space, only after 0.2 and only with approval.** Candidates on the system disk; no reference found in the start scripts searched, but check once more before deleting:

| Folder in `/srv/ai/work` | Size | Last written |
|---|---|---|
| `m5n-scratch` | 8.8 GB | 22 Dec |
| `ds-v4.1-flash-dfly2-b6` | 8.2 GB | 22 Dec |
| `deepseek-v4.1-flash-1214-gsq-rco-iq1m` | 7.9 GB | 23 Dec |
| `ds41-1214-dspark-q3` | 6.1 GB | 24 Dec (may belong to the DeepSeek drafts) |

Keep `hy41-engram-half`: Hy4.1 needs it. The build disk has 6 GB free, and Nano's builds use 38 GB of it. Agree with that session before cleaning there.

## Phase 1: heat

**1.1 Decide the limits (owner).** The records disagree:

| Where | Chip | Memory |
|---|---|---|
| Earlier owner rule in the Qwen4 handoff | 82 °C | 69 °C |
| `/etc/workstation/llm-thermal.conf`, 28 Dec 13:57 | pause at 88 °C | pause at 71 °C |
| Hy4.1 guard, installed 28 Dec | stop at 90 °C | stop at 72 °C |
| Machine guard, `guard.py`, same time (before: 90 °C) | trip at 95 °C | trip at 80 °C |

Recommendation: stay at 82/69 until the fan is fitted and both installed builds have passed a card test.

**1.2 What the new fan must do.**
- **Cool the memory of card 48, not only the chips.** At a low 1,282 MHz the chips stayed at 70 to 73 °C, but memory on card 48 still reached 69 °C and Qwen4 still paused 5 to 10 s a minute (MEASURED 25 and 26 Dec, before the repair).
- Card 48 also has a hidden memory-regulator sensor: 117 to 118 when idle, trip at 128. It tripped on 27 Dec at 14:35, after the repair. The other two cards read 40.
- So airflow per card matters more than fan speed. A separate fan per card or an even duct is better than one faster blower. If card 48 stays the outlier, check its thermal pads and heatsink contact.
- It needs high static pressure and a speed signal on the header the guard reads (it8686 channel 4). Below 300 RPM for about 6 s under load, the guard stops GPU work.
- Check the fan's current against the motherboard manual. If it is above the header limit, power it separately and use the header only for control and speed.
- A faster curve on the present blower was tried on 27 Dec and gained nothing.

**1.3 Same test before and after the fan, about 30 minutes each.**
- Same room temperature, 200 W, same limits, cards cooled down first.
- 5 min fan steps and restart; 20 min Qwen4 with 30 chats at 118K; 5 min fail-safe check.
- Log every second: chip, memory, regulators, hidden sensor, clocks, watts, fan speed, pauses.
- **Pass:** pauses under 5 % (36 % today), card 48 memory at most 66 °C, hidden sensor at most 120, no memory errors.

**What it can bring at most (DERIVED):** Qwen4 +55 % at 30 chats, +37 % at 16, +23 % at 8. Reading 980K with Hy4.1: up to about 1.8 times as fast, if all lost time is heat; that part is an estimate.

## Phase 2: free settings
- Qwen4 with 30 chats: 200 W against 175 W, and 1,725 against 1,282 and 1,386 MHz, 60 s each, same heat limits.
- Before the fan repair, 1,282 MHz gave 31.9 tok/s against 21.7 (MEASURED 26 Dec). It has not been repeated since.
- Nano's run at 175 W without pauses is **not** proof for 175 W: its chip reached 83 °C, which would have paused under the older 82 °C limit.
- Repeat after the new fan; the best setting will probably change. **Keep** a setting only if it wins by 5 % in two alternating pairs.

## Phase 3: correctness, before more speed work
1. **Test the installed Qwen4 and Hy4.1 builds on the cards.** Their README files say "CPU tests only". Use their own live tests. Return to the previous build if one fails.
2. **Hy4.1 is not fully repeatable beyond 2,048 tokens.** Two full reads of the same 3,497-token prompt gave different internal values. All 72 output words still matched (MEASURED, test build c8cbdc23). It is unknown whether the installed build does this. Read one prompt three times in one process, then compare layer by layer. Do not promote saved sessions before this is explained.
3. **Add the hidden card 48 sensor to the engines' own heat pause**, so that they slow down before the machine guard stops them.
4. **Client settings:** `pi` limits Qwen4 to 32,768 tokens (the server takes 122,880) and has no Hy4.1 entry.

## Phase 4: speed, one engine at a time

| Order | Work | At most | Note |
|---|---|---|---|
| 1 | Nano: finish and decide the index work in progress | +8.6 % measured at 10 chats (81.3 to 88.3), not installed | The other session owns it. Its INT8 variants change the output and need the quality gate |
| 2 | Qwen4: mixing of the four streams | about +8 % if halved (DERIVED) | 1.8 to 3.0 ms against a 0.2 ms floor. Forecast again with the repaired simulator first |
| 3 | Hy4.1: search of the long context | +19 % at 1M if perfect (DERIVED) | The known candidate brings only about 1 %. Needs a new idea, not more tuning |
| - | DeepSeek | - | Stays parked |

Start a kernel only if the CPU forecast shows at least 0.35 ms a step for Qwen4 or 0.2 ms for Hy4.1. Stop a direction after two misses with the same cause.

## Phase 5: shared software
- The engines are forks of one code base. `vegajet-universal` already plans launches from a model's features instead of its name.
- It is about half as fast: 99.6 to 104.1 tok/s on Qwen4 against 212 for the tuned engine. Conditions differ, so this is a rough comparison.
- Most of a step is spent in kernels tied to one weight format and shape. Those still need work per model.

| Step | Stop test |
|---|---|
| 1. Bring the card-exchange file back into `vegajet-universal`. Four engines have the same newer version, only `vegajet-universal` is behind | same output on Qwen4 |
| 2. One shared heat pause with one set of limits, including the hidden sensor | one pause and one resume logged per engine, no speed loss on cool cards |
| 3. One memory planner | predicts card memory within 2 % for all engines |
| 4. Let the measured cost model and the simulator choose kernel shapes automatically | finds a known good Nano or Qwen4 kernel without being told |
| 5. Run Qwen4 on `vegajet-universal` | at least 90 % of the tuned engine's speed. **If not, stop here** and keep only the shared parts |

## Phase 6: less waste
- 582 of 1,444 logged card runs failed (40 %) between 24 and 27 Dec (MEASURED). Record a cause for each new failure and fix the most common one first.
- The simulator's accuracy check is broken: it reads a deleted session folder. Repair it and keep its data in the project.
- 109 lines of repair proposals are waiting in `$HOME/.local/state/climb/proposals.md`. Sort them once: fix, reject or merge.
- Keep the logs of installed builds. REPORTED: 104 of 476 Hy4.1 log files are gone.

## Agent claims that were not accepted
- "Nano needs 600 tok/s for 100 visible tok/s." The tests stop at 256 tokens, most of which are thinking. Longer answers are not affected in the same way.
- "The chip is the only heat limit." Memory on card 48 still caused pauses when the chips were cool.
- "The 95 °C trip came in with the fan fix of 27 December." The file was changed on 28 December at 13:57, and GPUQ.md documents it.
- "Splitting Nano's index over three cards gives 101 tok/s." It rests on how `vegajet-universal` works, not Nano.

## Corrections to the lead's own earlier statements
- The blower did not go from 2,454 to 3,479 RPM. The old figure came from the case fans, because the two were swapped.
- 175 W as a "free" gain is a test to run, not a finding (see phase 2).
- The proposed new model compiler is replaced by phase 5, because `vegajet-universal` already exists.

## Not checked
Fan header current limit, a restore from backup, speeds under the new 88/71 limits, and why the system disk shrank.
