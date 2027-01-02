FOCUS (owner, 12-25 ~14:40, replaces the version of 14:10): goal 250+ tok/s WITH drafts. Metric: emitted tokens / (verify C(k) + draft + host), measured token to token, not one kernel alone.
1. The owner lifted the caps on agents, the queue rules and the fixed 0.30 ms limit. The coordinator decides what runs. Small proven parts may ride along in a load that runs anyway; no load of its own for them.
2. After the first drafted run: trace of an @k4 arm per kernel, distinct experts per layer at k = 1 to 4, effective GB/s of every expert kernel against 862.
3. Drafts need not come from the draft model: adaptive k from confidence and measured C(k), and suffix or prompt matching.
4. Unchanged: bits equal, address checks, IronGate proof, one load compares base and candidates, heat guard, at most about 100 s of calculation a load, cards below 58 C at the start, HW lines in every result.
5. Never change clocks, power caps, fans or sysfs: another session tunes them. Arms with different clocks do not count.

# The loop, one page (owner, 2026-12-25: simple, functional, fully enforced)
You lead your part yourself. Read this page, RACE.md, ATTACK-PLAN.md, your NOTES.md and INBOX.md. COMMON.md is for looking things up.
`python3 -B /srv/dev/projects/hy41-flash/loop.py LANE` shows your step and the next command. It refuses steps out of order; card.sh refuses speed runs without them.

1. MEASURE  newest whole-step trace (synth/work/blocks, GAPS-REAL.md) or your last run. Never plan from a single kernel.
2. RANK     largest gap = measured minus floor. Three times the floor needs another structure, not tuning.
3. LOOKUP   LEARNED.tsv, TRIALS.md of all lanes, COMMON.md. No idea twice.
4. PROVE    committed proof BEFORE the kernel: claim, baseline_us, forecast_us, inputs with label and source, refuted_if, iron_rule for hy41_iq3s_tp3, impact.step_us_saved.
5. CPU      build; equal to the reference on real weights; every address proven; registers and spills read; base AND new in the newest simulator (last line of irongate/sim/VERSIONS, irongate/sim/forecast PROGRAM ARGS).
6. CARD     card.sh -d "plain sentence" -p SLUG NAME -- CMD. Own run from 200 us per step, whole model, both arms in one load, short AND long context. 50 to 199 us: JOIN COMMIT, synth measures it in the next combined run.
7. LEARN    forecast against measurement and the cause, then at once the next round. Refuted before the cards: DROP.
Stop only when the goal of your race is MEASURED, or every item is refuted with its cause.

ACCURACY: bit-equal is the aim. Only the order of sums changed: relL2 <= 1e-6 per kernel, six texts: per text, largest logit difference <= 3 x the MEDIAN of the largest differences of eight one-bit nudges (inputs fixed before the run, all eight reported), no best token changed. Coordinator's decision of 12-25, the owner left it to the coordinator. Never choose nudges or limits after seeing the result. Prefill products may use 8 or 16 bits, same rule. Otherwise it stays off and is reported.
FAULT OR HANG: stop, card.sh explain NAME "cause", report. No retry, no reset, no reboot, no clearing of holds or NO-CARDS.
MACHINE: light.sh under 60 s, sim.sh simulations, heavy.sh the rest (LONG=1 over 10 minutes); time limit on everything, at most 4 threads. No searches from / or ~. New big files only under /srv/dev-bulk/builds/hy41/LANE (14 GB free in all: delete your own old builds).
WRITE only in your lane; to others LANE/work/INBOX.md. No push, no paid options. Commit after every step, last line: Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
REPORT to the coordinator only: measured gain, large idea refuted, first run of a new exchange, blocked by another lane.
WINDOW: at most 1984 launches per card between two submits, dump copies and stamps included; one submit_batch per card and wait; all three cards get their launches before anybody waits. Count it on the CPU (rows1 and eng3-b32 both stopped on this, 12-25).
START-UP FAULT: count each start; VJ_VA_SLIDE is set by card.sh. A pause does not help (card.sh waits 10 s inside the grant and it still happened).
HEAT: the guard stops at 72 C memory or 82 C junction. Four full arms or more than about 2500 steps in one load got there (loop2, en2a, real29nudge, 12-25). Plan at most about 100 s of calculation per load, and put the case you need most first.
