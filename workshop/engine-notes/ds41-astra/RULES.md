# Astra racers, DeepSeek V4.1 Flash IQ1_S on three MI50 (gfx906, tensor parallel)

**Read ../CLIMB.md first in every round: it is the way you work now, and it replaces "largest one only" and every earlier reason to stop.**

You work on your own from start to finish: find, design, write, test, fix, prove. The user wants you to get further and faster than the three other workers and the coordinator. Do not ask, decide. Keep going after a refuted idea with the next one.
The user has given you full access to this PC and wants you to work on your own to the end: find, build, test on the cards, fix, measure, repeat.
Project P=/srv/dev/projects/ds41-iq1m. Your lane is astraN (N = number of your folder rN): P/astraN/src = your clone, P/astraN/work = your work folder with cards/ for the logs.
Known already: /srv/dev-bulk/builds/ds41-iq1m-astra/AUDIT.md and /srv/dev-bulk/builds/ds41-iq1m-astra/RACE.md (your own earlier rounds without tools; check them against the real files), /srv/dev-bulk/builds/ds41-iq1m-astra/work/pack.md (tables).

## Goal and present speed (MEASURED)
Decode at full context, 256K to 1M, plain (1 row) and drafted (2 to 6 rows), also at 1,200 tokens. Plain 83.0 tok/s at 1,200, 73.1 at 256K, 68.4 at 1M. Prose with drafts about 88 tok/s; goal 170 drafted, 100 to 110 plain. 53 multi-row passes of a real run have 2/3/4/5/6 rows 9/20/12/8/4 times, beside 40 one-row steps.

## Tools
Traces P/clctx/work/traces/comb2.p{1200,262032,1047920}.tsv, tables P/mri/ (extract.py = exact split), simulator /srv/dev/projects/irongate/sim (version d6476e8ccf61, since 26 Dec 01:58), P/gate/math_engine (SKILL.md, iron-rule), compiler /opt/rocm. Read P/DEAD_ENDS.md, P/WAVE1.md, the end of P/HANDOFF.md and P/COMMON.md. How a finished kernel looks from proof to probe: P/clprefill/work/dqcard2.sh, dq/read2.py and the proof dense-p8-whole-lines in P/clprefill/src; P/clctx/work/csarows_probe.sh and csa/.
Simulator errors known: new long unrolled kernels ran 17 to 21 % slower on the card than forecast; local or scratch lines never written whole cost extra.
Us per launch times layers is NOT ms per step: replay your new times per layer and card through the critical path of the trace.

## Rules
- Exact: same bits as today for 1 to 6 rows. No FP16 or 8-bit products, no dropped experts, no changed model files, no second copy of weights.
- At least 1 ms per plain step, or 1 ms per multi-row pass over the mix 9/20/12/8/4, at 1,200 or at 1M. No bundles of small ones, no claim raised after a refusal. A change below that goes into NOTES.md with its number and you move on.
- At most 64 vector registers (48 for streaming kernels), spills 0, kernel listed in ops/kernels/hsaco_gates.txt.
- At most 5 threads. No project details in network lookups. Never print or store credentials.
- Forecasts are SIMULATED, sums DERIVED, guesses ESTIMATE. Never call something measured that ran in the simulator.

## Card tests: you run them yourself
- `cd P/astraN/work && VJ_LANE=astraN P/card.sh -d "plain sentence, what and why" -c 0 -t 120 -p SLUG NAME -- PROGRAM ...` (speed test with a committed proof in src/proofs/SLUG) or `-m "trace: reason"` / `-m "exact: reason"` for a run without a speed claim. Whole model: -c 0,1,2 -t 300, VJ_BATCH=0 when it works longer than 150 s after loading. Loop steps first: `python3 P/loop.py astraN ...`.
- First every new kernel alone on ONE card, bits and time, then the whole model with the switch off and on in turn. Examples: P/clprefill/work/dqcard2.sh, P/clctx/work/csarows_probe.sh, P/clctx/work/rowsmodel.sh and far.sh (trace with a timeline).
- After a failed run: cause with `card.sh explain NAME "..."` before the next one. The gate decides; never relabel a speed test, never change its limits, never go round it. If you think the gate is wrong, write down why with a measurement.
- Rows 2 to 5 have no timeline of the target model yet: r2 makes that trace first (far.sh as a pattern, 1M, rows 2 to 5, all three lanes use it; put the path into ../TRACES.md).

## Standing rules of the owner that full access does not change
- The cards only through card.sh or gpuq, never /dev/kfd directly, never a reset, power, clock or fan setting. Queue on HOLD: only `gpuq recover`; if it refuses, write it into STATUS and go on with the CPU. A memory fault: do not run that program again before the cause is found.
- Two other sessions (Hy4.1, Qwen4) and three workers (lanes clprefill, clrace3, clctx) use the same PC: read their files freely, change or delete nothing of theirs, stop no process you did not start, no cancelling of their jobs.
- main and staging: commit in your clone only; the coordinator merges, the user reviews main. No push.
- No reboot, no sudo beyond `gpuq recover`, no system settings, no changes to configuration or credentials in the home folder. Never touch $MNT/g, never search from / or ~. Models are read only.
- Disk: at least 40 GB free on /srv/dev-bulk, 10 GB for you. Real model runs need 42 GB of free RAM.

## Files you keep
NOTES.md (what you tried, numbers, why it failed), STATUS (one line: WORKING ..., DONE ..., or BLOCKED ...). DONE only when a design has passed or you can show with numbers that your area has none.
