# Pruned IQ1_S without RAM offload: result and close-out (2026-12-25)
**Status: closed by the owner on 2026-12-25. Do not resume unasked.** Nothing was committed, merged or put into the live engine.

## Question
Can IQ1_S run fully in VRAM by dropping rarely used experts, and does that help towards 200 tok/s with drafts?

## Answer
Do not drop experts. If the RAM wait ever limits speed, lower the selection key of experts outside the cards by 0.1 instead ("prefer VRAM, medium").

MEASURED, six-row steps, 1,024 tokens per text, 2.4 GB per card kept free for the draft model. KL = distance to the original model, change against full IQ1_S.

| Version | chat KL | chat RAM experts/step | chat ms | code KL | code RAM experts/step | code ms |
|---|---|---|---|---|---|---|
| full | 0 | 34.8 | 49.7 | 0 | 4.1 | 46.0 |
| key -0.03 | +0.006 +- 0.006 | 27.4 | 48.9 | -0.000 +- 0.001 | 2.6 | 44.8 |
| **key -0.1** | **-0.005 +- 0.009** | **16.1** | **46.7** | **-0.002 +- 0.001** | **1.3** | **44.0** |
| key -0.3 | +0.030 +- 0.022 | 8.1 | 46.0 | -0.002 +- 0.002 | 0.2 | 44.1 |
| drop rarest 8 % | +0.064 +- 0.025 | 11.9 | 46.1 | -0.001 +- 0.001 | 2.7 | 46.2 |
| drop 17 % | +0.125 +- 0.041 | 0 | 44.5 | +0.002 +- 0.004 | 0 | 44.5 |

Noise (full run twice): KL within 0.0003, same top token 99.5 % or more.

## Today's live pruned engine against IQ1_S (KL to the original, lower is closer)
| Text | live engine | full IQ1_S |
|---|---|---|
| code | 0.089 | 0.156 |
| technical | 0.269 | 0.392 |
| prose (GPL-3 licence, known by heart) | 0.163 | 0.062 |
| chat | 1.002 | 0.581 |

So IQ1_S is not better across the board.

## Limits
- One text per type; key arms and "drop 8 %" only on code and chat. Full and "drop 17 %" ran in another run, so differences of about 1 ms may be run-to-run.
- The original model itself has the highest loss on the chat text; judge chat by KL.
- Draft acceptance was not measured: the draft model gave wrong values at the time.
- The key change depends on which experts are on the cards; a new placement changes the result.

## Not done
- 8-bit experts, 4-bit attention, all combined (N3 to N5): left out by the owner. The 8-bit arms of N1 and N2 are INVALID (the switch was read at load and never took effect).
- 60 coding and maths problems (work/gen.sh): never ran. For a restart, lower VJ_GEN_SEC from 170 to 100: loading takes over a minute of the 300 s limit.
- At least three texts per type, and a keep list that includes chat text.

## Files
- work/noram.patch: whole code change against 26c75802 (also uncommitted in src/, branch iq1m/noram). Contains the 8-bit trial of lane xdown.
- Key change: `set_expert_keep(path, err, penalty)`; test tool work/mix.cpp, run script work/mix.sh.
- Expert lists: work/{p8,k90,k83}.place, made by work/lists.py.
- Results: work/result-mix.txt, work/result-per.txt, work/result-per-token.npz (loss, KL and top token of every arm); card logs work/cards/.
- The raw logits (12 GB) were deleted after that; mix.sh and lossy.sh make them again. mix.py, per.py, lossy.py, kl.py and same.py need them.
- Chat and code routes: work/out/q-ref1/all.trace.
- Details in order of time: work/NOTES.md.
