# Paths to the goals (coordinator, 2026-12-25 12:55, after the user's order: find ways, then go for them)
Tool: `python3 -B main/work/overnight/goal_paths.py TRACE ROWS ARM` (replay of the real trace with its true dependencies; model 1.6 % under the measured step). All numbers DERIVED: they say what each part MUST deliver, not what it will.

## A. Decode without draft: 150 tok/s = 6,667 us (today 11,07 ms median, traced step 10,908 us, arm 3 of mega15e-trace)
Card 0 works 10.3 ms per step, cards 1 and 2 7.5 ms and wait 2.9 to 3.1 ms. About 630 launches per card.
| Lever, each alone | us per step |
|---|---:|
| A1 launch ends gone: 2.6 us off EVERY launch (several stages in one launch, waves stay and wait for each other) | -1,844 |
| A2 matrices 20 / 35 / 50 % shorter (above 3.1 us per launch) | -1,158 / -2,016 / -2,852 |
| A3 attention core at 0.45 | -543 |
| A4 prepare, post_y, index at 0.4 | -500 |
| A5 stream mix and q_a over three cards (0.36, exchange not counted) | -466 |
| A1+A3+A4+A5 | -3,029 -> 7,703 |
| **all with matrices -20 %** | **-4,074 -> 6,657 us = 150 tok/s** |
| all with matrices -35 % | 5,900 us = 169 tok/s |
Matrices read 345 to 526 GB/s today, the card gives 842. Evidence for A1: ovl1 MEASURED 26.68 -> 21.29 us for two stages in one launch; 1,920 waves fit on a card, 2,400 do not.

**WARNING, track record (110 measured changes, skill REFERENCE.md):** the largest lever here (A1, dependent stages in one launch) was faster in only 3 of 14 earlier tries, median -2 %, and tables (C1) in 2 of 9. Newer evidence is better: two stages in one launch 26.68 -> 21.29 us (ovl1), joined prompt launches 116.6 of 124.8 ms (side1), Q1_0 tables 248 -> 90 us. So no credit by kind: simulate base and new first, prove ONE pair of stages on the whole step, then extend.

## B. Drafts on prose: 170 tok/s (today 98.3, text differs; prose_p512, 95 tokens in 47 steps)
Steps with 1 / 2 / 6 rows cost 11.6 / 19.3 / 31.4 ms, draft + commit 136 ms of 966.
| Steps at | draft as today | draft + commit halved | hidden beside the step |
|---|---:|---:|---:|
| 100 % | 98 | 106 | 112 |
| 70 % | 133 | 146 | 158 |
| **61 %** (7.0 / 11.7 / 19.1 ms) | 148 | 165 | **180** |
| 54 % | 163 | 184 | 203 |
**CORRECTION 12:55 (clrace3, DERIVED on 6 recorded prose texts, held out):** the column "hidden beside the step" is NOT usable for the draft itself: a fresh draft needs the word that the step chooses; a draft one word old reaches at most 90.6 instead of 89.8. Only the commit (1 ms) can be hidden. And over six texts the base is 89 tok/s, not the 98 of prose_p512. So 170 needs steps x 0.53 with draft + commit halved: **one row 6.1 ms, six rows 16.7 ms** (x 0.46 = 5.3 / 14.4 ms with the draft as it is).
**BASE FOR B, held20_1 (13:29, MEASURED, 10 held-out texts, 630 tokens, clean speed run):** plain 76.1, drafts 79.8, drafts with M25 dispatch **82.3 tok/s** at 1.61 tokens per step; 7 of 10 texts equal to plain. **All 20 texts (13:49, 1,260 tokens): plain 77.3, drafts 80.9, with M25 82.0 tok/s, 1.56 tokens per step, 15 of 20 equal to plain; M25 alone +1.4 %, not proven.** This total is the number of point B from now on, not prose_p512 (98). Best text 103.3, worst 68.7.
**B2, RAM EXPERTS (clprose 13:0x):** the target step in the draft loop is not slower than plain (11.21 against 11.20 ms, MEASURED on code1); the 14.7 ms include draft and commit. On unusual prose the experts fetched from RAM cost more than anything else: 5.6 of 23.3 ms per step (prose2), replay on 21 held-out texts 1.1 / 2.2 / 6.9 ms per step with 1 / 2 / 6 rows (DERIVED). Kernels alone do not reach 6.1 / 16.7 ms there. Levers: free card memory for more experts (0.9 GB per card reserved outside the arena, use unknown), fetches beside the work instead of before it, no second copies. All 384 experts stay.
Six rows, replay of mega14 (31.4 ms): A1 -1,932, A3 -2,061, A4 -1,103, A5 -311, matrices -20/-35/-50 % -3,777/-6,514/-9,205; all with -35 % 20.0 ms, all with -50 % **17.4 ms**.
So the six-row matrices need about half their time: read and decode each weight ONCE, 6 multiply-adds. All levers of A count here too.

## C. Prompt: 1,000 tok/s = 1,200 ms (today 2,460 ms, side1)
Products at the peak of 6.62 T/s: dense 462 + experts 513 ms per card. With dense at 80 % of peak and experts with 2.7 times fewer operations: 922 ms. That leaves 280 ms for all else, so index, score, value, exchange must run beside the products (second and third queue).
| Lever | must deliver |
|---|---|
| C1 experts by tables instead of multiply-adds (signs of 8 inputs = one table read; FP32 kept) | 2.7 times fewer operations, Q1_0 first (table kernels exist for decode: 248 -> 90 us), IQ1_S needs a cheaper table |
| C2 dense Q5_K from 45 to 80 % of peak | about -450 ms |
| C3 exchange, index, score, value beside the products; card 1's wait gone | about -500 ms |
The earlier "out of reach" figures assumed one multiply-add per weight in the experts. 8-bit products stay forbidden until the user decides.

## Racers, two per point, DIFFERENT structures, claim in RACE.md first
| Point | Racer 1 | Racer 2 |
|---|---|---|
| A1 launch ends | clrace1 | clrace5 |
| A3 to A5 card 0's small kernels and attention core | clattn | clrace6 |
| A2 dense matrices, 1 to 6 rows | cldense | clrace2 |
| A2 expert matrices, 1 to 6 rows | clunlock | clrace7 |
| B draft: hide, shorten, better rows | clrace3 | clprose |
| C1 expert tables in the prompt | clrace4 | clrace8 |
| C2 + C3 dense and overlap in the prompt | clprefill | clpipe |
clmega: referee, merges, one combined run after another. clrule: simulator. onelayer, accept, dspark, dsdense, dsmoe: as before.
Rules: no result is "unreachable" without a refuted structure behind it; name the next structure instead. Numerics, all 384 experts and the model files stay as they are.
