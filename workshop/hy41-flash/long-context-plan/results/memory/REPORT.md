# HY4.1 Flash TP3: resident capacity screen

**CPU estimates, not admission or concurrency results.** Under the logged large-arena budget, two independent 262,144-token slots at the launcher’s Q8 setting leave an estimated **1,104.8 MiB** on rank 0 after reserve. Four are **3,358.6 MiB short** there. Switching those four to Q5 still leaves a **1,072.6 MiB deficit** and changes the precision control. One 1,048,576-token Q5 allocation leaves only **44.0 MiB** beyond reserve. Rank 0 limits every cell. No eight-slot cell clears this screen.

Run `python3 -B screen.py` here to check the logs and regenerate `screen.csv` (24 cells × 3 ranks, integer bytes, including required bytes and deficits). Source paths below are under `../../../spd/src` at `bab5464607ea250e9eb080be51724f3fb4bc207e`; logs are under `../../../spd/work/cards`. No new hardware run.

## Historical observations vs budget

* `cert-bab54646-deep.log:18–24,617–630,683–688` logs a 1,048,576 Q5 allocation: **32,010,937,344 / 31,944,134,912 / 31,912,694,016 bytes** actually taken from arenas, ranks 0/1/2, after prefill buffers were attached. These are allocator counters, not device peaks. The preceding ROOM **plan** shows weights 23,530.7 / 23,467.6 / 23,446.9 MiB, decode plus draft 1,066.5 / 1,066.3 / 1,057.1, incremental packed cache and selected pools 5,764.1 each, prefill 166.2 / 165.8 / 165.8. The planned 244.5 MiB free on rank 0 differs slightly from the actual counter. Lines 1862–63 show 980,144 prompt tokens, not a last-position test. `../../../HANDOFF.md:6–14` reports a historical 30,852 MiB/card peak, **not** usable arena capacity.
* `tools/hy41_engine.cpp:279,343–361,413–423,973` sizes the far arena for one context, capped at 30.05 GiB requested. Use the logged rounded **30,772 MiB** arena less **200 MiB** mandatory reserve (`core/hy41_room.hpp:11–30`), hence **30,572 MiB** per rank for this screen. Shorter launches can request smaller slabs; multi-slot use would require a new allocation plan, not merely more clients. Neither nominal card size nor summed TP memory is the budget.
* Cross-check: `A-short-01.log:19,608–610,629–634` is a separate 32,768 Q8 run. The script reproduces both rounded ROOM cache increments (322.2 and 5,764.1 MiB) and the exact change in pre-prefill bytes behind weights on all ranks. Projecting the frozen workspace onto the short log overestimates total arena use by 11.20 / 11.34 / 11.81 MiB. This checks the arithmetic, not multi-slot overhead or an error bound.

## Allocation model

`C` includes the 4,096 generation reserve (`../../PLAN.md`, Capacity contract); use independent prefixes, no reuse. `tools/hy41_live/hy41_serve.py:27,71` chooses Q8 through 262,144 and Q5 above. Other cells are counterfactual, not parity claims. `core/hy41_layout.hpp:17–32,113–142` sets the runner maximum 1,048,576; this does not verify checkpoint or positional support.

Per slot **on each rank**, let A round bytes up to 256. From `core/hy41_step.hpp:45–74`, `core/hy41_far.hpp:20–30`, `core/hy41_far_step.hpp:22–30` and `core/hy41_rows_step.hpp:31–46`:

* Packed = `12 × A((C/4 − 512) × record)`; four-token records are 1,608 B Q5 or 2,376 B Q8 including scales. Packed history beyond 2,048 is **replicated**, not divided by three.
* Index tiles `T = 47616 + ceil((C − 190464)/12)` for these lengths. The mirrored prefix repeats per slot; only later index pools stripe. All ranks allocate the same maximum local extent. Index = `12 × (A(512T) + A(144T))` for FP32 keys and screens.
* Local = `30×1024×1152 + 12×(515×4608 + 64×512) + 2×4608` bytes for window rings, sparse near tiles, raw rings and far stage. Private `S = packed + index + local`. Four speculative rows share this state; they are not four independent sessions. Prefill aliases decode caches (`tools/hy41_prompt.cpp:158–171`). The draft borrows target sparse caches (`core/hy41_draft_engine.hpp:57–60`).
* Shared baseline per rank = logged deep arena taken minus `S(1048576,Q5)`, i.e. 25,960,455,168 / 25,893,652,736 / 25,862,211,840 B. Keep one full deep prefill and four-row scratch set, including scan and selected regions, even at shorter lengths. Add **246 MiB once** at 262,144 for 41 FP32 router copies (`tools/hy41_prompt.cpp:137–142,171`, `core/hy41_repack.hpp:13`). The script’s separate ROOM check subtracts the already-counted 2,048 near cache and includes row scratch (`core/hy41_attn_layout.hpp:131–138`, `core/hy41_prefill_model.hpp:58–66,178–195` for context-dependent prefill). Do not multiply the launcher's printed 5.641 GiB heuristic by slot count.

| C | Packed Q5 / Q8 MiB | Index MiB | Local MiB | Private Q5 / Q8 MiB |
|---:|---:|---:|---:|---:|
|262144|1196.58 / 1768.08|402.32|61.29|1660.19 / 2231.69|
|524288|2402.58 / 3550.08|566.32|61.29|3030.19 / 4177.69|
|1048576|4814.58 / 7114.08|894.32|61.29|5770.19 / 8069.69|

## Estimated signed margin by rank (MiB)

`30572 MiB − shared baseline − extra routers − slots × S`. Positive means room for further costs, negative means missing space under these assumptions.

| KV | C | Slots | Rank 0 | Rank 1 | Rank 2 |
|---|---:|---:|---:|---:|---:|
| Q5 | 262144 | 1 | +3908.0 | +3971.7 | +4001.7 |
| Q5 | 262144 | 2 | +2247.8 | +2311.5 | +2341.5 |
| Q5 | 262144 | 4 | -1072.6 | -1008.9 | -978.9 |
| Q5 | 262144 | 8 | -7713.3 | -7649.6 | -7619.6 |
| Q5 | 524288 | 1 | +2784.0 | +2847.7 | +2877.7 |
| Q5 | 524288 | 2 | -246.2 | -182.5 | -152.5 |
| Q5 | 524288 | 4 | -6306.6 | -6242.9 | -6212.9 |
| Q5 | 524288 | 8 | -18427.3 | -18363.6 | -18333.6 |
| Q5 | 1048576 | 1 | +44.0 | +107.7 | +137.7 |
| Q5 | 1048576 | 2 | -5726.2 | -5662.5 | -5632.5 |
| Q5 | 1048576 | 4 | -17266.6 | -17202.9 | -17172.9 |
| Q5 | 1048576 | 8 | -40347.3 | -40283.6 | -40253.6 |
| Q8 | 262144 | 1 | +3336.5 | +3400.2 | +3430.2 |
| Q8 | 262144 | 2 | +1104.8 | +1168.5 | +1198.5 |
| Q8 | 262144 | 4 | -3358.6 | -3294.9 | -3264.9 |
| Q8 | 262144 | 8 | -12285.3 | -12221.6 | -12191.6 |
| Q8 | 524288 | 1 | +1636.5 | +1700.2 | +1730.2 |
| Q8 | 524288 | 2 | -2541.2 | -2477.5 | -2447.5 |
| Q8 | 524288 | 4 | -10896.6 | -10832.9 | -10802.9 |
| Q8 | 524288 | 8 | -27607.3 | -27543.6 | -27513.6 |
| Q8 | 1048576 | 1 | -2255.5 | -2191.8 | -2161.8 |
| Q8 | 1048576 | 2 | -10325.2 | -10261.5 | -10231.5 |
| Q8 | 1048576 | 4 | -26464.6 | -26400.9 | -26370.9 |
| Q8 | 1048576 | 8 | -58743.3 | -58679.6 | -58649.6 |

This assumes reusable workspaces, not simultaneous private prefills or expanded draft widths. New per-session hidden taps/history, scheduler and page metadata, fragmentation, transfer peaks, additional scratch, host RSS and pinned staging remain unmeasured. Positive cells still require peak and host checks, exact serial controls, boundary tests and overlapping progress under the plan. No active, streamed or parked session count is certified.
