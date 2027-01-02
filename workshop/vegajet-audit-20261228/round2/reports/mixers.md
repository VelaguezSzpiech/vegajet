## 1. Real today: yes, measured, and bigger than the byte floor suggests

Live engine: kernels `k10`, source `8b0dc9d6` (HANDOFF, 27 Dec). Newest table: TRIALS §33, MEASURED 27 Dec 01:38–01:47 (cert1/cert2): 30x1 step **19.41 ms** = 51.7 tok/s/chat; 16x1 13.67 ms = 73.6.

My four fixed-cost parts, same 118K trace (LEARNINGS, trace after build 3ac4ba91, MEASURED): **mixers 2.90 ms / 1.91** (was 3.05), **router 1.05 / 0.84**, **exchange 2.73 / 1.91**, linear in+state+out 3.82 / 2.27. Sum ≈ 10.5 ms of 19.4.

Floors for the mixer pair (81 sites, 30 chats):
- memory **0.21 ms** (trace `floor_us` 105+105, DERIVED: weights read once per site, split over 3 cards);
- arithmetic **0.39 ms** (DERIVED, lanes/mix/work/BASE.md: 30·8192·(260+256) MACs ÷ 4·60·64·1.725 GHz = 4.79 µs per pair, ×81). So at 30 rows the mixer is arithmetic-bound *above* the byte floor — the "0.21" in circulation is the wrong floor to chase;
- launch floor **0.74 ms** (164 launches × 4.5 µs, below).

**Launches per step: ~820 per card** (trace_parts.csv, 118K/30: mixers 164, exchange 158, router 120, linear 90, attention ~230, rest). The host issues all of them as **one AQL submission per card per step** (`q4_runtime.hpp:2275` submit, `:2286` one blocking wait), so host cost ≈ 0. The cost is the **barrier bit on every packet** (`tools/m5n/m5n_hsa.hpp:274,318-324`): each kernel drains the whole card before the next starts. Price of one barriered packet, MEASURED on the smallest kernels in the same trace: full store 136.4 µs/30 = **4.5 µs**, linear norm 117/30 = 3.9 µs. 820 × 4.5 = **3.7 ms ≈ 19 % of the step**. Mixers+router = 284 launches ≈ 1.3 ms of that, and their per-launch time (17.9 µs) is 4× the launch price — so the rest is ramp/tail latency, not arithmetic (per group, one round is ~0.2 µs of maths). Answer to the supervisor's "why 7 %": arithmetic 2.4 µs, weights 2.7 µs, **~15 µs is start/end of each launch** — group memory is not the cause.

## 2. Four fixes, best first

**F1 — mixer down: move the fold+silu+Q8 bridge out of the down launch into the up.** `ops/kernels/q4/vj_q4_hc_ple.hip` `hc_down_quarter` (~496-600) writes the four quarter partials and runs an atomic counter, an agent-scope release fence and a last-group bridge on only 256–384 of 1024 threads; `ops/kernels/q4/vj_q4_mix.hip` `mix_stream` (~124-215) gains that fold as its first phase (it already reads `lo_xq/lo_xd`). Host side `q4_runtime.hpp` `dispatch_hc_mix` (965-1035) unchanged. Exact (same p[0]+p[1]+p[2]+p[3] order, same *0.25, same silu). Max **-0.30 ms** (mix lane's own tail estimate: 3.7 µs/site × 81); realistic **-0.15** (fusion has cost us before through VGPR/LDS: 8 KB + 4 KB here, watch 40 VGPR). Cheapest refutation: one-card probe `swarm-probe/mix_hc.cpp`, pair repeated, old vs new; stop if < 2 µs/site at 30 rows. Reusable by any engine with a two-stage low-rank adapter.

**F2 — mixer: one round instead of two.** Today down is 204 groups × 1024 threads (1.7 rounds) and up 240 × 1024 (exactly 2 rounds at 2 groups/CU — `vj_q4_mix.hip:133-134`, `q4_hc_batch.hpp:12`). `work/low32-ready.patch` (512-thread groups, ≤32 VGPR, 4 groups/CU, all 240 resident) is on disk, gated, never run on a card. Exact; forecast was +2 %, but the simulator is 17–45 % low on these kernels and prices the tail as issue-bound. Max **-0.5**, realistic **-0.25**. Refute: run the never-run `probes3/empty_card` first to fix the launch-rate floor, then the same pair run; stop if < 2 µs/site.

**F3 — router: one row tile for the 30 rows.** At M=30 the logits kernel is `mix_four16` (or `router_logits_pair8`) with `grid.y = 2` (`q4_runtime.hpp:1281-1290`), so the f32 router matrix (256×8192×4 B = 8.4 MB per layer) is read twice per site. `VJ_Q4_MIX_FOUR=32` selects the already-compiled `mix_four32` → grid.y = 1. Exact (per-row dot order unchanged). Measured 18.7 µs/site; floor 10 µs read + 4.5 launch. Max **-0.36** (9 µs × 40 sites), realistic **-0.24**. Refutation costs one env var in an 118K warm pair; stop if < 4 µs/site. Bolt-on for any engine: same GEMV, more rows per tile.

**F4 — exchange: card 1's x8 link carries half the wire (`q4_xchg` `ar_split`/`ar_stripe`).** A 3-card ring (reduce-scatter over card 0↔2 first, card 1 sends/receives one third) cuts card 1's share from ½ to ⅓: wire is ~26 of the 34.6 µs/site (DERIVED from LEARNINGS: 38.1 of 49.1 µs at 24 B/lane, scaled to 16.25 B/lane). Change `ops/kernels/q4/vj_q4_xchg.hip` `ar_stripe` (:479-560) and the `first += 32` loop at `q4_runtime.hpp:1137`; keep tags/cells. **LOSSY** — it re-rounds like AR_SPLIT (which passed: 98.75 % same prediction, 1 of 5,245 changed) and needs `STRICT=1 swarm/gate3.sh`. Max -0.8, realistic **-0.3**. Refute: three-card run, read only the exchange parts of the trace; stop unless they drop ≥10 % (3.4 µs/site).

Together, realistic **-0.9 ms → 18.5 ms → 54 tok/s at 30 chats**. Discount: I halved every max because the simulator has over-rated every short-kernel change since FRONT/SIX/DELAY, and two of these are fusions. My area alone cannot reach 70 tok/s: even at floors (0.4+0.3+2.0) the saving is 4.1 ms.

## 3. Looks like a bottleneck, not worth work

- **Exchange bytes.** 2.73 ms is genuine, but it is wire time on a Gen3 x8 slot; AR_SPLIT/STRIPE already took 1.0 ms, 8-bit packing lost to packing cost (70 of 80 sites), `early_out` was slower at 118K. Only fewer bytes help.
- **Mixer sites as one launch** (`merge_sites`, `q4_runtime.hpp:631`): measured slower 2026-12-22; remeasured with a ticket counter (32.6→58.1 µs). The mechanism (60 groups waiting on each other) has not changed.
- **Mixer weight bytes (0.21 ms)** and **router topk/plan** (~0.3 ms, 40 launches of 64 threads): at their floors.
- **trace_parts.csv itself**: its mixer rows sum to 1.82 ms at 30 chats, against 2.90 in the newest trace. Do not use those rows.

## 4. Could not check

Launch-rate floor on real hardware (empty_card never ran); whether all four 2048-wide streams must cross the wire or only the TP-split block output (would be a 4× byte cut if not — worth one look at `vj_q4_xchg.hip:158-201`); the set-product internals for linear-in (49 µs/launch vs 11.7 floor — the same disease, but the moe lane owns dense products since 11:20); nothing was run on cards.
