# Qwen4-35B-A3B · 30 independent decodes × 118K · 3× MI50

**NO-GO for 85–100 tok/s/chat with these changes and a 5% quality limit.**
Not a proof of physical impossibility. The measurements do not identify an exact hardware floor.
CPU-only audit; times below are ms per batch step, not aggregate token rates.

## Baselines and critical path
HANDOFF.md:43,61: exact 19.41; opt-in Turbo 18.35 (FP16 state + 512/2048 attention).
Reciprocals: 51.52 / 54.50 tok/s/chat; reported averages 51.7 / 54.9 exclude heat pauses.
85 / 100 require 11.765 / 10.000: save 7.645 / 9.410 exact or **6.585 / 8.350 more** Turbo.
`swarm/mri/trace_parts.csv` 118K,30,drafts=0 sums to **18.9157**, not either baseline.
Do not add the drafts=1 trace, invent a Turbo breakdown, or assign the 0.4943 residual to sync.
`export.py` charges the longest working rank per segment plus its exchange, not every peer's wait.

| Critical component | Trace | CSV floor (862 GB/s) | One-read at 1 TB/s → W4 | HBM delta |
|---|---:|---:|---:|---:|
| Linear in |1.4688|.3508|.3024 → .1601|.1423|
| Linear out |.9260|.1163|.1003 → .0531|.0472|
| Full in |.7771|.1316|.1134 → .0600|.0534|
| Full out |.2959|.0517|.0446 → .0236|.0210|
| Shared expert (inside up/down) |not isolated|—|.0501 → .0265|.0236|
| Experts up / down incl. shared |2.7902 / 1.9852|—|routed below|—|
| Mix attention / experts / head |.9284 / .8732 / .0226|.105 / .105 / —|.0905 / .0905 / —|—|
| Router / head |.8054 / .7153|.0487 / .1613|.0420 / .1391|—|
| Linear state / full store |1.5063 / .1364|—|—|—|
| Index / select / scores / values |.5147 / .2671 / .6906 / .6520|—|—|—|
| Exchange attention / experts |1.5011 / 1.4605|—|—|—|
| Begin / ngram / draft in / pick / undo |.0208 / .4409 / .1219 / .0090 / .0063|—|—|—|

## W4A4: instruction throughput is not step throughput
Assume signed W4 + FP16 scale/32 (18 B vs Q8_0 34 B), A4, all dense proxy bytes eligible.
`export.py` uses rounded matrix sizes; full in includes index work, not necessarily Q8.
Dense+shared one-pass bandwidth delta **.2874** (.3334 at 862 GB/s), not a runtime prediction.
At 60×64 lanes × 1.725 GHz, granting one dot/lane/cycle, gfx906 v_dot4_i32_i8 →
v_dot8_i32_i4 raises ideal peak 26.50 → 52.99 TMAC/s. Dense+shared dot-only times in table order:
.322/.107/.121/.047/.053 → .161/.053/.060/.024/.027. Take max(HBM, MAC), never add savings.
Even halving all four measured dense times buys only 1.734; tiling, scales, A4 packing,
reductions and BF16 work do not halve. `vj_q4_mix.hip` mixer/router/head are separate work.

`vj_q4_moe_grp.hip` describes four-row grouping; actual `trace_launches.csv` uses `vj_q4_moe_l.hip`
Task8 streams. Plane8 bytes/32: Q4_K 20, Q5_K 24, Q6_K 28, shared 34 (not GGUF disk sizes).
Up layers 24 Q4 + 16 Q5; down 16 Q5 + 24 Q6. Rank 1 width 192, hidden 2048, 40 layers.
For common U=85–105, B=40×192×2048×U/1e9; once per unique expert, 1 TB/s:
- Up 1.35B = 1.805–2.230 → 1.125B = 1.504–1.858; delta .301–.372.
- Down .825B = 1.103–1.362 → .5625B = .752–.929; delta .351–.434.
- Routed total **2.908–3.592 → 2.256–2.787**, saving .652–.805 (22.4%, not half).
240 picks/layer cost only .427 → .214 ideal dot ms. Weight traffic dominates this model.
Quant + reduce alone measured .372; repeated chunks, cache hits and per-layer U are unknown.
Partial exact weight subtotal .973 + routed = **3.88–4.56**, not a whole-step floor.
`vj_q4_kquant.hip` uses offsets and split scales; symmetric W4 discards information, A4 adds
outlier/clipping risk. No evidence either fits 5%. Gate the combined opt-in against exact on
fresh text, executable code, math and long retrieval with confidence intervals; keep exact default.

## Pruning, placement and exchange
Uniform distinct picks: 256[1−(1−k/256)^30] = 157.238 → 130.327, **−17.11%**.
Skew: sum_i [1−(1−p_i)^30] for per-chat inclusion p_i. U alone cannot predict pruned p_i.
Even assuming 18–22% fewer unique IDs saves only .406–.613 W4 read ms; .86–1.05 assumes
all 4.775 ms scales with U. DEAD_ENDS.md:12,33: <5% drops only 24/2592 reads; static 6
saved .46 but code 24→22/30; 5/4 also failed. Require retained mass before renormalizing,
τ and a minimum k; log U and chunk counts. Do not promise mean k=6 or book savings upfront.

`q4_abi.hpp`: 160/192/160 FF; KV on 0/2. Static local intermediate slices 176/160/176
could reuse existing output reductions without another BAR0 site, but need 16-wide scale/tail
handling and compatible exact reduction order. At 32-wide granularity max stays 192.
Ideal equal-speed 512/3 cuts peak width 11.1%; measured rank totals 4.261/4.775/4.266
put perfect divisible balance only .341 below peak. Supplied SPLIT16 +.39; HEAD_SPLIT lost too.
`vj_q4_xchg.hip` checks, polls and rounded operands survive fusion. DEAD_ENDS.md:23: INT8
21.91→22.09, 74 answers changed. Even free packing at 19.2→10.9 µs buys at most .664
across 80 such transfers before overlap; ten full sites net .044 derived. Not purely latency-bound.

## Decision budget (scenarios, not measured ceilings)
Exact: credit zero unverified wins. Turbo planning case: 25–40% off 3.468 dense + 15–22%
off 4.403 expert kernels incl. shared + 0–.35 pruning after W4 + 0–.04 wire + zero placement
= **15.60–16.82 ms (59–64/s)** if quality passes. Even halving dense, taking 25% off expert
kernels, then 22% off their remainder, .341 balance and .664 wire gives **13.78 ms (~73/s)**.
That already overcredits overlapping gains. Reaching 85 needs another mechanism beyond this stack.
