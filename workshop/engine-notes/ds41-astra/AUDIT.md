The split balances, but it does not establish removable time. The strongest errors are treating waits as independent costs, extrapolating one-card improvements through every layer, and comparing different switches and different timing statistics.

Below, P means `mri_parts.csv`, D means `mri_path_detail.csv`, L means “All launches summed,” and E means `mri_experts.csv`. Entries are identified by context, rows and part/kernel. MEASURED means reported measurements, not independently verified.

1. Audit: errors first

- DERIVED, summing every P path row: at 1,200 tokens, one/six rows total **11.8364/31.7609 ms**; at 262032, **13.4425/35.8487 ms**; at 1047920, **14.0547/38.7805 ms**.
- These are means of reconstructed paths. They need not equal the medians in comb2 TIMELINE or the means of advancing WALK runs.
- DERIVED from `speeds.csv` plain rows: 83.0/73.1/68.4 tok/s imply **12.048/13.680/14.620 ms**. Do not silently substitute those for the path totals.
- `extract.py` checks that the segments partition the measured step. That establishes accounting consistency, not correct causal dependencies: the underlying `vj_step_crit.py`, `dagbase.py`, and flag timing rules are missing.
- Rounded D subtotals can differ slightly from P. More importantly, `rP` pools peer cards: it cannot identify which peer becomes limiting after a change.

Waiting, host work and exchanges

- MEASURED, L(1200,1,card1,p2p_wait): **3,868 us elapsed, 625 us own work**. DERIVED difference: **3,243 us** waiting, much of it already attributed to upstream work.
- MEASURED, P(1200,1,wait): only **40.2 us** lies on the selected critical path. Neither the full wait nor its own-work total is an additional recoverable step cost.
- MEASURED, layer21/1200/one-row: card0 finishes output work at **6186.22 us**, but card2’s publication finishes around **6193.80 us**. Accelerating card0 alone can merely increase its wait.
- MEASURED, layer21/1200/six-row routed publication: card1 finishes at **17266.72 us**, card2 at **17250.96 us**, card0 at **17250.21 us**. Here the slower exchange changes the winner after nearly simultaneous expert work.
- MEASURED, layer28/1M/one-row: card1 spends **230.08 us** in its second wait while card0 performs indexing. Calling that PCIe transfer time would be wrong.
- `parallel launch` is a start-time/dependency attribution, not necessarily hardware dispatch overhead. D(1200,1,q_b) assigns **173.7 us** there; it is not automatically removable.
- MEASURED, D(1200,1,host): enqueue-to-launch **366.1 us**, ready-to-enqueue **241.9 us**. These require separate causal tests; they are not both CPU computation.
- DERIVED from WAVE1’s scheduling counterfactual: **11.84−11.07=0.77 ms** plain and **31.76−30.72=1.04 ms** six-row. Those are model results, not demonstrated savings, and cannot be added to all flag/send costs.
- WAVE1’s MEASURED exchange example, **122,880 bytes at 6.85 GB/s**, already requires DERIVED **17.9 us**, versus MEASURED **21.5 us**. Replacing the publication mechanism cannot erase payload transmission.

Floors and targets

- P’s bandwidth floors concern work, not exposed critical-path segments. MEASURED P(262032,1,shared) is **231.0 us**, below its listed **385.3 us** floor because shared work overlaps.
- Subtracting every floor from every path entry therefore produces neither a valid attainable saving nor a global lower bound.
- Bandwidth and arithmetic bounds generally combine through a maximum, not unconditional addition; unpacking, dependencies, occupancy and compulsory communication add further constraints.
- WAVE1’s “six readings would take **4,931 us**, measured **3,841 us**” rejects six complete HBM reads under its assumptions. It does **not** prove how often instructions load weights: caches can supply repeated loads.
- The dense and expert peak-arithmetic targets omit unpacking and execution constraints. The stated hardware bandwidth is not evidence that these kernels can approach it.
- E also disproves treating “IQ1_S model” as one kernel family: gate/up and down use several formats. Their costs and opportunities need separate accounting.

New kernels: what multiplication by layers actually means

- DERIVED from dqwhole1’s **paired** q_b/o_a/o_b savings, multiplied by the supplied **40 layers**: rows1–6 give **0.414, 0.945, 1.038, 1.280, 1.156, 1.212 ms** of projected card-local work reduction.
- DERIVED from dqwhole1’s separately reported sum rows instead: **0.427, 0.900, 1.069, 1.312, 1.202, 1.276 ms**. These are different summaries; do not cherry-pick between them.
- dqwhole1 does not measure shared-expert kernels. Its gain cannot be applied to all three areas in WAVE1’s dense ownership row.
- MEASURED L(1200,6,card0): q_b uses `mixpair_m6_q5`; dqwhole1 benchmarks q_b separately. That integration mismatch must be resolved.
- MEASURED L(1200,6,card0,q_b+o_ab) totals **6,325 us**, or DERIVED **158.125 us/layer**; dqwhole1’s old sum is **150.04 us/layer**. The isolated benchmark is not the traced workload.
- DERIVED from rows1a’s short-context, heads24 rows2–6 savings ×40: **0.728, 0.852, 1.551, 1.888, 0.609 ms**.
- DERIVED from rows1a’s long-context heads24 rows3/5/6 savings ×40: **2.361, 4.485, 2.785 ms**.
- Those attention figures are hypothetical homogeneous-layer projections. Actual layers differ in heads, fresh tokens and union sizes; long-context test shapes cannot be assigned to every layer.
- MEASURED rows1a heads16 short-context savings are **17.89 us** at three rows and **11.48 us** at six, versus heads24 **21.30/15.22 us**. Card-specific shapes matter.
- rows1a contains no timed one-row comparison. `FORM PASS` and `PASS real=0` do not establish a plain-decode gain or an integrated real-route correctness pass.
- Correct forecasting updates each affected launch on each card, preserves dependencies and exchange times, then recomputes the longest path. Multiplication works only where those launches remain exposed.
- MEASURED P(1200,1,o_ab) own work is **1644.7/1288.1/1639.5 us** across cards; q_b is **909.5/667.4/912.6 us**. Optimizing only the already faster card accomplishes little.
- A one-card bit-equality pass is valuable evidence for tested inputs. Neither log establishes compiled vector-register counts, absence of spills, or equality across all production shapes.

The actual draft mix

- DERIVED from the supplied 9/20/12/8/4 counts: the expert SIMULATED savings average **0.746 ms per multi-row pass**, or **0.425 ms over all 93 passes**, assigning no plain-row improvement.
- Thus the expert proposal currently misses a **1 ms mix-average gate**, despite passing it for five and six rows.
- DERIVED using the dense paired extrapolations above: **1.108 ms per multi-row pass**, **0.809 ms over all passes**, including its projected plain-row gain.
- DERIVED using the short-context heads24 attention extrapolations: **1.127 ms per multi-row pass**, **0.642 ms over all passes**, with no claimed plain-row gain.
- Their naive combined projection is DERIVED **1.877 ms per pass over all 93 passes**. This is not a measured result or a valid final forecast without dependency replay.
- The mix comes from real prose/man-page drafting; the kernel tests and repeated-row long contexts are different workloads. Accepted tokens, draft cost, expert misses and union distributions must accompany any tok/s prediction.

Why afternoon and comb2 differ

- MEASURED mega15e arm3’s **60 repetitions** give p25 **10.591 ms**, median **11.106 ms**; its two-repetition trace gives **10.595/10.616 ms**. The latter is not a representative central estimate.
- The reported “median” for those two samples is the upper sample, not their arithmetic midpoint. Compare consistent statistics, preferably raw paired differences.
- mega15e arm3 includes `row1pairs+r64`; comb2 plain arms include neither. The comparison changes functionality as well as build.
- DERIVED mega15e arm2→arm3: r64 associates with **0.343 ms** lower p25 and **0.365 ms** lower median; DEAD_ENDS independently reports MEASURED **0.323 ms** gain, rejected for expert displacement.
- DERIVED mega15e arm1→arm2: row1pairs improves p25 only **0.016 ms**, while median worsens **0.055 ms**. These unpaired runs do not establish a meaningful benefit.
- The useful same-mask comparison is mega15e arm1 versus comb2 arm0, both `0x5f597ffe`: MEASURED medians **11.416 versus 12.092 ms**, DERIVED difference **0.676 ms**, with **60 versus four repetitions**.
- comb2’s extra switches appear beneficial in its short ARM test but not its WALK: MEASURED WALK means **11.972/12.053 ms** for baseline/new. That contradicts declaring a reliable short-context win.
- MEASURED comb2 SPREAD reaches **16.93 ms**; its long WALK remains around **12 ms** after discarding early work. Neither one outlier nor simple warm-up explains everything.
- The card spread above demonstrates asymmetric work/shapes, not proof of clock throttling. There is no comparable afternoon per-card trace here.
- Missing: matched binaries and manifests, full invocation/environment, alternating same-mask repetitions, identical routes/residency, per-card clocks/thermal state, and matched launch/dependency traces. The remaining regression cannot be causally assigned from this message.

2. Race: two structural bets, neither yet a demonstrated qualifying win

I would pursue these as falsifiable targets. I cannot honestly certify a new reachable millisecond from the supplied measurements alone.

First: replace the plain-row expert execution layout, preserving every arithmetic chain.

- Mechanism: losslessly reorganize packed blocks for coalesced vector loading and parallel unpacking across independent outputs; keep each output’s existing lane assignment, accumulator sequence, reduction tree and expert accumulation order.
- Replace storage rather than duplicating resident weights. Do not use product tables, expand the model to rounded products, or repeat the rejected multi-piece block rereads.
- Support: E’s ordinary IQ1_S gate/up rows take roughly **40–43 us** for **9.22 MB**; ordinary IQ1_S down rows roughly **21 us** for **4.61 MB**. These are MEASURED format-specific inefficiencies, not near-HBM streaming.
- DERIVED from all E format/byte rows: gate/up reads **315.72 MB**, down **193.22 MB**, total **508.94 MB per card per step** under that table’s workload.
- ESTIMATE target: **1.05 ms** for their combined exposed path. That requires an effective DERIVED **485 GB/s** if interpreted as bytes divided by total time, including unpacking and execution costs.
- DERIVED conditional saving from P gate_up+down: **2.1826−1.05=1.1326 ms** at 1,200; **2.1072−1.05=1.0572 ms** at 1M.
- This is aggressive: the bandwidth headroom supports investigation, not attainment. Required routing copies and publication remain outside that target.
- Cheapest one-card test: replay the E format mix with the original reduction structure, alternating old/new, including cold expert blocks; verify outputs and inspect compiled registers/spills.
- Refute it if measured timings, inserted into the existing dependency graph, cannot beat the target, or if repacking consumes enough memory to increase expert misses.
- Overlap: it extends the expert worker into the currently unowned plain row. It cannot be added twice to that worker’s improvements; its effect on shared-work overlap must be replayed.
- It would beat the current expert proposal on plain decoding if successful. No evidence yet establishes superiority on the draft mix.

Second: replace the long-context score-to-selection pipeline with exact tiled selection.

- Mechanism: retain each score’s exact arithmetic, perform exact local candidate selection, then merge with the existing tie/order semantics. A block’s exact top candidates suffice for global top selection when the comparator is consistently preserved.
- This changes selection and data movement, not score precision or attention reduction order. It must preserve NaNs, signed-zero handling and ties exactly as today.
- Support: MEASURED D(1M,1,index) includes scores **635.9+130.5 us**, `idx_select_m6` **677.8 us**, plus histogram/digit/count/emit/packing/merge stages.
- ESTIMATE target budget: scoring **0.60 ms**, selection/merge **0.40 ms**, remaining index work **0.30 ms**; total **1.30 ms**.
- DERIVED conditional saving from P(1M,1,index): **2.3444−1.30=1.0444 ms**. This requires improvement in both scoring execution and selection; eliminating one selector alone fails the gate.
- At 1,200 this proposal does **not** qualify: the entire MEASURED P(1200,1,index) path is only **0.4606 ms**. Claim no short-context millisecond.
- Cheapest one-card test: replay a saved long-layer query/key state through the entire old/new index pipeline; compare score bits, selected IDs and their order, including adversarial ties.
- Refute it if exact ordering prevents the target, candidate traffic erases the gain, or improved indexing merely exposes peer work.
- Overlap: this competes with the attention worker’s later index assignment, not its measured attention-core change. Combined savings still require dependency replay.
- It could beat that worker’s current plain-row result because no plain-row improvement is reported; superiority over its multi-row attention kernel is unproved.

The immediate coordinator correction is to assign plain-row experts explicitly, accept dense p8’s revised evidence, and require per-layer, per-card replay before promising whole-pass gains. No supplied result yet supports the original plain-step target of **6.3 ms** from WAVE1.