# flow: step3 handoffs (00:20)

TARGETS.md ffn+dense VRAM args: MEASURED provisional sites and exchange 3487 us at short and 3344 us at longer context (target 200). Step3 LEVEL medians, per-layer fastest/slowest rank: site_attn 36.27/39.01 us, site_ffn 36.33/38.73, close 29.38/44.84. DERIVED sum of rank spreads 113+180+60 = 353 us short, 101+268+49 = 418 us long. These are elapsed intervals, not a sum of removable skew. Even on the fastest ranks 36 us/site is prohibitive. Layer 0 no-exchange site_attn 29.86/26.84/27.38 us short; cold launch/weights alone can be expensive. Need separate timings for phase joins vs 20 split launches, then early pushes from the product instead of from the site. No attribution from plain-vs-fused differences while fused parity is unresolved.

## Where a second queue can pay (00:18)

**pair2 (card 2, MEASURED)**: half coverage 30 one-wave groups: 101.76 us chained -> 51.20 two queues, 98.4% overlap. Full CU coverage 60: 101.92 -> 53.76 us, 93.7% overlap. 240: 102.56 -> 89.76 us despite 94.1% overlap. DERIVED savings 49.7%, 47.3%, 12.5%; at 960 only 3.6%. At 60 the result differs from card 0's 13.5%, so no fixed benefit assumed even on identical geometry. A group here is ONE wave, not 4 as in the whole layer. One queue again 0% median overlap in all 30 barrier-free cases. Conclusion: no second queue for 60x256 layer halves; gate+out beside the same token's MoE has no legal edges, and @240 waves even independent work contends. Use internal roles and time the joins.

**pair1 already includes two queues**, one KFD process each (q=2 in cards/pair1.log, stamp start through last wave end, 9 medians after 2 warm-ups). One queue serialized even at 1 wave and neither interior fence; not a lack of room on the card. Do not remove dependency fences. The experiment isolates the queue path, not whether the CP, firmware or runtime causes serialization.

| one-wave groups per dispatch | MEASURED two-queue wall us | MEASURED overlap % | DERIVED saving vs AGENT chained % |
|---:|---:|---:|---:|
|1|52.00|97.2|49.3|
|8|52.32|99.7|48.6|
|60|88.16|99.7|13.5|
|240|88.96|97.2|13.1|
|960|317.44|100|3.8|

**gate+out beside the MoE half: DERIVED 0 us eligible for one stream, one token.** See core/hy41_step.hpp: `open(l,last)` consumes previous FFN partial, including the exchange and the four stream update, and writes cur; attention gate needs this new cur. Values (or the gated output kernel) need gate. Out produces partial read by site_ffn before the router, shared and routed products can even start. Neither previous nor current MoE can run beside these products without changing their input. This holds even with separate buffers and perfect synchronization. Over two independent requests the dependency goes away, not the memory limit. MEASURED q8 r1 window gate 23.02 us and output 24.02 for 5632 rows; DERIVED read floor 2*5632*3072*34/32/840000 = 43.77 us. Only 3.27 us/pair above that floor to hide against another bandwidth-saturated chain, before fences and queuing. Not transferable as a speed claim.

**Possible instead:** gate beside the same layer's query/attention chain up to values. Upper bound on window layers if gate is separate: DERIVED 30*23.02 = 691 us, excluding overhead and contention. But synth `ffn+dense` already fuses q_a+kv_a+gate, so first subtract the incremental cost of separating them and two queue handoffs. Don't count 691 us in the forecast. Small independent index-store work may run beside attention after its inputs are ready, with disjoint raw/key ranges, but not across cache reuse without a join. Use in-launch fusion rather than a second software queue until a real pair pays.
