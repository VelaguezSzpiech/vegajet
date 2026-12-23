# DS41 DSpark exact-activation straight proposal

`VJ_DS41_DSPARK_STRAIGHT=1` is an opt-in for the three-stage Recipe D DSpark plan. It uses the existing fused mHC, standalone grouped `wo_a`, and 128-expert/top-3 Q3 + shared W4 geometry. Use it with the live five-row draft profile (`VJ_DS41_DSPARK=1`, fused mHC and the FP8 ring); `VEGAJET_DS41_VERIFY=4` keeps three final queries. Unsupported proposal layouts fail during expansion or binding rather than quietly selecting a different precision. Without the opt-in, the legacy schedule is unchanged and the straight module is not loaded.

## Schedule and numerical contract

| TP=3, five block rows, three proposals | Legacy | Straight |
|---|---:|---:|
| Proposal dispatches/rank | 255 | 212 |
| Proposal VM dispatches/rank | 76 | 0 |
| Main projection / main-KV seed VM dispatches/rank | 4 | 0 |

Q-A, block KV, Q-B, O-B and the base head load each weight tile once for all participating rows. The last stage still writes five block KV rows. Independent forward Q/KV and inverse output RoPE tasks use the existing multi-row kernel and the same per-row positions. The Markov chain stays serial; the compact base and Markov shards still share the same full-vocab or shortlist row map and reduce global IDs before selecting the next Markov embedding. The committed prediction anchor, BAR0 `publish_and_wait<true>` calls, cached group submission and packed readback are unchanged.

The VM descriptors are the format authority. This matters for Q8: fast MLA and fast FFN use different grouping (32 vs. 16 weights per lane iteration). The two-dispatch MoE uses the same W4/A4 and affine Q3/A4, per-expert plane guard and stride, routed slot order, and FP32 shared add before the existing HC/AR. The K7 Q8 activation path is not a drop-in for that reference. The asymmetric clamp uses the bound VM limit; if an older blueprint carries clamp metadata for backbone entries only, this change does not invent an MTP clamp and thereby change the A/B reference.

The 40-layer backbone attention-chain fusion interlock is retained. The standalone chain is documented and tested on the backbone-only route; the existing bound-chain test does not certify the combination with DSpark seed capture, rollback and batched verify. No target optimization toggle is changed by the straight proposal.

## Verification boundary

The CPU harness binds and checks real per-rank descriptors, replay order, epoch words, seed/target filtering and the original anchor contract. Nonzero synthetic head/Markov inputs compare three IDs and confidence logits in scalar and striped order; the converted-pack test checks the Q3/A4 affine dot against dequantized CPU weights. These are offline checks, not a full-checkpoint CPU execution or a silicon token-parity/latency result. Attention, router and HC remain existing standalone dispatches; the seeds use more packets to avoid generic VM grid barriers. Measure matched greedy outputs, raw confidence and proposal wall time on silicon before enabling this in a live default.
