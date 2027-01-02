# Coordinator request: 95f5785d, exact
Decision: does the eight-row task plus DPP tree lower the expert critical path at 30 chats without changing a single token? Barely clears the threshold (FORECAST -361 us at 30; DERIVED 29.0 -> 28.64 ms if it transfers). Confirm on current swarm-attn; no merge or GPU access here.

Build vj_q4_moe_l via lanes/kbuild.sh and include its .co beside the normal modules. Rebuild host. Startup VJ_Q4_MOE8=0 (preload; unset skips load), VJ_Q4_SCAN_SPLIT=47, VJ_Q4_KV_SPLIT=1, VJ_Q4_CACHE_PACKED=1, VJ_Q4_HOST_THREADS=3, normal shared/dense/HC/packed/head switches. Leave VJ_Q4_TOPK_TAIL unset. Keep heat guard, limits and queue unchanged.

Plan after standard ON:
`env:VJ_Q4_MOE8=0 30:0 16:0 env:VJ_Q4_MOE8=1 30:0 16:0 30:0prof env:VJ_Q4_MOE8=0 30:0 16:0 30:0prof`
Compare exact generation against own plain control, experts up/down and plan by symbol, whole-step ms without pauses, paired AB/BA. Start short 2.5K; confirm at 118K if favorable. Simulator used a real CPU route histogram, not a capture of the benchmark. If possible capture n_tasks/pick histograms with timing disabled for next round.

## Separate, LOSSY c7bfe3e2 (quality first, not part of exact test)
Preload VJ_Q4_TOPK_TAIL=0 and VJ_Q4_MOE8=0 before load. 9..32 rows including prefill; top-1 always kept, drop normalized weights below threshold, renormalize remainder. Do not reuse prefix cache across different quality arms. Run coordinator quality suite independently with VJ_Q4_TOPK_TAIL=0.09 at startup versus unset; 11.3% mean mass dropped in CPU proxy is a serious risk. No quality result here. Only if acceptable test speed, plan `$ON env:VJ_Q4_TOPK_TAIL=0 30:0 16:0 env:VJ_Q4_TOPK_TAIL=0.09 30:0 16:0 env:VJ_Q4_MOE8=1 30:0 16:0`. FORECAST saving 394 us alone / 615 us combined vs old cap4 at 30, or DERIVED 28.61 / 28.38 ms if fully transferred. No quality equivalence claim.
