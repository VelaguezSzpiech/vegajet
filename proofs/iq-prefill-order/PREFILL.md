# Prefill before drafting — UPDATE 27b

DERIVED `ram --model ds41_iq1m_tp3 --config cost39-<domain><M>.json`, config `{rows:M,miss_rate:cold_unique/all_unique}`. MEASURED routes, held out from placement; use the complete nonoverlapping blocks in each text (tail excluded from this table only). Recompute cold/all separately in every layer and block then sum numerators and denominators. No reuse across blocks, no lent slots. No 1M-accuracy or wall-time claim. Unlike verification every input row counts.

|M|code cold/all|prose cold/all|peak cold code/prose|MB copied/input code/prose|model us/input code/prose|
|--:|--:|--:|--:|--:|--:|
|1|6232/288000|13444/288000|4/5|38.02/83.36|31003/32804|
|6|4886/174133|10319/174915|9/10|29.73/63.72|6958/8648|
|16|4283/125735|8663/128844|17/16|26.02/53.34|3781/5457|
|32|3799/94187|7398/97914|20/18|23.39/46.08|2845/4445|
|64|3276/66787|6111/70025|27/29|20.74/39.12|2294/3690|
|128|2861/47085|5050/49200|38/38|18.13/32.32|1766/2810|
|256|2112/27864|3585/29056|51/49|15.08/25.81|1196/1868|

**Do not claim these as observed speed.** At 64 the independent-draw model actually charges 55.91/99.47 MB per input vs 20.74/39.12 above. In the other direction it charges a single M1 overhead per layer per batch; even FP32 per-row arithmetic alone can exceed the resulting step bound. Long index growth is absent. At 1M the exact 2.5 full equivalent unmasked score scans alone need 2.5*1048576*32*128*2/40.2e6 = 534 us/input at ideal TP3 FP32 issue before decoding, weighting and selection. Require measured per-kernel batched data before setting a wall goal.

1. Start at M=64: last size below 36 fixed slots in both held-outs. Plan each layer after routing in input order. Split on whole rows *before* a 37th distinct cold id on adversarial routes. Charge repeated copies across those smaller batches rather than assuming a slot exists. Pin complete union before reading, submit cold copies first, drain every reader before any release, return partial failure to session quarantine. Reuse 1..6 task microtiles inside this lease lifetime. Preserve per-row rank and hot/cold slot reduction order, not an unordered atomic scatter. Existing batch IQ is Q8, not approved for FP32; start with existing M1 FP32 per row for reference. Long term decode each weight tile once for a group of rows, exact FP32 per-row order, packed dense and shared similarly.
2. Separate prefill cursor from the M1 backend. Reserve context through end before DMA, carry [64,4,5120] in ping-pong and previous pre[4] per token; sequence-local Engram history in causal order. At each layer compute HC and QA/KV in row tiles, stage 64 new window rows beside the old ring (never overwrite before earliest query), ratio-2 compressor fold with carried half-pair, append 288/68 B planes in runs. Causal visibility is floor((pos+1)/ratio), not the batch end. Store L20 block lists per row (64*8196 B, rebuild packed keys on demand), masks below threshold, sorted picks per consumer, previous half-pool state for continuation. Never hold 64 full-length score arrays. Index keys read in tiles shared by queries, same head accumulation, radix ties per row. Commit ring and cursors only when the batch drains. Last-token head only. Keep host mirror for comparison and rollback.
3. Current `forward_batch` rejects device index, uses host attention and has only one shared selector; not a shortcut. Compare against ordered M1 at 1,2,6,63,64,65, 127/128 wrap, odd compressor starts, 512/513, 32767/32768, TP threshold, all loan borders and 1M. Need per-layer byte checks, same logits and next decode after each cut, then recall and guarded heat tests. No approval for partial deployment.
