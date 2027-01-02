# DFly2.1 drafter of Hy4.1 Flash: exact step (lane draft)

Sources (read 2026-12-24, copies in /srv/dev-bulk/builds/hy41/draft/ext):
- Weights: tencent/Hy4.1-flash rev e0835510, model-00132-of-00132.safetensors (91 tensors `model.dfly_layers.*`, all BF16, 1.70 GB) =
  /srv/ai/work/hy4.1-flash-dfly2.1 (SHA256SUMS; equals the Hub LFS oid 0017e72e...). Embedding and lm_head are the target's (not in the file).
- vLLM main 77e128b7: vllm/models/hy_v4/{dfly_config.py, nvidia/dfly.py, nvidia/model.py, nvidia/attention.py, common/dfly_speculator.py,
  common/dfly_inputs.py, common/dfly_target_reuse.py}, vllm/models/hy_v4_flash/dfly_config.py
- SGLang PR 61121 (head fcde9ef): models/hunyuan_v4_dfly.py, hunyuan_v4_flash_dfly.py (same math, confirms order)
- AngelSpec ea28c5a4: models/draft/hy4_mla.py (sink, KV sharing). Tencent config.json dfly_* values.

## Constants
D 3072; 5 layers; 32 heads, q head 192 plain + 64 rotary, v head 256; q_a 1024, kv latent 512 + 64 rotary; MLP 9216; RMS eps 1e-5.
Block: N = 7 draft rows (sample_from_anchor True), bonus + 7 = block 8. Mask token 120009. Layer i uses the cache (and the index
selection) of target layer 25, 29, 33, 37, 41 (all sparse, theta 1e7, same rope halves order as the target cache).

## Inputs of one draft step
b = bonus token (the target's token after the last accepted row), at position a (not yet in any cache).
h = head output (after output_norm, FP32) of the last ACCEPTED target row, position a-1.
S_i = positions selected by target layer 25+4i's indexer for that row (the 2048 cells; below position 2048 every earlier cell).
cache_i[p] = [latent 512 | k_pe 64] of target layer 25+4i for p < a.

## Order
1. e[0] = E(b), e[1..6] = E(120009). E = target token_embd (GGUF Q8_0; upstream BF16).
2. f = eh_proj . [rms(e[0])*enorm | rms(h)*hnorm]          (3072 x 6144)
   e[0] += gate*f ; e[1] += gate1*f ; e[2] += gate2*f ; rows 3..6 unchanged.
3. x = e, r = 0. For i = 0..4:
      x = x + r ; r = x                                      (plain residual stream, no iHC: dfly_enable_ihc False)
      n = rms(x)*input_layernorm
      qr = rms(q_a_proj . n)*q_a_layernorm ; q = q_b_proj . qr          [32][192 | 64]; rope q[192:] at position a+m
      kv = kv_a_proj_with_mqa . n ; lat = rms(kv[:512])*kv_a_layernorm ; kpe = rope(kv[512:576], a+m)
      write [lat | kpe] of row m as K(a+m) of this draft layer (in vLLM into the target layer's slot, overwritten by verify)
      keys of row m: cache_i[p] for p in S_i with p < a, plus the draft's own K(a..a+m). Causal inside the block.
      per head h: k_nope = kv_b_proj[h][:192] . lat ; v = kv_b_proj[h][192:] . lat     (kv_b_proj 14336 x 512, row = h*448 + j)
      s = (q_nope . k_nope + q_pe . kpe)/16 ; p = exp(s)/(sum exp(s) + exp(learnable_sink_param[h]))    (sink: value 0)
      o = sum p v ; o *= sigmoid(linear_gate . n) (8192, order h*256+j) ; y = rms(o_proj . o)*post_proj_norm
      x = y + r ; r = x
      z = rms(x)*post_attention_layernorm ; x = down_proj . (silu(gate_proj . z) * (up_proj . z))      (no clamp)
4. hd = rms(x + r)*final_norm                                [7][3072]
5. prev = b. For s = 0..6 (row s predicts position a+s+1):
      logits = output . hd[s]                                (target's lm_head)
      u = [rms(hd[s])*hidden_norm | rms(E(prev))*embed_norm]
      low = down_proj . (silu(gate_proj . u) * (up_proj . u))  (gate/up 3072 x 6144, down 128 x 3072) ; low *= slot_scale[s]
      logits += out_proj . low                               (120832 x 128)
      d[s] = argmax(logits) ; conf[s] = sigmoid(confidence_head.weight . [hd[s] | low] + bias) ; prev = d[s]
Norms: rms(x) = x / sqrt(mean(x^2) + 1e-5), times the weight.

## Verify and accept (engine side)
Target runs [b, d[0..L-1]] at positions a..a+L in one pass (L <= 7). t[m] = greedy token of row m. n = largest n with t[m] == d[m]
for all m < n. Emitted: b already, then t[0..n] (n+1 tokens, the last one, t[n], is the next bonus). Accepted rows are a..a+n;
rows above are void: every cache write of a position >= a+n+1 is dead (KV by position; index raw/pool rings must be rewound).
h and S for the next step come from verify row n. Output equals plain greedy by construction: the draft only chooses what to verify.

## Differences to DFly2 of the old Hy4 (/srv/ai/models/tencent/hy4-flash-DFly2-B6)
5 layers (not 3), dense MLP 9216 (not 128-expert MoE + shared), pairs 25..41 (not 33/37/41), block 8 with sample_from_anchor
(not block 6 with the anchor slot in front), fuse012 (not slot0), logit correction rank 128 with 7 slot scales and a confidence head
on [hidden | low] (old: hidden correction + context/prefix attention, no confidence head), RoPE with M-RoPE sections 12/10/10.

## Numerics
Upstream: BF16 weights and activations, BF16 cache. Here: BF16 weights, FP32 activations, FP16 target cache (rows halves order),
embedding from the Q8_0 row. This can change a draft token now and then, never the served tokens.

## Open points
- Draft acceptance on our quant: unmeasured until ref dumps exist (ESTIMATE until then).

## Price (tools/hy41_dfly_price.py; bytes DERIVED, times ESTIMATE; 12-24, before any measured acceptance)
Assumed: 840 GB/s per card (refuted for the first BF16 product kernel: 307 GB/s MEASURED, TRIALS T1), unique expert share 0.75,
24 TFLOP/s, 6 us per exchange. p = per-token match, 0.82/0.72 taken from the DFly2 block means of old Hy4 (proxy, not Hy4.1).
- Draft step: 1128 MiB per card (layers 605.6, history 11.2, fusion 36, base logits 236.2, logit correction 238.7), 1.55 ms.
- Target: one row 3.82 ms (262 tok/s, the floor); verify of 2..8 rows: 4.22 4.82 5.42 6.02 6.62 7.22 7.83 ms.
- At the floor: p 0.55 best L=2 291 tok/s; p 0.72 L=4 380; p 0.82 L=6 475 (1.81x); p 0.92 L=7 649.
- With 6 ms fixed overhead per step: p 0.72 L=6 217 tok/s (2.13x); p 0.82 L=7 287 (2.82x).
- Pick L at run time from the confidence head: draft::choose_len(conf, max, StepCost{base,row,draft}).
