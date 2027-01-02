# Hy4.1 Flash attention, exact specification
Sources: HF = huggingface/transformers PR 50903, modeling_hy_v4_flash.py (fetched 2026-12-24, function names below). LC = llama.cpp tag b13681, src/models/hy-v4-flash.cpp
(the attention, indexer and rope code is identical to our local checkout a4e5552db; b13681 adds only create_memory and a control vector line; master is the same file).
CFG = config.json of tencent/Hy4.1-flash. HDR = GGUF header of Xylolabs IQ3_S. OLD = /srv/dev-bulk/vj-universal/hy4_spec.md.

## Per token, layer with H heads (H=64 window, 32 sparse); x = normed input [3072]
    qr   = rms(q_a x) * q_a_norm [1024]          rms(v) = v / sqrt(mean(v^2) + 1e-5)
    q    = q_b qr -> [H][256] = [nope 192 | pe 64]
    kv   = kv_a x -> latent [512] | k_pe [64];  latent = rms(latent) * kv_a_norm;  k_pe is NOT normed
    q_pe, k_pe rotated, pairs (2i, 2i+1): a' = a cos - b sin, b' = b cos + a sin, angle = FP32(pos * inv_freq[i]), inv_freq[i] = FP32(theta^(-2i/64))
    qa[h] = k_b[h] q_nope[h] [512];  s[h][t] = (qa[h].latent_t + q_pe[h].k_pe_t) / 16
    p[h]  = softmax over t of (s[h][.], sinks[h]); the sink takes weight and adds nothing
    c[h]  = sum_t p[h][t] latent_t [512];  a[h] = v_b[h] c[h] [256]
    o     = attn_output (a * sigmoid(attn_gate x)) ; block output = rms(o) * post_attention_norm
Window layers: t in [max(0,pos-511), pos], theta 1e4. Sparse layers: selected t, theta 1e7.

## Selection (sparse layers), pools of 4 positions
    own = pos / 4. Selected = all positions of own up to pos + the min(own, 511) best pools among 0..own-1 (HF select_compression_indices, LC build_pool_select).
    So pos < 2048 selects everything: no scan. Width at most 2048.
    iq = indexer.attn_q_b qr -> [16][128], trailing 64 rotated at pos
    ik = rms(indexer.attn_k x) * k_norm [128] per token, not rotated, not weighted
    pool b: g[m] = gate ik[m] + ape[m]; w = softmax over the 4 members, per channel; key = rms(sum_m w[m] * (value ik[m])) * comp_norm; trailing 64 rotated at position 4b
    score[b] = sum_h (proj x)[h] / sqrt(16*128) * max(0, iq[h] . key[b])
Ties: HF uses topk, LC an unordered top_k, neither fixes the order. We take the LOWER pool number.

## Hy4 against Hy4.1
| Item | Hy4 file (OLD) | Hy4.1 (HDR, CFG) | Effect |
|---|---|---|---|
| rope.dimension_sections | absent | 12,10,10,0, interleaved | Text: all three positions equal, so recomposition gives the same angles; identical numbers. Images need T/H/W per pair: pairs 1,4..28 take H, 2,5..29 take W, the rest T (HF recomposition_frequencies) |
| compressor gate/value matrices | Q8_0 | F32 | compute in FP32, HF insists on it (near ties) |
| key pooling "gated" | same formula | same | none |
| stage two | none | skip_fine_select true, reuse_fine false | none: candidate_topk 2048 = tokens, group_topk 512 = 511 + own; HF never reads these keys |
| tail pool | kpool_select_tail true | true | same; also on the last token of a complete pool the own pool is forced, not scored |
| learnable sink | one logit per head | same | none |
| qk_norm | q_a_norm, kv_a_norm | same | no norm per head |
| output gate | sigmoid, elementwise | same | none |
| dsa_skip_attn_post_norm false | post norm on all layers | same | none |
| heads, layer pattern, index_topk 2048, window 512 (own token included) | same | same | none |
Not attention, but new in the file: output matrix BF16, Engram table IQ4_NL.

## Points where the sources differ
- Angles: HF rounds pos*inv_freq to FP32, then takes cos. LC multiplies theta step by step in FP32. At 1M positions both are off by up to 0.03 rad for the fastest pairs and not by the same amount.
  We follow HF (training side). Golden values made with LC will therefore differ beyond about 100k positions: compare against HF rules there.
- Cache type: LC FP16 for K, V and the indexer (value | gate per token, pooled again each step). HF keeps pooled keys in the model dtype. We store pooled, normed, rotated keys as FP16, computed in FP32.
