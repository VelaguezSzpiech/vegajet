# Hy4.1 Flash (`hy_v4_flash`): one token, exact order of operations

Source: llama.cpp tag b13681, `src/models/hy-v4-flash.cpp` (copy at /srv/dev-bulk/builds/hy41/ref/llama.cpp),
`llama-graph.cpp`, `llama-kv-cache.cpp` (pools), `ggml/src/ggml-cpu/ops.cpp`. Shapes are written [rows, cols]
of the logical matrix: `y[out] = W . x[in]` (GGUF order is (in, out)). Names are GGUF names; `blk.N.` omitted.

## 0. Constants
D=3072, hc=4 streams, QR=1024, LV=512, RE=64 rope dims, NOPE=192, head k/v=256, H=32 on layers
{0,1,5,9,13,17,21,25,29,33,37,41} (sparse, indexer, theta 1e7), H=64 on the other 30 (window 512, theta 1e4).
RMS norm everywhere: `x / sqrt(mean(x^2) + 1e-5)` (Engram norms use eps 1.1920929e-07). iHC eps 1e-6,
magnitude 2.0. Indexer 16 heads x 128, pool 4, top_k 2048. Router: 512 experts, 16 used, scale 3.998
(3.997999906539917), clamp 6.103515625e-5. Routed SwiGLU clamp 10. kq_scale = 1/16.

## 1. Prologue
1. Engram row ids for layers 1, 11, 21, 31 (module e = 0..3), section 7.
2. `x[c] = token_embd[tok]` (Q8_0 row dequantised, D) for c = 0..3. All four streams start equal. No scaling.

## 2. One layer N = 0..41
Order (x is [4][D] FP32):
```
if N in {1,11,21,31}: x = engram(x)                          # section 6, BEFORE the attention pre-mix
# attention
n      = rms(flat(x))                # one norm over all 12288 values, no weights
mixes  = hc_attn_fn . n              # F32 [8, 12288]
pre[c] = sigmoid(mixes[c]   * hc_attn_scale[0] + hc_attn_base[c])   + 1e-6
post[c]= sigmoid(mixes[4+c] * hc_attn_scale[1] + hc_attn_base[4+c]) * 2.0 + 1e-6
h      = sum_c x[c] * pre[c]         # the RAW x, not n
h      = rms(h) * attn_norm
a      = attention(h)                # section 3, returns D, already sandwich-normed
x[c]  += a * post[c]                 # no cross-stream mix
# FFN
(same pre-mix with hc_ffn_fn / _scale / _base)  -> h
h      = rms(h) * ffn_norm
f      = dense(h) if N == 0 else moe(h)                      # section 5
f      = rms(f) * post_ffw_norm
x[c]  += f * post[c]
```

## 3. Attention
```
qr  = rms(attn_q_a . h) * attn_q_a_norm                      # [1024, D]
q   = attn_q_b . qr                                          # [H*256, 1024]; per head [nope 192 | pe 64]
kv  = attn_kv_a_mqa . h                                      # [576, D] = [latent 512 | k_pe 64]
q_pe[h], k_pe = rope(reorder(.), pos)                        # section 3.1
lat = rms(kv[0:512]) * attn_kv_a_norm
qa[h] = attn_k_b[h] . q_nope[h]                              # [512, 192] per head
Q[h] = [qa[h] 512 | q_pe[h] 64] ;  K(pos) = [lat 512 | k_pe 64] ;  V(pos) = lat
write K(pos) into the cache (F16)                            # before attending: the token sees itself
sparse layers only: run the indexer (section 4), which gives the set S of visible cells
window layers:      S = positions (pos-511 .. pos)           # 512 cells, itself included
s[h,t] = (Q[h] . K(t)) / 16
p[h,t] = exp(s[h,t]) / ( sum_{t in S} exp(s[h,t]) + exp(attn_sinks[h]) )   # sink: raw logit, value 0
z[h]   = sum_t p[h,t] V(t)                                   # [512]
o[h]   = attn_v_b[h] . z[h]                                  # [256, 512] per head
o      = o * sigmoid(attn_gate . h)                          # [H*256, D], elementwise, order h*256+i
out    = rms(attn_output . o) * post_attention_norm          # [D, H*256]
```
`attn_k_b` is GGUF (192, 512, H); `attn_v_b` is (512, 256, H); both Q8_0, one matrix per head.

### 3.1 RoPE (M-RoPE, sections 12/10/10)
The file has `rope.dimension_sections = [12,10,10,0]`, so llama.cpp first REORDERS the 64 rope values from
interleaved pairs to halves `[x0,x2,...,x62 | x1,x3,...,x63]`, then applies IMROPE. For text all of
t/h/w equal `pos`, so the result is ordinary RoPE: pair i = (orig[2i], orig[2i+1]) rotated by
`phi_i = pos * theta^(-i/32)`:
`out[i] = a cos - b sin`, `out[32+i] = b cos + a sin`, with a = orig[2i], b = orig[2i+1].
q and k get the same permutation, so only q.k matters; you may keep interleaved order on both sides.
**Golden dumps and the cache use the halves order.** (Images would need the real 3D sections; out of scope.)

## 4. Indexer (12 sparse layers, per token; uses the same h and qr as section 3)
```
iq[j]  = indexer.attn_q_b . qr   -> [16 heads][128]          # [2048, 1024], no norm
ik     = rms(indexer.attn_k . h) * indexer.k_norm            # [128, D]
iv     = indexer_compressor_value . ik    ;  ig = indexer_compressor_gate . ik    # [128,128] each
store [iv 128 | ig 128] in the indexer cache at pos (F16 in llama.cpp)
# indexer rope: only the TRAILING 64 of 128 values (the front 64 are untouched), same reorder + rope,
# same theta as the layer (1e7). iq rotated at pos.
pool b = cells 4b..4b+3 (only complete pools):
  g[m][c] = ig(4b+m)[c] + ape[m][c]                          # indexer_compressor_ape (128,4)
  pk[c]   = sum_m softmax_m(g[.][c])[m] * iv(4b+m)[c]        # per channel softmax over the 4 members
  pk      = rms(pk) * indexer_compressor_norm ; rope its trailing 64 at position 4b
w[j]   = (indexer.proj . h)[j] / sqrt(2048)                  # F32 [16, D], no softmax
score[b] = sum_j w[j] * relu(iq[j] . pk_b)
G = pos // 4 (the token's own pool). Candidates: pools b < G. Keep the min(G, 511) best (ties: llama.cpp
argsort order). S = cells of the kept pools + the own pool's cells 4G..pos (1 to 4 cells).
```
So up to position 2047 (G <= 511) every earlier cell is visible; selection first drops cells at pos >= 2048.

## 5. FFN
Layer 0 (dense): `f = ffn_down . ( silu(ffn_gate . h) * (ffn_up . h) )`, widths 13824, Q8_0, no clamp.

Layers 1..41:
```
lg  = ffn_gate_inp . h                      # F32 [512, D], full-width input
p   = sigmoid(lg)
ids = 16 largest of (p + exp_probs_b)       # descending; bias only steers the choice
w   = p[ids];  w /= max(sum w, 6.103515625e-5);  w *= 3.997999906539917
u   = ffn_routed_down . h                   # [1536, D] Q8_0 (NOT normed, not activated)
g_j = ffn_gate_exps[ids_j] . u ; v_j = ffn_up_exps[ids_j] . u            # [1536,1536] each
a_j = silu(min(g_j, 10)) * clamp(v_j, -10, 10)
d_j = ffn_down_exps[ids_j] . a_j            # [1536,1536]
m   = ffn_routed_up . (sum_j w_j d_j)       # [D, 1536]
s   = ffn_down_shexp . ( silu(ffn_gate_shexp . h) * (ffn_up_shexp . h) ) # width 1536, no clamp
f   = m + s
```

## 6. Engram (layers 1, 11, 21, 31; uses the module's 16 rows r[col][96] and valid[col])
```
rn[col] = rms_e(r[col]) * engram_lookup_norm[col] * valid[col]          # [16][96], eps_e = 1.1920929e-07
kv      = engram_kv . flat(rn) + engram_kv_b                           # [D*5, 1536]; blocks of D: key[0..3], value
key[c]  = kv[c*D:(c+1)*D] ; value = kv[4D:5D]
dot[c]  = sum_i rms_e(x[c])[i] * rms_e(key[c])[i] * engram_gate[c][i] / sqrt(3072)
gate[c] = sigmoid( copysign( sqrt(max(|dot[c]|, 1e-6)), dot[c] ) )
sig     = rms_e(value) * engram_pre_gamma
x[c]   += any_valid * sig * (gate[c] + engram_hc_scale[c])             # engram_hc_scale [4][D]
```

## 7. Engram row ids (host)
`cid(t) = engram.token_map[t]` (i32[120832]); `pad = cid(120002)`. toks[0]=cid(current), toks[1]=cid(token
pos-1), toks[2]=cid(token pos-2); before position 0 use pad. Per module e:
`roll = toks[0]*mult[3e]` (u64 wrapping); for o = 1,2: `roll ^= toks[o]*mult[3e+o]`; for h=0..7:
`col=(o-1)*8+h; id = roll % primes[16e+col] + offs[16e+col]`. valid = 1 for every text token.
Keys: `ple.layer_multipliers`, `ple.head_vocab_sizes`, `ple.head_offsets`. Table: part 2,
`per_layer_token_embd.weight`, 660,006,416 rows of 96 values, IQ4_NL (3 blocks of 32 = 54 bytes per row).

## 8. Head
```
mixes  = output_hc_fn . rms(flat(x))        # F32 [4, 12288]
pre[c] = sigmoid(mixes[c]*output_hc_scale[0] + output_hc_base[c]) + 1e-6
h      = rms(sum_c x[c]*pre[c]) * output_norm
logits = output . h                          # [120832, D], BF16, not tied
```

## 9. Numerics of the reference (read this before comparing)
Stock llama.cpp CPU rounds activations to int8 blocks (Q8_0 weights: Q8_0; IQ weights: Q8_K), to BF16 for
`output`, to F16 for q against the F16 cache. The golden values therefore come in two modes (see NOTES.md):
`exact` (patched: weights dequantised to F32, all dot products in F32; what FP32-activation kernels match)
and `stock` (unpatched llama.cpp, the sanity bound). The cache itself is F16 in both.

## 10. Differences to the old Hy4 spec (/srv/dev-bulk/vj-universal/hy4_spec.md)
The b13681 graph code is the same as the old copy (diff: only memory creation and a control-vector hook).
What differs comes from the file:
1. **M-RoPE**: `rope.dimension_sections [12,10,10,0]` is present, so the halves reorder + IMROPE path runs
   (old spec 10.6, C.3(1) "interleaved NORM rope" no longer applies to the cache layout: halves order, which
   is what a split-half rope kernel wants if q/k are permuted on output of the weight, e.g. permute rows of
   attn_q_b / attn_kv_a_mqa / indexer.attn_q_b at load. The indexer's pooled key is computed from iv/ig, so
   there the permutation is of the trailing 64 of `pk` after the norm: permute rows of
   indexer_compressor_value/gate and ape and norm, or do it in the kernel).
2. **Experts**: mixed IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS by layer (old: IQ2 only). Table in COMMON.md.
3. **Engram table** IQ4_NL (old: Q4_0), same rows, width, hash and math.
4. Dense matrices Q8_0, `output` BF16.
5. Corrections to the old text that hold here too: the expert SwiGLU is clamped (min(g,10), clamp(v,+-10));
   the indexer rope is on the trailing 64 of each 128-wide head; pools are fixed groups of 4 from position 0.
6. Everything else (layer kinds, shapes, iHC, gated MLA, sinks, router, Engram, head) is as in the old spec.
