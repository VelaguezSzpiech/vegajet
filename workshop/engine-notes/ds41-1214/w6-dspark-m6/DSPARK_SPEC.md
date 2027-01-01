# DSPARK_SPEC -- DeepSeek-V4.1-Flash-1214 DSpark drafter (audit of the official reference)

Source of truth: `$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/model.py` (read-only, 1312 lines) and
`config.json` / `inference/config.json`. Line numbers below refer to that file. Everything here was derived offline;
nothing was executed on a GPU.

## 0. What the reference does and does NOT contain

* It contains the DSpark **forward pass only**: `Transformer.forward_spec` (model.py:1278), `DSparkBlock` (1103),
  `DSparkAttention` (1034), `DSparkMarkovHead` (1080), `DSparkConfidenceHead` (1092). The comment at model.py:129-130
  says it outright: *"nothing calls forward_spec ... the speculative-decoding loop itself is out of scope for this repo"*.
* It contains **no acceptance logic, no confidence threshold, no verifier**. Greedy / sampled acceptance and the confidence
  truncation below are therefore *specified here* (section 5), not extracted. `test_dspark_parity.py` proves that
  what is specified is lossless (greedy output == plain greedy decode) -- it cannot prove it matches DeepSeek's private loop.
* Checkpoint shards holding `mtp.*` (44-46 of 48) are **not on disk yet** (only 7 of 48 shards present), so tensor dtypes
  are taken from the module constructors, not from safetensors headers. Re-verify with `llvm`-free header parsing when
  the download completes (`w1-download`).

## 1. Configuration (`config.json`, `ModelArgs`)

| field | value | used for |
|---|---:|---|
| `n_layers` / `n_mtp_layers` (`num_nextn_predict_layers`) | 40 / 3 | DSpark layer ids = 40, 41, 42 (`compress_ratios[40..42] = 0`, asserted at model.py:1036) |
| `dspark_block_size` | 5 | tokens drafted per block; verifier width M = 1 + kept drafts <= 6 |
| `dspark_target_layer_ids` | 37, 38, 39 | main-model layers whose **attention input** is tapped |
| `dspark_noise_token_id` | 128799 | filler token for block slots 1..4 |
| `dspark_markov_rank` | 256 | rank of the Markov bias head |
| `dspark_n_routed_experts` / `dspark_n_activated_experts` | 128 / 3 | DSpark MoE (backbone: 384 / 6), `ModelArgs.get_moe_config` (model.py:142) |
| `dim`, `moe_inter_dim`, vocab | 5120, 2304, 129280 | |
| heads x head_dim, rope dim, q_lora, o_groups x o_lora | 64 x 512, 64, 1280, 8 x 1024 | one shared KV head (K == V), MQA |
| window, `hc_mult`, Sinkhorn iters | 128, 4, 20 | sliding window ring, 4-copy residual stream |

All of these are runtime parameters of the kernels and of `dspark_ref.py`; nothing hard-codes 5 / 256 / 128 / 3.

## 2. Exact forward pass (one draft step, `start_pos > 0`, batch 1)

**Inputs from the target model** (`Transformer.forward`, model.py:1262-1275): while running layers, at the top of the loop
iteration for each `i in dspark_target_layer_ids` it appends `h.mean(dim=2)` -- the **input** of layer `i` (before its
attention), averaged over the `hc_mult` residual copies. `main_hidden = cat(...)` has width `3 x 5120 = 15360`.
`output_ids = sample(logits)` is the token `y` the target just produced; it has **not** been fed to the target yet.

`forward_spec(input_ids = y, main_hidden, start_pos)` (model.py:1278):

1. `forward_embed` (1131): `main_x = main_norm(main_proj(main_hidden))` (15360 -> 5120); `draft_ids = [y, noise x 4]`;
   `x = embed(draft_ids)` replicated to `hc_mult` copies -> `[5, 4, 5120]`; `pre_mix = one-hot(copy 0)`.
2. For each of the 3 `DSparkBlock`s (`Block.forward`, 970-996), with `attn_args = (main_x,)`:
   * `hc_mixes` on the 4-copy stream -> `(attn_pre, attn_post, attn_comb)` (RMS-normalised over the flattened 20480, `x @ hc_attn_fn^T`,
     `hc_split_sinkhorn`: `pre = sigmoid(.)+eps`, `post = 2 sigmoid(.)`, `comb = softmax_row + eps`, then 20 Sinkhorn column/row passes);
   * `h = attn_norm(hc_pre(x, pre_mix))`, **`DSparkAttention`** (below), `x = hc_post(.)`;
   * `hc_mixes` again -> `(ffn_pre, ...)`; `h = ffn_norm(hc_pre(x, attn_pre))` (*the FFN uses the pre-mix produced by this block's attention
     mixer; the next block's attention uses `ffn_pre`* -- the one-step skew at model.py:971-975);
   * `MoE` (856): `Gate` (794) `scores = sqrt(softplus(h W^T / gate_temp))`, **`topk(scores + bias)`** selects, **`weights = scores.gather`**,
     normalised by their sum and multiplied by `route_scale = 1.5`; each routed `Expert` (832) is SwiGLU with `up` clamped to +-10 and `gate`
     clamped from above at 10, hidden scaled by the route weight **before** `w2`; plus one shared expert (no weight); `x = hc_post(.)`.
3. **`DSparkAttention`** (1034-1077), `compress_ratio == 0`, no indexer/compressor:
   * `main_kv = kv_norm(wkv(main_x))`, RoPE on the last 64 dims at position `start_pos`; written into the per-layer **window ring** at slot
     `start_pos % 128` (1067) -- *one* main position per call (`.squeeze(1)`);
   * block rows: `q = wq_b(q_norm(wq_a(x)))` (64 heads x 512), `kv = kv_norm(wkv(x))`; both RoPE'd at positions `start_pos+1 .. start_pos+5`
     (1057); kv is fp8-quant/dequant'ed in place (1064; **not modelled by our fp16 kernels**);
   * keys = `[ring slots 0 .. min(128, start_pos+1)-1 | the 5 block kv rows]` (`get_dspark_topk_idxs`, 1023): the block attends **fully (non-causally)** to itself
     and to the whole ring; `sparse_attn` softmax has `attn_sink` in the denominator only; K == V;
   * `o = inverse_RoPE(o)`, per-group `wo_a` (bf16 einsum over 8 groups) then `wo_b`.
   * `start_pos == 0` (prefill) only seeds the ring with all `main_x` positions (slot = pos % 128) and returns `x` unchanged (1046-1054).
4. `forward_head` (1140): `x = hc_pre(x, pre_mix)`; **`logits = lm_head(final_norm(x))` for all 5 rows** (the *shared* main head, 129280x5120);
   then the **sequential Markov chain** (greedy: `temperature == 0`):
   ```
   ids[0] = y
   for i in 0..4:   e_i = markov.embed[ids[i]]            (129280 x 256 table, one row)
                           logits[i] += markov.head @ e_i         (129280 x 256: streams the whole table, per step)
                           ids[i+1]   = sample(logits[i])         (argmax | Gumbel-max if T > 0)
   confidence[i] = proj( [ x_i ; e_i ] )                         (fp32 5376 -> 1, **raw scalar**, x_i = hc_pre output *before* the final norm)
   ```
   Draft tokens are `ids[1..5]`; `confidence[i]` belongs to draft token `ids[i+1]`.

Reference quirks that matter for the kernels:

* **Ring seeding gap**: `DSparkAttention` writes exactly one ring slot per call (`main_kv.squeeze(1)`, assert-equivalent). A verifier that accepts
  `k+1` tokens needs ring slots for all `k+1` newly accepted positions; the reference only supports multi-position seeding at `start_pos == 0`.
  The kernel stack must add a "seed ring for accepted positions" step (`wkv` + `kv_norm` + RoPE on `main_x[pos]`, slot `pos % 128`) --
  specified here, **not** implemented in this module. `dspark_ref.py` asserts `S == 1` for the same reason.
* After a verify step with input `[t0, d1..dn]` (positions `p..p+n`) and `k` accepted drafts: new anchor `y = target[k]`, `main_hidden =` the
  verifier's tap vector at input index `k`, `start_pos = p + k`. The verifier must therefore export `[M, 15360]` tap vectors.
* fp8 act-quant of `kv` / `o` (1044, 1064, 1073) is part of the model; our attention kernel consumes fp16 `kv`, so the caller must apply the same
  quant-dequant (ue8m0, 32-wide blocks) when it writes ring / block kv.

## 3. HBM2 footprint of the DSpark module (exact byte arithmetic from the module shapes)

Formats follow the constructors: `Linear` default dtype fp8_e4m3 with one ue8m0 scale per 32x32 block, routed experts fp4 e2m1 (two per byte) with one
ue8m0 scale per 32 along K, `wo_a` bf16, embeddings / gate / norms bf16, `hc_*_fn` fp32.

| tensor (per DSpark layer) | shape | format | bytes |
|:--|--:|--:|--:|
| attn.wq_a | 1280x5120 | fp8 + ue8m0/32x32 | 6,560,000 |
| attn.wq_b | 32768x1280 | fp8 + ue8m0/32x32 | 41,984,000 |
| attn.wkv | 512x5120 | fp8 + ue8m0/32x32 | 2,624,000 |
| attn.wo_a (8 groups) | 8192x4096 | bf16 (model.py:643, convert.py dequantises) | 67,108,864 |
| attn.wo_b | 5120x8192 | fp8 + ue8m0/32x32 | 41,984,000 |
| attn sink / q_norm / kv_norm / attn_norm / ffn_norm | 64 / 1280 / 512 / 5120 / 5120 | fp32 / bf16 | 24,320 |
| hc_attn_fn + hc_ffn_fn (+ base, scale) | 2 x 24x20480 | fp32 | 3,932,376 |
| ffn.gate.weight + bias + bias_vl | 128x5120 | bf16 / fp32 | 1,311,744 |
| ffn.shared_experts (w1,w3,w2) | 3 x 2304x5120 | fp8 + ue8m0/32x32 | 35,424,000 |
| ffn.experts x 128 (w1,w3,w2 each 18,800,640 B) | 128 x 3 x 2304x5120 | fp4 e2m1 + ue8m0/32 along K | 2,406,481,920 |
| **layer dense (all but routed experts)** |  |  | **200,953,304** |
| **layer total** |  |  | **2,607,435,224** |

| component | bytes | GB (1e9) | share |
|:--|--:|--:|--:|
| 3 x layer dense | 602,859,912 | 0.603 | 7.5% |
| 3 x routed experts (128 each) | 7,219,445,760 | 7.219 | 89.9% |
| main_proj 15360->5120 (stage 0) + main_norm | 78,730,240 | 0.079 | 1.0% |
| markov_head.embed 129280x256 bf16 | 66,191,360 | 0.066 | 0.8% |
| markov_head.head 129280x256 bf16 | 66,191,360 | 0.066 | 0.8% |
| confidence_head.proj (5376) + final norm | 20,992 | 0.000 | 0.0% |
| **DSpark total (resident in HBM2)** | **8,033,439,624** | **8.033** | 100% |
| (not counted: main embed / lm_head, shared with the target model, bf16) | 1,323,827,200 each | 1.324 each |  |

**DSpark module = 8,033,439,624 B = 8.033 GB (7.482 GiB).** 89.9% of it is the 3 x 128 routed experts.

### Per GPU on 3x MI50 (recommended layout)

Experts expert-parallel (`128 -> 43/43/42` per layer; 128 is not divisible by 3, so ranks 0,1 carry one more),
dense weights split across ranks (heads / rows; attention heads 64 -> 22/21/21), `markov.embed` **replicated** (any rank may have to embed any id,
66 MB), `markov.head` and the shared `lm_head` **vocab-sharded** `43094/43093/43093` rows (129280 = 3 x 43093 + 1).

| rank | experts/layer | routed experts | dense | Markov (embed repl. + head shard) | total GB (EP + TP dense) | total GB (EP + replicated dense) |
|:--|--:|--:|--:|--:|--:|--:|
| 0 | 43 | 2.425 | 0.227 | 0.088 | **2.741** | 3.195 |
| 1 | 43 | 2.425 | 0.227 | 0.088 | **2.741** | 3.195 |
| 2 | 42 | 2.369 | 0.227 | 0.088 | **2.684** | 3.139 |

That is 8.6 % of a 32 GB MI50 (capacity inferred from the 25 GiB streaming probe in Genesis `THEORY.md`; confirm -- on a 16 GB
card it is 17 %). Not included: KV ring buffers (3 x 128 x 512 x 2 B = 0.4 MB), activations, mailbox/control
blocks (< 1 KB), and the shared embed / lm_head (1.324 GB each in bf16; lm_head shard = 441 MB per GPU).

## 4. HBM2 read bytes per draft step (weight-major: every weight byte is read once per step)

A draft step runs the 5-row block through 3 layers. Dense weights are read once; routed experts only for the **union** of the experts selected by the
5 rows (each row picks 3 of 128): `E[U] = 128 (1 - (1 - 3/128)^5) = 14.31` under independent uniform routing. Early confidence truncation skips whole
Markov steps (66.2 MB each, plus the BAR0 exchange).

| HBM2 read per draft step (MB, summed over 3 GPUs) | 5 Markov steps (no truncation) | 3 (early exit) | 1 (early exit) |
|:--|--:|--:|--:|
| attention weights (3 layers) | 480.9 | 480.9 | 480.9 |
| hyper-connection mixers | 11.8 | 11.8 | 11.8 |
| router gates | 3.9 | 3.9 | 3.9 |
| shared experts (3 layers) | 106.3 | 106.3 | 106.3 |
| routed experts: E[unique]=14.31/layer of 128 (5 tokens x top-3, uniform routing) | 807.3 | 807.3 | 807.3 |
| main_proj | 78.7 | 78.7 | 78.7 |
| Markov head stream (n_steps x 66.2 MB) | 331.0 | 198.6 | 66.2 |
| shared lm_head for the 5 base-logit rows (weight-major, once) | 1,323.8 | 1,323.8 | 1,323.8 |
| **total per draft step** | 3,143.7 | 3,011.3 | 2,878.9 |

DSpark-own traffic (excluding the shared lm_head) = **1,820 MB** per full step = 607 MB per GPU if perfectly balanced
(1,048 MB per GPU including the lm_head shard). Bound on the routed term:

| routed-expert union U per layer | routed bytes (3 layers, MB) | total per draft step (MB) |
|:--|--:|--:|
| best  (all 5 tokens route identically) U=3 | 169 | 2,506 |
| expected, uniform routing U=14.31 | 807 | 3,144 |
| worst (15 distinct experts) U=15 | 846 | 3,182 |

Real routing is correlated across adjacent positions, so U is likely below the uniform estimate (the roofline in REPORT.md tests rho = 0, 0.35, 0.6).
Expert-parallel imbalance (which rank owns the active experts) is **not** modelled.

## 5. Acceptance, truncation and the verifier contract (specified here)

* **Verifier**: input `[t0 = anchor, d_1 .. d_n]`, `n = n_keep`, **M = 1 + n in [2, 6]**, produces `target[0..n]` (argmax of the target logits at each input position)
  and the `[M, 15360]` tap vectors. Weight-major union kernels read each active expert once for all of its <= 6 routed tokens.
* **Greedy acceptance**: `k = max{j : d_i == target[i-1] for all i <= j}`; emit `d_1..d_k, target[k]` (always >= 1 token, <= 6). Lossless:
  the emitted stream equals plain greedy decoding (test B1/B2/B7).
* **Sampled acceptance** (T > 0): Leviathan/Chen -- accept `d_i` w.p. `min(1, p_i(d_i)/q_i(d_i))`, else resample from `norm(max(p_i - q_i, 0))`; bonus sample from `p_n`
  (test D1, TV distance 0.004). Draft sampling uses Gumbel-max (`argmax(logit/T + G)`, exact law of `model.py: sample()`), counter-based so every shard draws identical noise.
* **Confidence truncation** (`p_min ~ 0.65`): the reference returns a *raw fp32 logit* per position and defines no consumer. **Assumption**: `p_i = sigmoid(conf_i)` is
  `P(draft i+1 accepted | prefix accepted)`. Mode 0: cut at the first `i` with `p_i < p_min`; mode 1: cut when `prod_{j<=i} p_j < p_min`.
  `n_keep = clamp(cut, min_keep = 1, 5)`. Implemented on device (`vj_dspark_markov_*`): once cut, the remaining Markov steps are skipped (their weight stream
  and BAR0 exchange never happen) and the verifier launches with `M = 1 + n_keep` read from `DraftCtl::n_keep` -- no host round trip.
  Because acceptance only ever **drops** tail drafts, truncation cannot change the emitted greedy stream (B2/B7); it changes only cost and tau.
  If the real head turns out to be miscalibrated, `p_min` becomes a tuning knob (`logit_pmin = log(p/(1-p))` is a kernel argument).

## 6. Kernel set (gfx906, wave64) and the BAR0 protocol

| kernel | file | role |
|---|---|---|
| `vj_dspark_markov_init_{bf16,f16}` | `vj_dspark_markov_draft.hip` | reset `DraftCtl`, `hdot[i] = w_h . x_i`, `conf_0`, gate(0) |
| `vj_dspark_markov_step_{bf16,f16}` | same | embed-row gather, rank-R projection over this rank's vocab rows + base logits, local tropical argmax, last-block publish of **one u64** to 3 mailboxes; returns immediately if `step >= n_keep` |
| `vj_dspark_markov_resolve_{bf16,f16}` | same | bounded wait for 3 words, u64 max -> `ids[step+1]`, then `conf_{step+1}` and the truncation gate |
| `vj_dspark_block_attn_dh{512,256}` | same | DSparkAttention core: ring + block keys, sink, inverse RoPE |
| `vj_wm_union_gemv_fp4_m6` | `vj_verify_tropical_argmax_tp3.hip` | weight-major union GEMV on the native fp4/ue8m0 format, <= 6 tokens per expert (2-token tiles), `v_dot2_f32_f16` |
| `vj_wm_swiglu_route` | same | clamped SwiGLU between gate/up and down GEMVs |
| `vj_wm_head_gemv_bf16_m6` / `vj_verify_lmhead_tropical_bf16_m6` | same | lm_head shard GEMV, M from device (`1 + n_keep`); fused variant never materialises logits |
| `vj_verify_resolve_accept` | same | 3 words/token -> target ids, greedy accept, emitted tokens, next anchor `DraftCtl::ids[0]` |

**Tropical word.** `u64 = ordered_key(f32) << 32 | (0xFFFFFFFF - id)`: numeric `max` over u64 == (max value, **lowest id on ties**), `-0 == +0`, NaN ranks lowest,
`0` is never valid (used as "empty"). One word per token per link is **all that crosses BAR0**: a rank writes its shard word into slot `[token][my_rank]` of every
rank's mailbox (own + 2 peers), i.e. **8 B per token per link** (16 B per token leaving a rank) instead of the 172,376 B of fp32 shard logits
(x21,547) or the 517,120 B of full-vocabulary fp32 logits (x64,640). Waits are bounded (`spin_limit`); a timeout sets `status` bit 0 and later steps return immediately instead of hanging or reading an unresolved id.
Every rank takes the same decisions because inputs and arithmetic are identical; a divergence ends in a timeout, never a deadlock.

Memory-ordering note: cross-GPU visibility uses system-scope atomic load/store on peer-mapped memory plus `__threadfence()`. **This can only be validated on hardware** -- the CPU
emulation executes the logic, not the coherence model.

## 7. Assumptions and open items

1. Confidence semantics (sigmoid = acceptance probability) -- assumed, see 5.
2. `mtp.*` tensor dtypes taken from constructors (shards 44-46 absent). fp4 nibble order (low nibble = even element) and the e2m1 table were checked against `convert.py`.
3. Ring seeding for multi-token acceptance and kv/o fp8 quant-dequant are required by the model but outside this module (section 2).
4. U (unique experts) assumes independent uniform routing unless stated; rho-sweeps in REPORT.md.
5. Kernels have **never run on a GPU**; throughput numbers are a model (REPORT.md).
