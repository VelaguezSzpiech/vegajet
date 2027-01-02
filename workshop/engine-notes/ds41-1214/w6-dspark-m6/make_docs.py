#!/usr/bin/env python3
"""Generate DSPARK_SPEC.md and REPORT.md from dspark_model.py (+ logs of the test runs).
    python3 -I make_docs.py <WORK>
"""
import json
import os
import sys

W = sys.argv[1]
sys.path.insert(0, W)
import dspark_model as M  # noqa: E402

d = M.Dims()
F = M.footprint(d)
L = F["layer"]
AD = L["attn_detail"]
GB = 1e9
MB = 1e6
fmt = lambda x: f"{int(round(x)):,}"


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("--:" if i else ":--" for i in range(len(head))) + "|"] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def rd(name):
    p = os.path.join(W, name)
    return open(p).read() if os.path.exists(p) else f"(missing: {name} -- run ./run_all.sh)"


# ---------------------------------------------------------------------------------------------- footprint tables
exp_split = M.split_rows(d.d_experts, 3)
vs = M.split_rows(d.vocab, 3)
tb_layer = md_table(["tensor (per DSpark layer)", "shape", "format", "bytes"], [
    ["attn.wq_a", f"{d.q_lora}x{d.dim}", "fp8 + ue8m0/32x32", fmt(AD["wq_a"])],
    ["attn.wq_b", f"{d.n_heads*d.head_dim}x{d.q_lora}", "fp8 + ue8m0/32x32", fmt(AD["wq_b"])],
    ["attn.wkv", f"{d.head_dim}x{d.dim}", "fp8 + ue8m0/32x32", fmt(AD["wkv"])],
    ["attn.wo_a (8 groups)", f"{d.o_groups*d.o_lora}x{d.n_heads*d.head_dim//d.o_groups}", "bf16 (model.py:643, convert.py dequantises)", fmt(AD["wo_a"])],
    ["attn.wo_b", f"{d.dim}x{d.o_groups*d.o_lora}", "fp8 + ue8m0/32x32", fmt(AD["wo_b"])],
    ["attn sink / q_norm / kv_norm / attn_norm / ffn_norm", "64 / 1280 / 512 / 5120 / 5120", "fp32 / bf16", fmt(L["attn_small"])],
    ["hc_attn_fn + hc_ffn_fn (+ base, scale)", f"2 x 24x{d.hc*d.dim}", "fp32", fmt(L["hc"])],
    ["ffn.gate.weight + bias + bias_vl", f"{d.d_experts}x{d.dim}", "bf16 / fp32", fmt(L["gate"])],
    ["ffn.shared_experts (w1,w3,w2)", f"3 x {d.inter}x{d.dim}", "fp8 + ue8m0/32x32", fmt(L["shared"])],
    [f"ffn.experts x {d.d_experts} (w1,w3,w2 each {fmt(L['expert'])} B)", f"{d.d_experts} x 3 x {d.inter}x{d.dim}", "fp4 e2m1 + ue8m0/32 along K", fmt(L["routed"])],
    ["**layer dense (all but routed experts)**", "", "", f"**{fmt(F['per_layer_dense'])}**"],
    ["**layer total**", "", "", f"**{fmt(F['per_layer_dense'] + L['routed'])}**"],
])
tb_total = md_table(["component", "bytes", "GB (1e9)", "share"], [
    [f"3 x layer dense", fmt(d.n_mtp * F["per_layer_dense"]), f"{d.n_mtp*F['per_layer_dense']/GB:.3f}", f"{d.n_mtp*F['per_layer_dense']/F['total']:.1%}"],
    [f"3 x routed experts (128 each)", fmt(F["routed_total"]), f"{F['routed_total']/GB:.3f}", f"{F['routed_total']/F['total']:.1%}"],
    ["main_proj 15360->5120 (stage 0) + main_norm", fmt(F["main_proj"]), f"{F['main_proj']/GB:.3f}", f"{F['main_proj']/F['total']:.1%}"],
    ["markov_head.embed 129280x256 bf16", fmt(F["markov_embed"]), f"{F['markov_embed']/GB:.3f}", f"{F['markov_embed']/F['total']:.1%}"],
    ["markov_head.head 129280x256 bf16", fmt(F["markov_head"]), f"{F['markov_head']/GB:.3f}", f"{F['markov_head']/F['total']:.1%}"],
    ["confidence_head.proj (5376) + final norm", fmt(F["conf"] + d.dim * 2), "0.000", "0.0%"],
    ["**DSpark total (resident in HBM2)**", f"**{fmt(F['total'])}**", f"**{F['total']/GB:.3f}**", "100%"],
    ["(not counted: main embed / lm_head, shared with the target model, bf16)", fmt(F["embed"]) + " each", f"{F['embed']/GB:.3f} each", ""],
])
pg_tp, pg_rep = M.per_gpu(d, 3, "ep_tp"), M.per_gpu(d, 3, "ep_rep")
tb_gpu = md_table(["rank", "experts/layer", "routed experts", "dense", "Markov (embed repl. + head shard)", "total GB (EP + TP dense)", "total GB (EP + replicated dense)"], [
    [g["rank"], g["experts"], f"{g['routed']/GB:.3f}", f"{g['dense']/GB:.3f}", f"{g['markov']/GB:.3f}", f"**{g['total']/GB:.3f}**", f"{r['total']/GB:.3f}"]
    for g, r in zip(pg_tp, pg_rep)])

# ------------------------------------------------------------------------------------------ per-step read tables
rs = {n: M.draft_step_reads(d, n) for n in (5, 3, 1)}
rd_rows = []
for key, label in [("attn", "attention weights (3 layers)"), ("hc", "hyper-connection mixers"), ("gate", "router gates"), ("shared", "shared experts (3 layers)"),
                   ("routed", f"routed experts: E[unique]={rs[5]['U']:.2f}/layer of 128 (5 tokens x top-3, uniform routing)"),
                   ("main_proj", "main_proj"), ("markov_head", "Markov head stream (n_steps x 66.2 MB)"),
                   ("lm_head", "shared lm_head for the 5 base-logit rows (weight-major, once)"), ("total", "**total per draft step**")]:
    rd_rows.append([label] + [f"{rs[n][key]/MB:,.1f}" for n in (5, 3, 1)])
tb_reads = md_table(["HBM2 read per draft step (MB, summed over 3 GPUs)", "5 Markov steps (no truncation)", "3 (early exit)", "1 (early exit)"], rd_rows)
U5 = rs[5]["U"]
worstU, bestU = d.block * d.d_topk, d.d_topk
bound = md_table(["routed-expert union U per layer", "routed bytes (3 layers, MB)", "total per draft step (MB)"], [
    [f"best  (all 5 tokens route identically) U={bestU}", f"{d.n_mtp*bestU*L['expert']/MB:,.0f}", f"{(rs[5]['total']-rs[5]['routed']+d.n_mtp*bestU*L['expert'])/MB:,.0f}"],
    [f"expected, uniform routing U={U5:.2f}", f"{rs[5]['routed']/MB:,.0f}", f"{rs[5]['total']/MB:,.0f}"],
    [f"worst (15 distinct experts) U={worstU}", f"{d.n_mtp*worstU*L['expert']/MB:,.0f}", f"{(rs[5]['total']-rs[5]['routed']+d.n_mtp*worstU*L['expert'])/MB:,.0f}"],
])
own = rs[5]["total"] - rs[5]["lm_head"]

# --------------------------------------------------------------------------------------------- roofline tables
cal = M.CAL
ver_rows = []
for m in range(1, 7):
    t, b = M.t_verify_ms(m, d)
    v = M.verify_reads(m, d)
    t35, _ = M.t_verify_ms(m, d, 0.35)
    ver_rows.append([m, f"{v['U']:.1f}", f"{M.verify_reads(m, d, 0.35)['U']:.1f}", f"{v['total']/GB:.2f}", f"{b['mem']:.2f}", f"{b['comm']:.2f}", f"{b['gaps']:.2f}", f"**{t:.2f}**", f"{t35:.2f}"])
tb_ver = md_table(["M", "unique experts/layer (rho=0)", "(rho=0.35)", "HBM read GB", "mem ms", "AR ms", "gaps ms", "verify ms (rho=0)", "verify ms (rho=0.35)"], ver_rows)
t_dr, b_dr = M.t_draft_ms(d)
dr_rows = [[n, f"{M.t_draft_ms(d, n)[0]:.3f}", f"{M.t_draft_ms(d, n)[1]['bytes']/GB:.2f}"] for n in range(1, 6)]
tb_dr = md_table(["Markov steps executed", "draft ms", "HBM read GB"], dr_rows)


def speed_md(rho):
    raw, rows = M.speed_table(rho=rho)
    return raw, md_table(
        ["tau (untruncated)", "M=1 raw tok/s", "M=6 DSpark ms/step", "M=6 DSpark tok/s", "speedup", "p_min=0.65: tau'", "mean M", "ms/step", "tok/s", "speedup", "expert-bound speedup"],
        [[r["tau"], f"{r['raw_tps']:.0f}", f"{r['full_ms']:.2f}", f"{r['full_tps']:.0f}", f"**{r['full_speedup']:.2f}x**", f"{r['tau_tr']:.2f}", f"{r['mbar']:.2f}",
          f"{r['tr_ms']:.2f}", f"{r['tr_tps']:.0f}", f"**{r['tr_speedup']:.2f}x**", f"{r['expert_bound']:.2f}x"] for r in rows])


raw0, tb_s0 = speed_md(0.0)
_, tb_s35 = speed_md(0.35)
_, tb_s60 = speed_md(0.6)
be = {r: M.breakeven_tau(r) for r in (0.0, 0.35, 0.6)}
t1, b1 = M.t_verify_ms(1, d)

# ============================================================================================ DSPARK_SPEC.md
SPEC = f"""# DSPARK_SPEC -- DeepSeek-V4.1-Flash-1214 DSpark drafter (audit of the official reference)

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
| `n_layers` / `n_mtp_layers` (`num_nextn_predict_layers`) | {d.n_layers} / {d.n_mtp} | DSpark layer ids = 40, 41, 42 (`compress_ratios[40..42] = 0`, asserted at model.py:1036) |
| `dspark_block_size` | {d.block} | tokens drafted per block; verifier width M = 1 + kept drafts <= {d.block+1} |
| `dspark_target_layer_ids` | {', '.join(map(str, M.CFG['dspark_target_layer_ids']))} | main-model layers whose **attention input** is tapped |
| `dspark_noise_token_id` | 128799 | filler token for block slots 1..{d.block-1} |
| `dspark_markov_rank` | {d.rank} | rank of the Markov bias head |
| `dspark_n_routed_experts` / `dspark_n_activated_experts` | {d.d_experts} / {d.d_topk} | DSpark MoE (backbone: {d.m_experts} / {d.m_topk}), `ModelArgs.get_moe_config` (model.py:142) |
| `dim`, `moe_inter_dim`, vocab | {d.dim}, {d.inter}, {d.vocab} | |
| heads x head_dim, rope dim, q_lora, o_groups x o_lora | {d.n_heads} x {d.head_dim}, 64, {d.q_lora}, {d.o_groups} x {d.o_lora} | one shared KV head (K == V), MQA |
| window, `hc_mult`, Sinkhorn iters | 128, {d.hc}, 20 | sliding window ring, 4-copy residual stream |

All of these are runtime parameters of the kernels and of `dspark_ref.py`; nothing hard-codes 5 / 256 / 128 / 3.

## 2. Exact forward pass (one draft step, `start_pos > 0`, batch 1)

**Inputs from the target model** (`Transformer.forward`, model.py:1262-1275): while running layers, at the top of the loop
iteration for each `i in dspark_target_layer_ids` it appends `h.mean(dim=2)` -- the **input** of layer `i` (before its
attention), averaged over the `hc_mult` residual copies. `main_hidden = cat(...)` has width `3 x 5120 = 15360`.
`output_ids = sample(logits)` is the token `y` the target just produced; it has **not** been fed to the target yet.

`forward_spec(input_ids = y, main_hidden, start_pos)` (model.py:1278):

1. `forward_embed` (1131): `main_x = main_norm(main_proj(main_hidden))` (15360 -> 5120); `draft_ids = [y, noise x {d.block-1}]`;
   `x = embed(draft_ids)` replicated to `hc_mult` copies -> `[{d.block}, 4, 5120]`; `pre_mix = one-hot(copy 0)`.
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
   * block rows: `q = wq_b(q_norm(wq_a(x)))` (64 heads x 512), `kv = kv_norm(wkv(x))`; both RoPE'd at positions `start_pos+1 .. start_pos+{d.block}`
     (1057); kv is fp8-quant/dequant'ed in place (1064; **not modelled by our fp16 kernels**);
   * keys = `[ring slots 0 .. min(128, start_pos+1)-1 | the {d.block} block kv rows]` (`get_dspark_topk_idxs`, 1023): the block attends **fully (non-causally)** to itself
     and to the whole ring; `sparse_attn` softmax has `attn_sink` in the denominator only; K == V;
   * `o = inverse_RoPE(o)`, per-group `wo_a` (bf16 einsum over 8 groups) then `wo_b`.
   * `start_pos == 0` (prefill) only seeds the ring with all `main_x` positions (slot = pos % 128) and returns `x` unchanged (1046-1054).
4. `forward_head` (1140): `x = hc_pre(x, pre_mix)`; **`logits = lm_head(final_norm(x))` for all {d.block} rows** (the *shared* main head, 129280x5120);
   then the **sequential Markov chain** (greedy: `temperature == 0`):
   ```
   ids[0] = y
   for i in 0..{d.block-1}:   e_i = markov.embed[ids[i]]            (129280 x 256 table, one row)
                           logits[i] += markov.head @ e_i         (129280 x 256: streams the whole table, per step)
                           ids[i+1]   = sample(logits[i])         (argmax | Gumbel-max if T > 0)
   confidence[i] = proj( [ x_i ; e_i ] )                         (fp32 5376 -> 1, **raw scalar**, x_i = hc_pre output *before* the final norm)
   ```
   Draft tokens are `ids[1..{d.block}]`; `confidence[i]` belongs to draft token `ids[i+1]`.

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

{tb_layer}

{tb_total}

**DSpark module = {fmt(F['total'])} B = {F['total']/GB:.3f} GB ({F['total']/2**30:.3f} GiB).** {F['routed_total']/F['total']:.1%} of it is the 3 x 128 routed experts.

### Per GPU on 3x MI50 (recommended layout)

Experts expert-parallel (`128 -> {exp_split[0]}/{exp_split[1]}/{exp_split[2]}` per layer; 128 is not divisible by 3, so ranks 0,1 carry one more),
dense weights split across ranks (heads / rows; attention heads 64 -> 22/21/21), `markov.embed` **replicated** (any rank may have to embed any id,
66 MB), `markov.head` and the shared `lm_head` **vocab-sharded** `{vs[0]}/{vs[1]}/{vs[2]}` rows (129280 = 3 x 43093 + 1).

{tb_gpu}

That is {pg_tp[0]['total']/GB/32*100:.1f} % of a 32 GB MI50 (capacity inferred from the 25 GiB streaming probe in Genesis `THEORY.md`; confirm -- on a 16 GB
card it is {pg_tp[0]['total']/GB/16*100:.0f} %). Not included: KV ring buffers ({d.n_mtp} x 128 x 512 x 2 B = 0.4 MB), activations, mailbox/control
blocks (< 1 KB), and the shared embed / lm_head (1.324 GB each in bf16; lm_head shard = {vs[0]*d.dim*2/MB:.0f} MB per GPU).

## 4. HBM2 read bytes per draft step (weight-major: every weight byte is read once per step)

A draft step runs the {d.block}-row block through 3 layers. Dense weights are read once; routed experts only for the **union** of the experts selected by the
{d.block} rows (each row picks 3 of 128): `E[U] = 128 (1 - (1 - 3/128)^5) = {U5:.2f}` under independent uniform routing. Early confidence truncation skips whole
Markov steps (66.2 MB each, plus the BAR0 exchange).

{tb_reads}

DSpark-own traffic (excluding the shared lm_head) = **{own/MB:,.0f} MB** per full step = {own/3/MB:,.0f} MB per GPU if perfectly balanced
({rs[5]['total']/3/MB:,.0f} MB per GPU including the lm_head shard). Bound on the routed term:

{bound}

Real routing is correlated across adjacent positions, so U is likely below the uniform estimate (the roofline in REPORT.md tests rho = 0, 0.35, 0.6).
Expert-parallel imbalance (which rank owns the active experts) is **not** modelled.

## 5. Acceptance, truncation and the verifier contract (specified here)

* **Verifier**: input `[t0 = anchor, d_1 .. d_n]`, `n = n_keep`, **M = 1 + n in [2, {d.block+1}]**, produces `target[0..n]` (argmax of the target logits at each input position)
  and the `[M, 15360]` tap vectors. Weight-major union kernels read each active expert once for all of its <= 6 routed tokens.
* **Greedy acceptance**: `k = max{{j : d_i == target[i-1] for all i <= j}}`; emit `d_1..d_k, target[k]` (always >= 1 token, <= {d.block+1}). Lossless:
  the emitted stream equals plain greedy decoding (test B1/B2/B7).
* **Sampled acceptance** (T > 0): Leviathan/Chen -- accept `d_i` w.p. `min(1, p_i(d_i)/q_i(d_i))`, else resample from `norm(max(p_i - q_i, 0))`; bonus sample from `p_n`
  (test D1, TV distance 0.004). Draft sampling uses Gumbel-max (`argmax(logit/T + G)`, exact law of `model.py: sample()`), counter-based so every shard draws identical noise.
* **Confidence truncation** (`p_min ~ 0.65`): the reference returns a *raw fp32 logit* per position and defines no consumer. **Assumption**: `p_i = sigmoid(conf_i)` is
  `P(draft i+1 accepted | prefix accepted)`. Mode 0: cut at the first `i` with `p_i < p_min`; mode 1: cut when `prod_{{j<=i}} p_j < p_min`.
  `n_keep = clamp(cut, min_keep = 1, {d.block})`. Implemented on device (`vj_dspark_markov_*`): once cut, the remaining Markov steps are skipped (their weight stream
  and BAR0 exchange never happen) and the verifier launches with `M = 1 + n_keep` read from `DraftCtl::n_keep` -- no host round trip.
  Because acceptance only ever **drops** tail drafts, truncation cannot change the emitted greedy stream (B2/B7); it changes only cost and tau.
  If the real head turns out to be miscalibrated, `p_min` becomes a tuning knob (`logit_pmin = log(p/(1-p))` is a kernel argument).

## 6. Kernel set (gfx906, wave64) and the BAR0 protocol

| kernel | file | role |
|---|---|---|
| `vj_dspark_markov_init_{{bf16,f16}}` | `vj_dspark_markov_draft.hip` | reset `DraftCtl`, `hdot[i] = w_h . x_i`, `conf_0`, gate(0) |
| `vj_dspark_markov_step_{{bf16,f16}}` | same | embed-row gather, rank-R projection over this rank's vocab rows + base logits, local tropical argmax, last-block publish of **one u64** to 3 mailboxes; returns immediately if `step >= n_keep` |
| `vj_dspark_markov_resolve_{{bf16,f16}}` | same | bounded wait for 3 words, u64 max -> `ids[step+1]`, then `conf_{{step+1}}` and the truncation gate |
| `vj_dspark_block_attn_dh{{512,256}}` | same | DSparkAttention core: ring + block keys, sink, inverse RoPE |
| `vj_wm_union_gemv_fp4_m6` | `vj_verify_tropical_argmax_tp3.hip` | weight-major union GEMV on the native fp4/ue8m0 format, <= 6 tokens per expert (2-token tiles), `v_dot2_f32_f16` |
| `vj_wm_swiglu_route` | same | clamped SwiGLU between gate/up and down GEMVs |
| `vj_wm_head_gemv_bf16_m6` / `vj_verify_lmhead_tropical_bf16_m6` | same | lm_head shard GEMV, M from device (`1 + n_keep`); fused variant never materialises logits |
| `vj_verify_resolve_accept` | same | 3 words/token -> target ids, greedy accept, emitted tokens, next anchor `DraftCtl::ids[0]` |

**Tropical word.** `u64 = ordered_key(f32) << 32 | (0xFFFFFFFF - id)`: numeric `max` over u64 == (max value, **lowest id on ties**), `-0 == +0`, NaN ranks lowest,
`0` is never valid (used as "empty"). One word per token per link is **all that crosses BAR0**: a rank writes its shard word into slot `[token][my_rank]` of every
rank's mailbox (own + 2 peers), i.e. **8 B per token per link** (16 B per token leaving a rank) instead of the {vs[0]*4:,} B of fp32 shard logits
(x{vs[0]*4//8:,}) or the {d.vocab*4:,} B of full-vocabulary fp32 logits (x{d.vocab*4//8:,}). Waits are bounded (`spin_limit`); a timeout sets `status` bit 0 and later steps return immediately instead of hanging or reading an unresolved id.
Every rank takes the same decisions because inputs and arithmetic are identical; a divergence ends in a timeout, never a deadlock.

Memory-ordering note: cross-GPU visibility uses system-scope atomic load/store on peer-mapped memory plus `__threadfence()`. **This can only be validated on hardware** -- the CPU
emulation executes the logic, not the coherence model.

## 7. Assumptions and open items

1. Confidence semantics (sigmoid = acceptance probability) -- assumed, see 5.
2. `mtp.*` tensor dtypes taken from constructors (shards 44-46 absent). fp4 nibble order (low nibble = even element) and the e2m1 table were checked against `convert.py`.
3. Ring seeding for multi-token acceptance and kv/o fp8 quant-dequant are required by the model but outside this module (section 2).
4. U (unique experts) assumes independent uniform routing unless stated; rho-sweeps in REPORT.md.
5. Kernels have **never run on a GPU**; throughput numbers are a model (REPORT.md).
"""
open(os.path.join(W, "DSPARK_SPEC.md"), "w").write(SPEC)

# ================================================================================================ REPORT.md
audit = rd("AUDIT.md")
emu = rd("build/emu_run.log")
par = rd("build/parity.log")
REPORT = f"""# REPORT -- 3-layer DSpark drafter + weight-major M=6 verifier + confidence truncation + sharded tropical argmax

Workspace: `/srv/dev-bulk/builds/vj-ds41-1214/w6-dspark-m6` (offline: CPU, `hipcc --offload-arch=gfx906` compile only; **no GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched**; the
live Genesis tree and the reference directory were only read). Regenerate everything with `./run_all.sh`.

## 1. Deliverables

| item | file |
|---|---|
| architecture audit, exact footprint, per-step read bytes | `DSPARK_SPEC.md` |
| drafter kernels (Markov rank-256 projection, confidence early-exit chain, block attention) | `vj_dspark_markov_draft.hip` (+ `vj_dspark_common.h`) |
| verifier helpers (fp4 union GEMV, SwiGLU, lm_head GEMV, fused sharded tropical argmax, accept) | `vj_verify_tropical_argmax_tp3.hip` |
| gfx906 resource audit | `AUDIT.md`, `audit.json` |
| numpy reference + parity vs the real model.py | `dspark_ref.py`, `test_dspark_parity.py` |
| kernel sources executed on CPU (hip_emu) vs Python fixtures | `emu/`, `gen_fixtures.py` |
| byte accounting + roofline | `dspark_model.py`, this file |

### Scope: what is and is not in this module

Implemented and tested here: the DSpark-specific pieces (block attention core, Markov rank-256 chain with on-device confidence early-exit, 3-rank tropical argmax with
8 B/token mailbox, greedy accept + next-anchor hand-off) and the verifier-side helpers (fp4 union GEMV, SwiGLU, lm_head GEMV).
**Not implemented** (needed to run a complete 3-layer draft step; expected to reuse the existing Genesis kernels or to be written next): fp8 block-scaled dense GEMVs (`wq_a`, `wq_b`,
`wkv`, `wo_a/wo_b`, `main_proj`, shared expert), hyper-connection mixing + Sinkhorn (`hc_mixes`, `hc_pre/post`), the sqrtsoftplus top-k router with correction bias, RMSNorm / RoPE
elementwise kernels, ring seeding for multi-token acceptance, fp8 quant-dequant of kv / o, and the host-side launch graph. `vj_dspark_block_attn_*` and the Markov chain were
verified in isolation against the parity-checked Python functions, not as one fused draft step.

## 2. Correctness evidence

### 2.1 Reference parity (`test_dspark_parity.py`, torch-CPU)

The **real** `model.py` (`Transformer.forward_spec` with 3 `DSparkBlock`s, MoE, hyper-connections, Markov head, confidence head) is imported read-only on a tiny fixture
(dim 64, 4 heads, 3 layers, 8 experts top-3, block 5, window 8, vocab 96, rank 16) and compared with the independent numpy `dspark_ref.py`
over a 12-token prefill (wraps the window ring) and 4 draft steps. Stand-ins: the tilelang kernels `sparse_attn` / `hc_split_sinkhorn` are torch transcriptions of `kernel.py`,
`act_quant` is the identity, weights are fp32. Quantisation noise and the real 5120-wide shapes are therefore **not** covered.

```
{par.strip()}
```

### 2.2 Kernel sources on CPU (`emu/test_kernels_emu.cpp`)

The actual `.hip` files are `#include`d into a g++ program through a small HIP emulation layer (one fiber per work-item, block/wave barriers, 3 emulated ranks with
shared mailbox arrays) and compared with fixtures written by the Python reference (`gen_fixtures.py`): block attention vs `block_attention_core` (the function the model.py
parity covers), Markov chain + truncation vs `markov_chain_ref` / `truncate_by_confidence`, fp4 expert pipeline vs a float64 model using the checkpoint's own `FP4_TABLE`
from `convert.py`, lm_head tropical + greedy accept vs `tropical_argmax_sharded` / `accept_greedy`. Mutation check: injecting an inverse-RoPE sign error, dropping the
`min_keep` clamp, swapping the fp4 nibble order or an off-by-one in the accept loop each produces test failures.

```
{emu.strip()}
```

What this does **not** prove: memory ordering / coherence across GPUs, scheduling, occupancy or speed.

## 3. gfx906 compile + resource audit

{audit.strip()}

Notes: forcing `__launch_bounds__(.., 4)` to reach <= 64 VGPRs on the two big GEMVs introduced scratch spills (16-24 B/lane), so the natural allocation (69-73 VGPRs,
3 waves/SIMD) is kept to honour the **0 scratch bytes** gate. The disassembly contains {[r for r in json.load(open(os.path.join(W, 'audit.json'))) if r['kernel']=='vj_wm_union_gemv_fp4_m6'][0]['dot2_insns']} `v_dot2_f32_f16` in the union GEMV (2 rows x 2 tokens x 16).

## 4. Roofline (3x MI50, bandwidth model -- not a measurement)

**Calibration (all from the Genesis tree on this rig, none measured on DeepSeek-V4.1):** warm HBM2 read **{cal['hbm_gbs']} GB/s per card** (peak stream {cal['hbm_peak_gbs']}),
BAR0 all-reduce `t = {cal['ar_fixed_us']} us + bytes / {cal['ar_gbs']} GB/s` (fit in `ds-m6-verify-superopt/SUMMARY.md` section 0, fp16 wire, 2 per layer),
dispatch gaps {cal['gap_us_per_layer']} us/layer. Per step: `t = bytes / (3 x 841.4 GB/s) + 80 x t_AR(M) + 40 x 19 us`. Weights stream once per step regardless of M
(weight-major); only the routed-expert **union** grows with M: `U(M) = 384 (1 - (1 - 6/384)^M)`.

**Main-model verifier cost per step** (40 layers, fp8 attention/shared + fp4 experts + bf16 wo_a/lm_head; compressor, indexer, engram and KV traffic are **not** modelled, which
flatters both columns equally):

{tb_ver}

**DSpark drafter step** (3 layers, 5 rows, shared lm_head, rho=0): `{t_dr:.2f} ms` ({b_dr['bytes']/GB:.2f} GB; mem {b_dr['mem']:.2f} + AR {b_dr['comm']:.2f} + launch gaps {b_dr['gaps']:.2f}).
Early exit shortens it:

{tb_dr}

Raw baseline: M=1 target step = **{raw0:.2f} ms = {1e3/raw0:.0f} tok/s** ({b1['bytes']/GB:.2f} GB read; mem {b1['mem']:.2f} + AR {b1['comm']:.2f} + gaps {b1['gaps']:.2f}).
`tau` = tokens emitted per verify step (accepted drafts + 1), ceiling 6. The truncated columns model per-position acceptance `p_i ~ Beta(4a, 4(1-a))` with a calibrated confidence head
(assumption) and `a` solved so that the *untruncated* tau equals the row label; tau' is what remains after truncation at `p_min = 0.65`.

### Routing independent/uniform (rho = 0) -- pessimistic baseline

{tb_s0}

### Routing correlation rho = 0.35 (unique experts shrink by 35 % of the way to perfect overlap)

{tb_s35}

### rho = 0.6

{tb_s60}

Break-even tau (untruncated M=6 vs raw M=1): **{be[0.0]:.2f}** (rho 0), **{be[0.35]:.2f}** (rho 0.35), **{be[0.6]:.2f}** (rho 0.6).

"expert-bound speedup" = `tau x U(1)/U(6)`: the gain if the routed experts, not the whole model, were the bottleneck (e.g. paged from host/NVMe): with uniform routing
it stays **below 1 for every tau <= 4.5** because six tokens touch 34.6 experts per layer instead of 6.

### How to read this honestly

1. At rho = 0 the M=6 verify costs {M.t_verify_ms(6, d)[0]/raw0:.2f}x an M=1 step; speculative decoding only pays above tau ~ {be[0.0]:.1f}. Truncation helps most at low tau
   (it trims verifier width), and costs ~0.4-0.7 tau at high tau; at tau >= 4.5 it is a wash.
2. The 3.14 GB drafter step is dominated by the **shared lm_head** (1.32 GB, 42 %) and the routed-expert union (0.81 GB). Skipping the Markov tail saves only 66 MB per step; the
   large lever left is the lm_head read for rows that will be truncated anyway (not possible while confidence depends on the sampled Markov token), or a restricted-vocabulary draft head.
3. The total checkpoint is 510.3 GB (the {d.n_layers} x {d.m_experts} routed experts of the target alone are {d.n_layers*d.m_experts*M.layer_parts(d, d.m_experts)['expert']/GB:.0f} GB of fp4); it cannot be HBM-resident on 3 cards. The HBM-roofline above is valid only for the **hot working set**; whatever
   expert paging Genesis uses for the target model dominates and then the "expert-bound" column is the relevant one. This module's own 8.03 GB footprint is resident either way.
4. Missing from the model: compressor/indexer/engram/KV-read traffic of the target, EP load imbalance, the ring-seeding step for multi-token acceptance, fp8 act-quant work,
   PCIe contention. Treat the absolute tok/s as an upper bound on this stack and the **ratios** as the useful output.

## 5. Open items / risks

* Kernels have never executed on a GPU: cross-GPU coherence of the mailbox (system-scope atomics + `__threadfence`), the last-block-done pattern across CUs, and real occupancy/bandwidth are untested.
* Confidence semantics are assumed; `mtp.*` dtypes are inferred (shards absent); mutation tests cover the logic, not the numerics of fp8 act-quant (identity in fixtures).
* `vj_wm_union_gemv_fp4_m6` uses fp16 activations; Genesis kernels use fp32/int8. Numerics vs the fp8-activation reference path are not characterised.
* Integration into the Genesis kernel manifest / hsaco gate (`hsaco_gates.txt`, `-mllvm -disable-machine-licm`, VGPR <= 64 for `tiled`) was **not** done -- the two big GEMVs exceed 64 VGPRs and would need a waiver or a re-tile.
"""
open(os.path.join(W, "REPORT.md"), "w").write(REPORT)
print("wrote DSPARK_SPEC.md and REPORT.md")
