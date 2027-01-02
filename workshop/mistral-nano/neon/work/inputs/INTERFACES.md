
## gdp lane (gated DeltaProduct mixer)
Status 2026-12-21 23:52: deriving recurrence + CPU reference. Kernel signatures will appear here.

## mtp-prefill lane: ceiling and bottleneck ranking (2026-12-21, MODEL = forecast, nothing measured)
Source: all 60861 tensor headers (already readable in the downloading files), sealed MI50 HBM profile, DS41 silicon
constants (FP8 GEMV eta 0.782, LL all-gather 12.8 us, AQL launch 4.5 us). Script: mtp-prefill/work/ceiling.py.
Active per raw token: GDP 1.97 G, shared/gate/latent proj 0.88 G, dense FFN 0.30 G, sparse-attn 0.23 G, head 0.81 G,
routed 1.76 G (28 layers x top-10 x 6.29 M). Q8 trunk + native MXFP4 experts = 1.82 GB/card/token.

| raw M=1 | HBM only | +45 all-gathers | +4 launches per block |
|---|---|---|---|
| Q8 trunk, eta .782 | 2.77 ms (362 t/s) | 3.34 ms (299) | 4.64 ms (216) |
| Q4 trunk (lossy), eta .782 | 1.91 ms (525) | 2.48 ms (403) | 3.78 ms (265) |

Verdict: **300 raw is out of reach at a Q8 trunk** (needs zero non-HBM overhead). 200 raw needs <= 5.0 ms, i.e.
<= 1.8x the HBM floor. DS41 on this rig reached about 4x its floor (66 t/s raw), so a first engine will likely land
at 60-130 t/s. 200+ requires: one launch stream per layer (no host per layer), fused glue, <= 1 all-gather per block.
Prefill 1500 t/s is within physics (HBM bound 5000-15000 at chunk 128-512; needs ~10 % of peak DP4A) but only with
batched grouped-expert kernels; per-token/serial paths will not get there.
MTP (assumed p=.7/step): about 1.3-1.6x raw, not 2x. Verify experts scale with M (~38 unique of 40), and the draft
runs the 262k head K times unless shortlisted.

### Bottleneck ranking and asks
1. (engine) Dispatch/host serialization over 72 blocks. Template the whole layer chain; no host work per layer.
2. (gdp) GDP is 47 % of trunk bytes: weight-streaming GEMV (wk 9216x3072 is the largest matrix), eta >= .78,
   FUSE recurrence/conv/norm glue. Write every kernel with an M argument (1..4 weight-once, and chunk M for prefill).
3. (engine/packer) lm_head 0.81 G = 15 % of bytes: row-shard, Q8; a draft shortlist is the MTP lever.
4. (moe-attn) Routed experts 1.76 G: **shard inside every expert** (w1 output rows 4096/3, w2 input cols), NOT
   experts-per-rank (top-10 over 3 ranks gives E[max] ~4.7 vs 3.33 balanced). Sum the 768 partial, apply up_proj to
   partials (linear), and ride the mixer's all-gather. MoE must add zero extra collectives.
5. (all) One all-gather per block: GDP wo column-sharded (heads split 8/8/8; 24 divides by 3), dense/shared FFN
   w1 rows + w2 cols sharded. Sparse-attn 16 Q heads split 6/5/5.
6. PCIe: <pci-45> links x16 but its switch uplink is x8 (sysfs). Payloads are ~12 KB, so latency dominates, not width.

## packer lane: pack format v1 (published 2026-12-22 ~00:05; branch m5n/packer)
Pack dir: $MNT/ai-active/models/mistral/nemochonk-nano-95b-vjpack/ (link /srv/ai/models/mistral/nemochonk-nano-95b-vjpack).
Files: `pack.json`, `common.vjdata` (replicated, load on every rank), `rank0.vjdata` `rank1.vjdata` `rank2.vjdata`, SHA256SUMS.
**rank1 is the light rank: map it to bus <pci-45>.** Shares 3:2:3 (of 8) everywhere.
Reader: core/m5n_pack.hpp (branch m5n/packer). Packer: `vj_fp8_pack <src> --m5n --out DIR`.

pack.json: {"format":"vj-m5n-1","shares":[3,2,3],"light_rank":1,"params":<params.json>,"files":[...],
"layers":[{"id":0,"mixer":"gdp|attn","ffn":"dense|moe"}],"tensors":[{name,file,offset,bytes,codec,shape,rank,global_shape,axis,begin,end[,experts,stride]}]}
- `name` = source tensor name (e.g. `layers.0.attention.wq.weight`, `mtp_layers.0.…`, `tok_embeddings.weight`, `output.weight`).
  `rank` -1 = replicated (file common), else piece of rank r: global[axis, begin:end]. offsets 4096-aligned inside `file`.
- qscale_weight tensors are dropped (FP8 rounding grid; weights are BF16). Vision tensors skipped.

Codecs
- `BF16` / `F32`: source bytes verbatim, row-major.
- `VJ_Q8_DP4A` [R,C], C%32==0: int8 q[R*C] (pad to 4) then FP16 d[R*C/32]; w = q*d.
- `VJ_E2M1_G32` (routed experts, **lossless**, 4.5 bpw): same plane geometry and size as VJ_Q4_DOT8: u32 codes [R*C/8],
  nibble k of word w = element 8w+k = the raw MXFP4 E2M1 nibble (bit3 sign, bits0-2 index into {0,1,2,3,4,6,8,12}),
  then FP16 d[R*C/32] (d = 2^(e-128), exact); w = sign*lut[idx]*d.
  **Not VJ_Q4_DOT8**: values 8 and 12 do not fit int4, so a uniform 4-bit grid cannot hold MXFP4 without loss.
  Kernel: LUT-expand nibbles to int8 (v_perm_b32) + v_dot4_i32_i8. To reuse a Q4_DOT8 kernel instead, convert at load
  with `m5n::e2m1_to_q4_dot8()` (lossy; error numbers to follow).
- Expert bank `layers.N.experts.w1|w2` shape [R,C] is one expert's piece, `experts`=512, `stride` bytes (256-aligned):
  expert e = offset + e*stride, inside it codes at 0 and d at R*C/2.

Sharding (rank shares 3:2:3)
| tensors | split |
|---|---|
| GDP attention.wq/wk/wv/wo_gate, q/k/v_conv1d, w_beta, w_decay, decay.A_log, decay.dt_bias, o_norm | rows (axis 0) by head: 9/6/9 heads. Source order is head-major [head][householder][dim] |
| GDP attention.wo [3072,1536] | cols (axis 1) by head 9/6/9 |
| sparse attention.wq [4096,3072] / wo [3072,4096] | rows / cols by head 6/4/6 |
| ffn.ffn.w1 rows, ffn.ffn.w2 cols (12288) | 4608/3072/4608 |
| shared_experts.w1 rows, w2 cols (4096); experts.w1 rows, experts.w2 cols (every expert on every rank) | 1536/1024/1536 |
| output.weight rows (262144) | 98304/65536/98304 |
| everything else (router gate, biases, down/up proj, sparse wk/wv, indexer, norms, residual logits, embeddings, mtp_linear) | replicated |
Heads for sparse vs GDP attention are told apart by shape. Partial sums: wo, ffn w2, shared w2, experts w2 give per-rank partials.

## moe-attn lane (latent MoE + sparse attention)
Status 2026-12-22 00:0x: reference semantics verified; kernels in progress, signatures follow.
Semantics (llama.cpp fakerybakery f588180 + mistral vLLM mistral_large5/nvidia): router keys = sigmoid(gate(x_sc)) + bias,
weights = sigmoid[top10]/sum * 3.16 (bias only selects). latent = sum w_i W2_i relu(16 tanh(W1_i z/16))^2,
z = down(x_sc) (no activation), out = up(RMSNorm(latent)) + shared(x_post). Indexer: score_s = sum_h w_h relu(q_h.k_s),
h=4, w = weights_proj(x)/sqrt(512), q = wq_b(LN(x)), k = LN(wk(x)) (one 128-d key), x = attn-normed input;
top-2048 incl. current token. Attention: 16 q heads x256, 1 KV head, NoPE, no q/k norm, scale 1/16.
To packer: routed experts are stored natively (MXFP4 nibbles, lossless), sharded INSIDE each expert, in a lane-interleaved
layout defined by moe-attn (tools/m5n/e2m1_pack.hpp, coming). Please do not requantize them to Q4_DOT8.

## mtp-prefill lane: what the engine/gdp/moe-attn lanes must provide (commit on m5n/mtp-prefill)
Speculative loop (done, CPU-tested): core/m5n_spec.hpp `spec_decode(Backend&, ...)`, `AdaptiveK`, `prefill_plan`.
Backend: `mtp_draft(pending,k,out)`, `verify(in[1..4], argmax)`, `rollback(keep)`; exact contract in the header.
- gdp: verify(M) must be row-for-row identical to M=1 and leave a restorable snapshot after EVERY row
  (recurrent state + conv history). Prefill (chunk up to 512) needs only the final state.
- engine: keep trunk final normed hidden h per row (MTP input). Sparse-attn KV rollback is a length truncate.
MTP block wiring (from llama.cpp PR 35028/35052 diffs, engine/work/ref): e=rms(embed(tok))*mtp_norm_e,
h=rms(h_prev)*mtp_norm_h, x=mtp_linear[concat(e,h)] (e first); r=x+attn(rms(x)*attention_norm);
routed_in=rms(x)*shortcut_moe_pre_norm (from x, not r); r=r+moe(shared_in=rms(r)*ffn_norm, routed_in);
h_next=rms(r)*mtp_norm; logits=output.weight*h_next. Draft step i>1 takes h=h_next of step i-1.
Trunk: routed MoE input is read before the mixer writes (parallel with the mixer), shared expert after.
MTP keeps its own sparse-attn KV over all committed positions (prefill must append it; not FP8 in the DSA config).
Bench binary contract (tools/vj_m5n_bench.py): `ENGINE --pack DIR --prompts P.jsonl --spec off|mtp`
with P lines {"id","ids":[...],"max_new"}; engine loads once and prints one line per prompt:
`VJ_M5N_RESULT {"id","prompt_tokens","prefill_ms","ids":[emitted],"decode_ms","drafted","accepted","k_hist":[n0..n3]}`
prefill_ms covers trunk+MTP KV up to the first token; decode_ms covers ids[1:]. EOS does not stop a bench run.
Commands (M5=/srv/dev-bulk/builds/m5n/mtp-prefill):
- Bench: `gpuq run --cards 3 ... -- python3 $M5/src/tools/vj_m5n_bench.py --engine BIN --pack DIR --out OUT --mri`
- Iron Rule copy with sealed NemoChonk spec: `$M5/work/math_engine/vj-math list`; model `nemochonk_nano_tp3` (no baseline
  yet, so no `prove` for it). Compiled-kernel gate (hw spec only, works now):
  `python3 $M5/work/math_engine/tools/iron_rule_compiler_gate.py --hw $M5/work/math_engine/specs/hw/3x_mi50_gfx906.json --proposal P.json --hsaco K.hsaco`
- Offline ISA/occupancy per kernel: `python3 tools/vj_mri_kernel.py --static-only --hsaco K.hsaco --kernel REGEX --wg N --out OUT`

## mtp-prefill lane: reference detail that is easy to get wrong (2026-12-22)
FFN/expert/shared activation per llama.cpp PR35025 patch (engine/work/ref/lc__src_llama-graph.cpp):
y = relu(16*tanh(x/16))^2, i.e. a tanh soft clamp of x BEFORE squaring, not min(relu(x)^2, 16).
Router: params.json has "router_bias_space":"score", so the bias is added to sigmoid(logits) (NOT to the logits;
llama.cpp adds to logits only when the value is "logit") for selection; expert weights use unbiased sigmoid, normalized over the 10 selected, times routed_scale 3.16.
Confirm against the vLLM fork before a kernel relies on it.

## mtp-prefill lane: ceiling redone for the published GGUF (UPDATE 2), forecast
Q8_0 is 1.0625 B/param (int8 + FP16 scale per 32) and experts stay native MXFP4: per-token bytes are unchanged
(1.82 GB/card even split). Changes: (a) no Q4-trunk escape hatch (no re-quantization), so 300 raw is out;
(b) **the 3:2:3 share layout puts 3/8 (not 1/3) of the sharded work on cards 0 and 2**: raw 3.11 ms HBM-only /
3.69 ms with all-gathers (271 t/s) versus 2.77 / 3.34 ms (299) even. PCIe payloads are ~12 KB per block, so the x8
uplink costs little latency; ask (packer/engine): split 8/8/8 (experts/FFN rows in even thirds) unless a measured
x8 penalty says otherwise. 200 raw now needs <= 1.6x (even) / 1.4x (3:2:3) of the HBM floor incl. eta .782.
Oracle: llama.cpp; reference ids via mtp-prefill/src/tools/m5n/ref_ids_llamacpp.py, then bench `--ref`.
Tokenizer for the bench: mtp-prefill/work/tekken.json (default); encoded prompts in work/bench_prompts/prompts.jsonl.
