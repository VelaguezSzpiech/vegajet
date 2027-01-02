
## gdp lane (gated DeltaProduct mixer): kernels ready, branch m5n/gdp (65f5e17)
ABI: ops/kernels/vj_m5n_gdp_abi.hpp (`GdpKA`, 144 B by value); semantics + layouts: core/m5n_gdp_reference.hpp.
Code object vj_m5n_gdp.hsaco (register flags in cmake/hsaco_manifest.cmake are required). All WGs 256 threads.
- `vj_m5n_gdp_step` grid (nh): m = 1..5 tokens; writes the state after every token. pos = committed tokens
  (0 = fresh, rings need no clearing). Rollback = call again with a smaller pos; nothing to copy.
- chunked: `_prep` (nh,c) -> `_recur` (nh) -> `_finish` (nh,c), AQL barrier bit between. c <= 5 also keeps
  every per-token state (verify), larger c only the final one. rec buffer: c*nh*720 floats.
- Layout for nh local heads, update-major as in the GGUF: proj = q[nh][128] | k[3][nh][128] | v[3][nh][64] |
  gate[nh][64] (= wq, wk, wv, wo_gate rows of one card); conv_w [nh*704][4] f32 (q,k,v order); w_decay int8
  [nh][3072] + f16 [nh][96]; w_beta int8 [3][nh][3072] + f16; neg_exp_a = GGUF ssm_a. Rings: conv_ring
  [8][nh*704] f32, s_ring [8][nh][64][128] f32.
- Projections and wo: vj_gemv_q8_fused. **Use rg=7 for the 6144x3072 projection (39 us), not 4 (47 us)**.
MEASURED on card 1 (<pci-45>), random weights, nh=8, one card, per layer, HIP stream (not AQL):
step M=1 22 us (M=4 77 us); chunked M=4 40 us, so use the chunked path for verify with m=4; prefill recurrence
5.4 us/token at C=512; proj GEMV 39-44 us; wo GEMV 8 us; proj+step+wo 77 us (rg=8). 32 layers = 2.5 ms/token
of GDP per card before collectives: above the Neon forecast's budget, GEMV efficiency (about 500 GB/s) first.
Parity vs CPU reference: <= 9e-7 rel (nh 6/8/9); step M=4, chunk and M=1 bit-identical.

### gdp round 2 (cbe3640): use these for M <= 5 decode
- `vj_gemv_q8_fused` is faster, bit-identical, same ABI (6144x3072: M=1 39 -> 30.6 us, M=4 86 -> 55 us). Rebuild only; rg 4..14 all about equal now.
- `vj_m5n_gdp_step4(GdpKA)`: same args as `..._step`, grid (nh, 4). M=1 11 us (step: 18), M=4 35 us (step: 62).
  `out` is o*silu(z) WITHOUT the per-head RMSNorm and o_norm. Its only valid consumer is
- `vj_gemv_q8_fused_hnorm(GemvQ8FusedKA, uint64_t o_norm)` (second kernel argument; o_norm = f32 [nh*64]) for wo:
  applies RMSNorm(64, eps 1e-5)*o_norm to x while quantizing. cols % 64 == 0. Bit-identical to norm-then-GEMV.
  Do not feed step4 output to the plain GEMV. `vj_m5n_gdp_step`, chunk kernels and their outputs are unchanged.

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

## packer lane: DIRECT GGUF load path (replaces "pack format v1", which is withdrawn: no .vjdata pack exists)
Branch m5n/packer: `core/m5n_gguf_load.{hpp,cpp}` (add both files to your target), checker `tools/vj_m5n_gguf.cpp`
(`FILE plan|check|dump`). No second copy on disk: each rank reads its slice from the GGUF at load time.
  m5n::GgufModel g; g.open(path, {1,1,1}, err); for (auto& t : g.tensors()) g.load(t, rank, staging, err);
  (size = t.image_bytes(rank), thread safe; t.load_one() for one expert; t.ranges[rank] = global ranges held).
Names are the GGUF names (blk.N.…, token_embd, output). Model file: /srv/ai/work/mistral5-nano-gguf/ (final:
/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/). The MTP block is GGUF blk.40.

Codecs ([R,C] = the rank's piece)
- `F32` verbatim.
- `VJ_Q8_DP4A` (from Q8_0, deinterleaved only): int8 q[R*C] pad4, FP16 d[R*C/32]; w=q*d.
- `VJ_E2M1_G32` (from MXFP4, **lossless**): u32 codes[R*C/8], nibble k of word w = element 8w+k (element order, not
  ggml's j/j+16), then **u8 e[R*C/32]** pad4; w = {0,1,2,3,4,6,8,12,-0,-1,…,-12}[nibble] * 2^(e-128), e=0 -> 0.
  Changed from v1: the scale is the exponent byte, not FP16 (real data has e=63, below FP16 range). As f32 bits:
  d = e ? (e-1)<<23 : 0.
  moe-attn: if your lane-interleaved layout differs, repack from this image (or give me the function to call).
- Expert bank: 512 images `stride(rank)` bytes apart (256-aligned).

Sharding: even 1:1:1 (configurable), ranks = shares index.
| GGUF tensor | split | rank pieces (0/1/2) |
|---|---|---|
| GDP attn_q, attn_gate, ssm_alpha, ssm_a, ssm_dt, ssm_norm | rows by head | 8/8/8 heads |
| GDP attn_k, attn_v, ssm_beta (stored [householder][head][dim]) | rows by head in each of 3 householder runs; piece keeps [hh][local head] order | 8/8/8 |
| GDP ssm_conv1d [16896,4] (q, k x3, v x3) | rows by head in each of the 7 runs | 5632 each |
| GDP attn_output [3072,1536] | cols by head | 512 each |
| sparse attn_q rows / attn_output cols (16 heads) | by head | 6/5/5 heads (1536/1280/1280) |
| ffn_up rows, ffn_down cols (12288) | grain 32 | 4096 each |
| ffn_up_shexp rows, ffn_down_shexp cols, ffn_up_exps rows, ffn_down_exps cols (4096) | grain 32 | 1376/1376/1344 (UPDATE 5) |
| output.weight rows | grain 32 | 87392/87392/87360 |
| everything else (token_embd, router, latent up/down, sparse attn_k/v, indexer, norms, hc_*, nextn.*) | replicated | |
Partial sums per rank: attn_output, ffn_down, ffn_down_shexp, ffn_down_exps (the expert latent sum must be reduced
BEFORE ffn_routed_norm). Full model per card (from `plan`): about 18.4 / 18.4 / 16.9 GiB.

Twin (exact geometry, 4 blocks = real 0,3,4,40 renumbered 0..3, real metadata/tokenizer, random weights, sparse):
/srv/ai/work/mistral5-nano-twin/nemochonk-twin-4blk.gguf (7.3 GB logical, 1.1 GB on disk; do not copy without
--sparse). Only experts 0..63 are non-zero and exp_probs_b steers routing to them; vocab rows >= 4096 are zero.
Block 0 = GDP+dense FFN, 1 = sparse attn+MoE, 2 = GDP+MoE, 3 = MTP.
Generator: tools/m5n/m5n_gguf_twin.py. Bytecheck vs official repo: 8 experts in 4 blocks, 0 mismatches.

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

## engine lane (2026-12-22, branch m5n/engine)
- Oracle (CPU, numpy): `tools/m5n/m5n_oracle.py run --ckpt MODEL.gguf|SAFETENSORS_DIR --prompt P -n N --dump OUT`,
  parity: `... cmp --ref OUT --got DIR` (taps bNN.mixer_in/gdp_conv/gdp_state_out/mixer_out/ffn_in/ffn_out/router_ids/
  moe_latent_in/moe_latent_sum/streams, final; .npy [positions, width], full width summed over ranks).
  `Model.mtp_step` is the MTP numpy reference (mtp-prefill: no need to write another).
- Model description + plan: core/m5n_model.hpp (`make_plan(GgufFile)`), check with tools/m5n/m5n_plan.cpp.
  TP=3 even: GDP 8/8/8 heads, attention 6/5/5, expert+shared hidden 1376/1376/1344 (32-aligned), dense 4096,
  vocab 87392/87392/87360. 1075 GGUF tensors all covered; per rank 18.03/18.01/17.65 GiB incl. 1.15 GiB replicated.
- Engine loads the GGUF directly (no second copy on INTENSO; the safetensors pack path is not needed).
- Per block two exchanges: X1 = mixer partial [3072] + expert latent partial [768]; X2 = dense/shared FFN partial [3072].

### engine: runnable raw decode (2026-12-22)
`tools/m5n/build_engine.sh OUT` then under gpuq:
`OUT/vj_m5n_engine --gguf M.gguf (--ids 1,2,3 -n 8 | --prompts P.jsonl) [--devices 0,1,2] [--layers N] [--dump DIR]`
(--pack is an alias of --gguf, file or directory; --spec off only; default --devices 0,0,0).
Parity: `m5n_oracle.py run --ckpt M.gguf --tokens ... --int8-act --layers N --dump REF`, then `cmp --ref REF --got DIR`.
To moe-attn: (a) vj_m5n_moe_up reports sgpr_spill_count 2; (b) Neon forecast asks for native 1-byte UE8M0 scales
(fp16 costs ~5.9% expert bytes); (c) sparse indexer kernel needed beyond 2048 tokens.

## moe-attn: MoE kernels READY (branch m5n/moe-attn @ 7e0df1d) — engine: please re-take the file
The copy in m5n/engine is older (FP16 scales, sgpr spill 2 in moe_up). 7e0df1d has byte scales (VJ_E2M1_G32 image as-is),
0 SGPR/VGPR spills, VGPR <= 60. Files: ops/kernels/m5n/{m5n_abi.hpp,m5n_dev.hiph,vj_m5n_moe.hip}; test
tools/m5n/test_moe.py (--backend emu|gpu, --gguf FILE CHECKER LAYER RANK). Each kernel takes one by-value struct
(m5n_abi.hpp). Grids are in workgroups:
| kernel | grid | block | args |
|---|---|---|---|
| vj_m5n_quant | (ceil(dim/64), n) | 64 | QuantArgs; split=1 for z (expert input byte order) |
| vj_m5n_router_topk | M | 64 | RouterArgs; M=1: pass items/tokref/nitems and SKIP router_plan |
| vj_m5n_router_plan | 1 | 256 | PlanArgs (M>1, M<=512) |
| vj_m5n_moe_up | (item_capacity(M), ceil(hs/64)) | 256 | UpArgs |
| vj_m5n_moe_down | (item_capacity(M), 12, nchunk) | 256 | DownArgs; nchunk=4 (reduce accepts 1,2,4) |
| vj_m5n_moe_reduce | (12, M) | 64 | ReduceArgs -> latent partial [M][768] (ride mixer all-reduce) |
| vj_m5n_moe_norm | M | 256 | NormArgs: sum of nparts, RMSNorm * gamma, fp32 out (then up_proj GEMV) |
hs = this rank's expert hidden rows, any multiple of 32 up to 1536. Shared-expert / dense FFN activation:
vj_m5n_quant with crelu2=1, split=0 (fp32 -> activated Q8 + scale per 32).
Measured on card 1, M=1, hs=1408 (min of batches, includes launch): topk 13.7, quant 3.9, up 14.8, down 16.1,
reduce 5.7, norm 5.7 us. M=512: up 1.6 ms, down 2.3 ms. Parity: exact vs numpy Q8 reference (2e-7); Q8 activations add
0.9 % error against float activations.

## moe-attn: sparse (DSA) attention kernels READY (branch m5n/moe-attn @ 1fb6f89) — lifts the 2048 limit
ops/kernels/m5n/vj_m5n_attn.hip (+ m5n_abi.hpp, m5n_dev.hiph); test tools/m5n/test_attn.py. One by-value struct each.
All ranks hold the full KV and indexer-key caches (replicated); only the Q heads are sharded (nh = 6 or 5 <= 6).
Per sparse layer, x = attention_norm output, M new tokens at cache position pos (M <= 512):
 1 trunk GEMVs: attn_q -> fp32 [M][nh][256]; attn_k, attn_v -> [M][256]; indexer attn_k_b(x) -> [M][128];
   attn_q_b(q_input_norm(x)) -> [M][4][128]; indexer_proj(x) -> [M][4]
 2 vj_m5n_layernorm (grid n, block 256) for q_input_norm (dim 3072, before attn_q_b) and k_norm (dim 128); eps 1e-6
 3 vj_m5n_kv_append (4, M) b64;  vj_m5n_attn_q (2, M*nh) b64
 4 vj_m5n_idx_prep M b256;  vj_m5n_idx_score (M, ceil((pos+M)/64)) b64 and vj_m5n_idx_select M b256
   -- 4 only when pos+M > 2048, but idx_prep must ALWAYS run so the key cache is complete
 5 vj_m5n_attn_chunk (M, nchunk) b256, nchunk = ceil(min(pos+M,2048)/128);  vj_m5n_attn_merge (nh, M) b256
 6 output fp32 [M][nh*256] -> attn_output GEMV (column shard)
Bytes: KV row 528 per token per layer; indexer key row 132. Rollback = lower pos. MTP block uses the same kernels.
Measured card 1, M=1 (us, includes launch): kv_append 4.5, attn_q 4.4, idx_prep 5.5, idx_score 6.4 (16 @40k),
idx_select 4 (<=2048) / 24 @3k / 133 @40k / 441 @130k, attn_chunk 17 (<=128 keys) .. 32 (2048), merge 4-10.
Parity 5e-7 vs numpy int8 reference; int8 Q/K/V differ 0.7-3.6 % from float (reference itself uses FP8 KV).
Known limit: idx_select is one workgroup per token; at 1M context it would take milliseconds per layer.

### engine round 2 (8c9a5c8+): state for the neon-raw branch (branch from m5n/engine)
- One AQL stream per rank per token (tools/m5n/m5n_hsa.hpp), BAR0 all-reduce kernel vj_m5n_allreduce (FP32 wire,
  73 per token), fused write+reads, embed/argmax on GPU, gdp step4 + hnorm GEMV, DSA attention to 32k. --profile gives
  per-kernel times. Cheap targets seen in profiles (3 ranks sharing one card): write_mix ~27 us, argmax ~139 us,
  fmv (F32 router gate) 32-42 us, FP32 all-reduce wire.
- Verified on the 6-block synthetic model only; llama.cpp (PR 35028/35025/35052, CPU) agrees with the oracle on blocks
  0-5. Real weights: tools/m5n/parity_real.sh WORKDIR [N].

## mtp-prefill: speculative decode + chunked prefill on the engine (branch m5n/mtp-prefill)
Engine flags: --chunk C (1..64), --spec off|mtp, --shortlist 32768, --min-k, --max-k, --draft-test, --mtp-probe.
forward(tokens M, base) serves raw (M=1), verify (M<=4) and prefill (M=chunk). All-reduce pieces of 16384 floats,
write_mix grid = rows, FmvKA grid (W rows, forward rows). M>=12 uses vj_prefill_gemm_q8 instead of the GEMV.
GPU is on safety hold since 00:45:36 (RAS UE on card <pci-45>); chunk 64 unverified.
