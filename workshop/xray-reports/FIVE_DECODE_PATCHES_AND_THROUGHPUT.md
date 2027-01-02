# Five code changes I would test on the VegaJet TP=3 decode path

**Decision:** Start with a lossless router-weight packing experiment and an M=2 specialization of routed Gate/Up. The former has the strongest *verified premise*; the latter attacks the biggest *measured interval*. Next, remove duplicate activation quantization at two producer/consumer boundaries. Finally, move the GDN gate functions to where their inputs are produced. None of these requires pruning, changing model precision mathematically, or rewriting the PCIe collective.

**Speed answer:** On the saved workload, **170.84 tok/s (+7.00)** is what **0.50 ms less real decode time per step** would buy. **It is a target, not a measured or predicted gain.** No variant below has been run on a GPU in this review. A precise combined speedup is not identifiable from a profile of the old code. The last section gives the conversion and the hurdles for 175, 180 and 200 tok/s.

## Evidence and scope

I inspected the actual universal-engine checkout at `e04320bd59f00aecee9380b91f0c5a74f5739a77`, including the verify kernel, descriptor construction and weight conversion, not the frozen Ornith runner. I used the original Run 4 JSONL, not just its sorted findings, and inspected the router weight bits in both shards of the locally resolved Qwen4-35B-A3B UD-Q4_K_XL model. The trace has no model hash, so the file inspection below identifies the **local model**, not a proved historical hash match. All timings below are the existing profiled M=2, TP=3 decode, not prefill or a universal ranking across prompts. Paths/lines are relative to `/srv/dev/projects/vegajet-universal/` at that commit. **K** below means `ops/kernels/vj_vm_verify_straight.hip`; **E** means `core/vm_engine.cpp`.

| Rank by timed opportunity | Parent interval (ms/step) | Patch | What can actually disappear |
|---|---:|---|---|
| 1 · routed TopK + expert Gate/Up | 1.995 | Specialize the one- and two-token-per-expert cases; simplify winner selection | Generic indexing/control and unnecessary live accumulators; not expert weight bytes |
| 2 · expert + shared down | 0.954 | Quantize shared activations once, before the existing phase-3 handoff | Repeated conversion in 240 WGs and a specific alias-protection barrier |
| 3 · GDN QKVZ/conv/BA | 0.923 | Produce Q8 activation blocks once instead of quantizing the same vector independently in each WG | Redundant input work; not the QKVZ weight stream or convolution |
| 4 · router + shared Gate/Up | 0.850 | Exact 16-bit high-word storage for F32 routers when round-trip is lossless | Half the router weight payload, not half the phase latency |
| 5 · GDN delta + gated norm | 0.550 | Compute sigmoid/decay once per head and token at the BA producer | Repeated nonlinear math and parameter reads; not the recurrent update |

These are five *places to change code*, not five measured savings. Combined stages are deliberately labeled as such. In particular P23 includes routing, P4 includes shared work, and the GDN patches can move timing from one interval to another. The 0.81 ms MoE collective/post interval is real, but its peer flag wait, payload movement and local postprocessing are not interchangeable. I have stronger source evidence for the five changes below than for a network rewrite.

## 1. Specialize the expert multiplicity that actually occurs

**Where:** K:539–643 (TopK/union), 647–660 (tile selection), 686–797 (routed Gate/Up and handoff). Keep the existing split rule initially. The inner loop **already** issues Gate and Up loads for `b` and `b+32` (716–723); “add a second prefetch” is not a new patch.

**Math:** For two top-8 sets with union size `U` and all 16 selections retained, `n_both=16−U`, `n_single=2U−16`. Applying that to the recorded unions gives **11,458 singleton and 4,191 shared expert-layer-step instances** (73.2% singletons over the 31 warm steps). This last split is inferred assuming no selection was dropped; log `nc` to confirm. Regardless of pruning, an expert cannot occur more than twice in this M=2, distinct-top-k path. Yet the code sets up four token indices, eight FP accumulators, a runtime `dj` loop, and a `j0+=4` chunk loop. The real question is which of these survive code generation—not whether four tokens are present.

**Edit:** For `M==2 && inline_ef && nb_d==64`, dispatch **uniformly per expert tile** to a one- or two-consumer dot body using the already-read `nc`. For `nc==1`, load exactly `s_mk[u*kMaxM]`, derive its token once and keep one Gate and one Up accumulator. For `nc==2`, keep two pairs; load each Gate/Up weight once and apply to both assigned tokens. Keep block order, the second block's `fmaf`, `warp32_sum`, SiLU, scratch indices, and final Sub4 quantizer unchanged. Leave the generic path untouched for all other cases. Guard or fall back on any unexpected count. Compare the production loop ISA, not just the HIP text: if LLVM already eliminated these costs or cloning spills, do not keep the clone.

**Separate toggle in the same interval:** K:568–586 performs four ballots per winner to find a lane and within-lane index. Preserve lexicographic winner `(lowest lane, lowest component)` with `mask=ballot(lm==best)`, `wl=ffs(mask)-1`, and a shuffle from `wl` of its first matching local component. Exactly one ballot rather than four; keep the outer wave max, normalization, first-seen expert order and tie semantics. A CPU check of 8,000 successive winner selections on tied finite inputs agreed with first-index selection. It is not a GPU test; exercise masked lanes, equal scores, nonfinite policy and sentinel handling before enabling. Do not book the ballot improvement separately against the whole P23 time.

**Pass/fail:** Dump ordered IDs/weights, Gate/Up and quantized `eq/es` on identical inputs. Compare singleton-heavy and overlap-heavy layers; report P23 and emitted-token wall on the same acceptance path. If only tiny-U fixtures improve or the compiler grows the object past its gate, reject. Do not change split and this dot body in the same first comparison.

## 2. Remove the shared-down scratch alias, not a necessary memory fence

**Where:** K:514–536 writes shared FP32 activations into `d->fo`; 791–797 ends phase 3; 803–870 starts phase 4; 955–973 writes actual down outputs back to `d->fo`. Descriptor: `ops/kernels/vj_vm_straight_desc.hpp:MoeStraightDesc`; verify bindings E:2744–2850. Do not confuse these with the separate M=1 builder near E:3364.

**What the code does:** At the captured shape `sh_ff=160`, so `nb_sh=5`. With `M=2`, the `M<=bm_max_p4` arm reads shared FP32 values from `fo` and runs the same `quant_q8_32` in every WG. All readers must finish **before any WG overwrites `fo`**. That is why the phase-4 barrier at K:869 exists. Across 40 layers there are `40×240×2×5 = 96,000` logical Q8 block conversions per rank for **400 distinct blocks**. That is an operation count, not a 240× latency promise. In the raw trace, subtracting the three named MoE barrier durations from the same step/rank's aggregate leaves median **72.8 / 70.4 / 71.0 µs**. Slot 4 is absent from the per-phase table; stamp it explicitly before crediting savings.

**Edit:** In the captured small-M path, after the phase-1 publication and before the existing phase-3 barrier, assign one producer per `(token, shared block)`; e.g. `bi=8*wg+hw`, `bi<M*nb_sh`. These producers read the 32 FP32 values in the old order and use the exact same `quant_q8_32` to produce `shared_q8` and `shared_scale`. Prefer existing `d->xq/xs` **only after proving** size, alignment and non-alias with live phase-3 input, split counters and outputs for every opted-in descriptor. Otherwise allocate dedicated per-rank verify scratch, bounded for permitted M. The phase-3 publish set must include every new writer (first two WGs for this case); enforce that invariant and the same release/visibility guarantees already used for inter-WG data. In P4 load the packed buffers into LDS via the existing load pattern at 841–851, retain its local sync/permutation, and remove **only** the small-path phase-4 `fo` read-before-overwrite barrier. Other paths keep their barriers. If earlier publication is impossible, test disjoint FP32 scratch first; it isolates the alias cost without changing quantization.

**Pass/fail:** Byte-compare Q8 blocks and scales, check shared/routed down output and AR input, and stress many consecutive steps with changing activations. Compare **P3+P4** together; moving work into P3 is not a win by itself. Reject if a new full-chip barrier is required or the new buffers alias a concurrently live tensor.

## 3. Stop rebuilding the GDN input quantization in each GEMV workgroup

**Where:** K:2123–2135 invokes `hc_pre_verify` with F32 output and null Q8 outputs, then `gemv_q8_verify_lds<1u>`. K:1655–1707 reloads that FP32 vector, quantizes it into private-to-WG LDS, and applies the W4 permutation/sum; the dependent dot begins at 1733. `GdnStraightDesc` already names `acq/acs` (descriptor lines 41–46); E:2898–2932 binds them. A pointer being non-null is not proof of capacity for M tokens.

**Math and implementation:** `d=2048` means 64 blocks per token. For M=2 the GEMV prologue computes 128 distinct blocks **240 times**, or 30,720 logical block conversions per GDN launch. Have the HC producer or a cooperating producer group emit the 128 blocks once, then let all GEMV WGs load Q8 plus scale and apply the existing LDS permutation exactly once. Preserve the FP32 output first for comparisons. Do **not** simply switch `hc_pre_verify<true>` to `<false>`: the fast F32 producer at K:1449 maps only eight output channels per WG, whereas quantization scales cover 32. The generic Q8-emitting arm at 1541–1548 is a useful diagnostic but changes HC scheduling and possibly summation order.

**First isolated experiment:** Keep the fast producer unmodified. Immediately **after** its existing final sync, have the first 16 WGs pack 128 blocks (eight half-waves per WG), publish them with a producer-counted sync, and branch Mode 1's consumer to packed input. Measure whether saved conversions beat this *additional* sync and global traffic. If yes, develop a producer mapping that owns 32 final channels per block and can emit Q8 before the existing final sync, without altering per-channel reductions. Validate that the final publication counts match the new mapping. Gate on `hc>1`, M=2, DenseW4, correct stride/capacity, and that exact Mode 1 producer; leave GQA and Mode 2 alone. If the isolated version loses, do not promote it; a fused variant needs its own end-to-end evidence.

**Pass/fail:** Compare producer FP32, Q8 bytes/scales (pre-permutation), QKVZ, BA and convolution state, including rollback snapshots. Time **HC-up + QKVZ/conv/BA**, not GEMV alone. Reject if it consumes too much LDS, crosses the VGPR limit, or just moves the bottleneck to HC-up.

## 4. Halve router weight bytes with a bit-exact codec

**This is the first patch I would actually build.** K:386–395 streams an F32 `[256,2048]` router. The code at E:2748–2805 already has `VEGAJET_ROUTER_F16`; that is a different experiment. It rounds weights to IEEE half, and its K:368–385 loop groups eight inputs differently. Enabling it is **not** the lossless change proposed here.

**New evidence from the weights:** I read all 41 `blk.*.ffn_gate_inp.weight` tensors in the two local GGUF shards. All **21,495,808** F32 bit patterns have their low 16 bits clear. IEEE-half conversion and conversion back to F32 changes **5,372** entries, **5,151 in the 40 main layers**. Thus, for these tensors, the exact identity is `bits32 == (uint32(bits32 >> 16) << 16)`. This is a storage property, not an assumption that FP16 is accurate enough. Scan the actual post-transformation buffer selected by the engine before enabling; a source-file property need not survive weight absorption or repacking.

**Edit:** In the verify descriptor builder, add a distinct, audited storage-mode flag, not the existing IEEE-half bit. Pack `uint16_t(bits >> 16)` only if **every** element passes the bit-round-trip test; otherwise retain F32. Prefer packing from the host-side weights before upload; an initial experiment can reuse E's existing conversion seam. Size/lifetime the optional allocation and account for retained F32 copies. In the kernel, preserve the F32 branch's `c=local_t; c<c4n; c+=128` assignment. For each original `float4`, load four packed halfwords (one aligned 8-byte load), expand each by shift + **bitcast** to F32, then use exactly K:391–409's FMAs, accumulator and wave/partial sum tree. Do not use a floating-point half conversion. Keep bias, top-k and any shared gate unchanged. Record the *effective* descriptor mode; today's trace derives a router flag from the environment at E:7234.

**Budget:** `40×256×2048×(4−2) = 41.94 MB` fewer logical router weight bytes per verify step **per rank**. Replicated ranks read in parallel: do not multiply that number by three to claim wall time. The 0.850 ms parent also contains shared computation. If the shared producer already arrives last, even perfect router compression might not advance the barrier. Capture arrivals by producer class and compare final release. Verify expanded bytes and every router logit bit, including ties, before comparing tokens.

## 5. Hoist GDN decay and gate functions to their natural producer

**Where:** K:1711–1715 selects BA rows; K:1829–1833 stores the FP32 BA projections. After the existing phase-4 publication at 2135, the fast delta loop at 2188–2194 loads `alpha`, `beta`, `dt_bias[h]`, `a_arr[h]` and evaluates the functions again in each row group. The raw input identities are `beta=ba[m,h]`, `alpha=ba[m,nv+h]`.

**Math:** `decay[m,h] = exp(softplus(alpha[m,h]+dt_bias[h])*a_arr[h])` and `gate[m,h] = sigmoid(beta[m,h])` do not depend on state row `e` or K lane `sub`. A head has 128 state rows; the fast path assigns eight rows per WG, so **16 different WGs per head** execute the same head-dependent expressions. That is redundancy across WGs even if the compiler already makes some operations uniform within a wave. The recurrent FMAs and their order **do** depend on the row; leave them alone.

**Edit:** In Mode 1's BA writeback only, each beta-row producer computes and stores `gate`; each alpha-row producer computes and stores `decay`. No cross-row reduction is needed. Use separate scratch in the diagnostic build so raw BA is still available for comparison; only reuse `ba_out` after auditing every reader for that dispatch path. Add a uniform descriptor switch: matching delta fast path loads the transformed floats and skips the old functions. Preserve original math functions, bounds, FP mode and the phase-4 publication. Start with linear, non-batched M=2; do not silently change generic, batched, tree or rollback semantics. The already fused last-WG gated norm at 2269–2285 is **not** a new fusion opportunity.

**Pass/fail:** Compare gate/decay and state/output bits, accept/reject snapshots and the next step after rollback. Time **QKVZ/BA + delta** and the last-producer arrival; extra math on the BA producer can extend the preceding phase. This is cheaper to prototype than redesigning the GDN state layout, but the whole 0.550 ms is not on offer.

## Throughput: what recovering time would actually buy

Run 4's raw summary says **64 emitted tokens in 390.61 ms**, `spec_verified=32`, `spec_accepted=31`, reported throughput **163.84 tok/s**. Use total decode, not the 12.11 ms warm median. Holding token count, step count and acceptance fixed, if the *average realized end-to-end saving* is `s` ms across all 32 steps, then `new_tok_s = 64000 / (390.61 − 32s)`. If only some steps benefit, divide the actual total milliseconds saved by 32 first.

| Real wall saving per step | Resulting tok/s | Recovered tok/s vs 163.84 |
|---:|---:|---:|
| 0.25 ms | 167.27 | +3.43 |
| 0.50 ms | 170.84 | +7.00 |
| 0.75 ms | 174.57 | +10.73 |
| 1.00 ms | 178.47 | +14.63 |

Conversely: **170 requires 0.442 ms; 175 requires 0.778 ms; 180 requires 1.095 ms; 200 requires 2.207 ms** per step. My first combined milestone would be **0.50 ms**, about 9.5% of the five listed parent durations if their improvements flowed straight through to wall. That percentage is a hurdle, **not an efficiency assumption**. There is no defensible way to apportion it to the five patches yet. Combined gain can be zero or negative: ranks overlap, producer work moves between phases, an extra fence has cost, and only the last dependency advances wall. Production baseline and gain must be measured without profiling.

## Order of work and evidence required to keep it

1. Build **#4** first: the weight-property check is already positive on disk, the fast path can decline per tensor, and logits give a tight correctness test. Build **#1** next with independent multiplicity and ballot switches. Then **#2**, whose alias gives a concrete reason for a removable sync. Gate **#3 and #5** separately and together because they share the QKVZ/BA boundary.
2. Hold model, rank/shard assignments, MTP policy, prompt, context, clocks policy and binaries fixed. Record actual selected variants and rejection reasons. In sparse-profile builds capture rank-local begin/end and active producer IDs. Compare same-step, same-rank phase pairs and last consumer, not a sum of independent maxima.
3. Require production/profile HSACO resource metadata (including LDS, per-symbol text, VGPR/private bytes and SGPR spills); do not spend GQA's remaining code budget on MoE/GDN specializations. Separate optional code objects are preferable to an over-budget universal binary. Preserve a forced-old-path control.
4. Check intermediate equivalence before speed: exact routing and quantized bytes, full output IDs, recurrent state on rejection, repeated runs and at least one lower-acceptance prompt. Test absent optional data, short tails, noneligible shapes and generic fallbacks. Guard against stale scratch across consecutive steps.
5. For each survivor run alternating **uninstrumented** A/B in one window, at least three pairs (four or more for noisy runs), then longer decode on several prompts with health/clock capture. Report pair wins, median paired ms/emitted token, spread and total IDs. Finally run **old vs all winners** as its own A/B. That final measurement—not the sum of the five profiler deltas—is the recovered tokens/second.

### Reproducible checks performed for this report

- Rank/phase and union calculations: `xray_v3/xray_raw.jsonl`, drop first step for phase medians; retain its full summary for end-to-end throughput. Original capture root is linked in the accompanying `INDEPENDENT_BOTTLENECK_AUDIT.md`. Source lookup: `git -C /srv/dev/projects/vegajet-universal rev-parse --short HEAD` returned `e04320b`.
- GGUF bit check: iterate both shards with `GGUFReader`, select names ending in `.ffn_gate_inp.weight`, assert `float32`; count `np.count_nonzero(a.view(np.uint32) & 65535)` and `np.count_nonzero(a.astype(np.float16).astype(np.float32).view(np.uint32) != a.view(np.uint32))`. Totals including the MTP layer: 0 and 5,372. This tested the real weights without dispatching a kernel.
- TopK check: 1,000 deterministic 256-score arrays sampled from 16 integer values, eight successive removals each; selecting the lowest winning lane then its lowest matching component matched the first global maximum 8,000/8,000 times. It checks the finite tie rule, not GCN codegen.
- No engine sources modified, no GPU performance run, no assertion of a shipped speedup. The output of this work is the patch specification and the checked arithmetic.
