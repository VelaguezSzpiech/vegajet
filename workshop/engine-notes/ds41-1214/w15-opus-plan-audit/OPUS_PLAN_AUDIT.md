# OPUS PLAN AUDIT: DS41-1214 bring-up and test plan (Step 1 `w14` + Step 2 `Pass-DS41-1..N`)

Auditor: Claude Opus (w15), 2026-12-14 ~16:10. Read-only audit. No GPU, `/dev/kfd`, `gpuq` or `rocm-smi` was touched, and no
source tree was edited. Scratch scripts are in `w15-opus-plan-audit/scripts/` (copied from `scripts/`) (`shards.py`, `names.py`, `realw4.py`). Each one only reads
the checkpoint.

w14 was still running during this audit (Sonnet, `ninja -j12` in progress, `claude.log` empty, no `INTEGRATION_REPORT.md`).
So I judged w14 on its brief (`w14-ds41-e2e-integrate/prompt.txt`) and on the tree it has built so far.

---

## 0. Verdict: **FAIL** as a plug-and-play proof. The steps are worth running, but they will not prove that the real model works.

The Step 1 + Step 2 loop in `DS41-1214-MEMORY.md:85-99` will make a 2-layer, 256-wide twin run. It will **not** show that the
real 40-layer, 5120-wide checkpoint loads, packs, lowers or runs. I found **one P0 that would break Step 3 on the first
command** and is invisible on the twin. I found **five more structural gaps** that the twin cannot reach by design:

| # | Blocker (all verified on disk, not inferred) | Twin sees it? | Real 1214 |
|---|---|---|---|
| **P0-1** | `vj_fp8_pack` pairs a weight with its scale through `SafetensorsSet::scale_of(weight + suffix)` (`w11 src/core/safetensors_reader.cpp:320-328`, suffixes `_scale_inv .scale_inv .weight_scale .scale _scale` appended to the **full `...weight` name**). 1214 names its scales `X.scale` for `X.weight`. **Measured: 0 of 47,589 real weight/scale pairs resolve. On the twin, 158 of 158 resolve.** Routed experts are dtype `I8`. `is_fp4_codes("I8")` is false (`vj_fp8_pack.cpp:315-317`), and `I8` is decoded as **plain integers** (`:330`, `:351`). | No. The twin uses `model.layers.N.mlp.experts.E.w1.weight.scale`, `F4_E2M1` and `weight_scale_inv` | The Step 3 pack would write garbage routed experts and unscaled FP8 trunk planes, with rc=0 |
| **P0-2** | The twin is **not a 1214 twin**. It is a DeepSeek-V3/HF-style layout (`w2-pack-prep/tiny-spec.json`, `tiny-ds41-1214/model.safetensors.index.json`): `model.layers.N.self_attn.{q_a_proj,kv_a_proj,o_proj}`, `mlp.gate.e_score_correction_bias`, `qk_nope 32 / v_head 32 / kv_lora 64`, F32 trunk scales. It has **no** `hc_attn_*`/`hc_ffn_*`, `attn_sink`, `q_norm`/`kv_norm`, `wq_b`/`wo_a`/`wo_b`, `compressor.*`, `indexer.*`, `gate.bias_vl`, `engram.*` or `mtp.*` | n/a | 1214 is `layers.N.attn.*` / `layers.N.ffn.*`, a 512-wide MQA latent, `o_lora` over 8 groups, an mHC 4-stream, a compressor and an indexer |
| **P0-3** | `VmEngine` has **no DS41 path to iterate on**. The only lowerings are `core/vm_lower_hy4.cpp` and `core/vm_lower_qwen4exp.cpp`, and the engine uses GGUF-style names (`ffn_gate_exps.weight`). Counts across `core/ ir/ models/` of the w14 tree: `hc_attn_fn` 0, `compressor.wgate` 0, `indexer.weights_proj` 0, `main_proj` 0, `engram.k_weight` 0. No consumer reads `VJ_Q4_DOT8`/`FP8_BLOCK` trunk planes (w11 `REPORT.md:14-17,165-167`). No straight MLA program exists (w13 `REPORT.md:67`). `dm_desc.mixer = {blueprint::Mixer::Gqa}` is still hard-coded at w14 `core/vm_engine.cpp:3976` | Step 2 is meant to run `vegajet --tp 3` on the twin | `Pass-DS41-1` will not be a debug pass. It is **unbuilt Phase-3 feature work** (loader name map + `vm_lower_ds41` + trunk consumers) |
| **P1-4** | **No reference can run on this machine.** `inference/model.py` imports `torch` and `kernel.py`, and `kernel.py` is **tilelang (CUDA)** (`act_quant`, `fp4_act_quant`, `fp8_gemm`, `fp4_gemm`, `sparse_attn`, `hc_split_sinkhorn`). `torch` is not installed (`ModuleNotFoundError`). w13 already had to skip its torch cross-check. So w14's "compare vs `inference/model.py`" (`prompt.txt:7,41`) will in practice compare against **a numpy re-implementation written by the same agent that writes the runner**. Errors in the two would be correlated | n/a | Every parity claim inherits this |
| **P1-5** | **The DSpark twin has the wrong shape.** model.py gives stage 0 `main_proj`+`main_norm` and gives the **last** stage `norm`+`markov_head`+`confidence_head` (`model.py:1114-1121`). With `n_mtp=1`, one block has both, and that structure does not exist on disk. The real `mtp.0` has `main_proj` (no `norm`), `mtp.1` has neither, and `mtp.2` has `markov_head`, `confidence_head` and `norm`. Each stage has 128 FP4 experts. `num_nextn_predict_layers: 3` (`config.json:145`) | No | The 3-stage chain, the middle stage, and `dspark_target_layer_ids` 37/38/39 (a 3×5120 → 5120 `main_proj`) are untested |
| **P1-6** | **Context-length thresholds are never crossed.** The w14 scenario is a 16-token prefill + 4 decode + one M=6 step (`prompt.txt:40-42`). The window ring (`sliding_window 128`) never wraps (`model.py:708-718`). `index_topk 512` never truncates. Candidate pre-filtering (`candidate_topk_blocks 2048 × block 8` = 16,384 compressed positions, source L20) never selects anything. The Radix prefix hit never lands mid-compress-group or past the window | No | These paths are untested at any layer count |

A twin with more layers fixes the class coverage. It does **not** fix P0-1 to P1-6. Real-schema data, the real engine and a
real reference fix those, and most of that can start **today**, because the real layers below are already on disk.

---

## 1. What is actually on disk right now (verified against `model.safetensors.index.json` and each shard's own header)

Completeness test: `8 + header_len + max(data_offsets.end) == file size` (`scripts/shards.py`).

| Shard | Content | State |
|---|---|---|
| 01 | vision + aligner | COMPLETE |
| 02 | `embed.weight` BF16 `[129280, 5120]` + image tokens | COMPLETE |
| 03-12 | **layers 0-9**, one layer per shard (≈7.4 GB each) | **COMPLETE** |
| 13-17 | layers 10-14 | partial (14-53 %) at 16:08 |
| 43 | `head.weight`, `norm.weight` | not yet |
| 44 / 45 / 46 | `mtp.0` / `mtp.1` / `mtp.2` | not yet |
| 47 / 48 | `layers.1.engram.*` / `layers.14.engram.*` (101.5 GB each) | not yet |

The brief says "shards 1-10+". The real state is better than that. **Blocks 0 and 2-9 are fully on disk.** Block 1 is complete
apart from `layers.1.engram.*`, which lives in shard 47. Download ETA (`w1-download/download_progress.log` 16:08): 90.5 / 510.3 GB
at 13.2 MiB/s. If shards 47-48 come last, shards 01-46 finish around **20:30** and everything around **00:30**.

Classes the real on-disk layers cover today (classes as defined by w13):

| w13 class | Real layers | On disk? |
|---|---|---|
| window-only | 0, 1 | **yes** (L1 lacks its engram) |
| ratio-2 kv-source (+index source) | 2, 8, 14 | **yes: L2, L8** |
| ratio-2 non-source | 3-7, 9-13, 15-19 | **yes: L3-7, L9** (L9 reads L8's cache, so the source handoff can be tested) |
| ratio-1 kv+index (+candidate source) | 20 | no (shard 23) |
| ratio-1 non-source | 21-23, 25-27, ... | no (shards 24+) |
| ratio-1 index-only (+uses candidates) | 24, 28, 32, 36 | no (shard 27) |
| DSpark MTP | mtp.0-2 | no (shards 44-46) |

Real schema facts the plan currently gets wrong:

* **`wo_a` ships as `F8_E4M3 [8192, 4096]` with an `F8_E8M0 [256, 128]` scale (32×32), not BF16.** model.py declares it BF16
  only because `convert.py:157-173` dequantizes it. This has three consequences. w14's brief tells the twin to use "BF16
  `wo_a`" (`prompt.txt:34`), which is wrong. w11's `--trunk-fp8-roles wo_a` (16/32-bit only, `vj_fp8_pack.cpp:13,1198`) never
  fires on the real file. The "verbatim" baseline in `DS41-1214-MEMORY.md:36` and `calibrated_ds41_sim.py:101-107` (4.341
  GB/GPU, "88.8 tok/s") counts `wo_a` at 2 B/weight. That overstates the baseline by about 12.58 MB × 40 ≈ **0.50 GB/GPU/token**,
  so the true `--trunk-w4` saving against the shipped checkpoint is about **0.73 GB, not 1.24 GB**. The absolute `--trunk-w4`
  target (3.10 GB) is unaffected.
* All trunk scales are `F8_E8M0`, and every FP8 trunk tensor uses 32×32 blocks. The twin uses F32 scales, so the C++ UE8M0
  *trunk*-scale path has never run.
* Non-source layers (L3, for example) have **no** `compressor`/`indexer` tensors. Sources (L2, L8) have `compressor.{wkv,wgate,norm}`
  in BF16, and `indexer.{wq_b FP8, wk BF16 [128,512], weights_proj BF16 [32,5120], k_norm}`.
* `hc_attn_fn` / `hc_ffn_fn` are F32 `[24, 20480]` (1.97 MB each). `attn_sink` is F32 `[64]`.
* Every layer has both `ffn.gate.bias` and `ffn.gate.bias_vl`. w7 found that the w2 scorer can pick the wrong one
  (w7 `REPORT.md:96`).

---

## 2. Blind spots in a 2-layer twin, point by point

### 2.1 Can 2 layers cover the 7 w13 MLA classes? **No. At most 2 of 7.**

Taken from the real config, layers 0..1 are **both window-only** (`compress_ratios[0..1] = 0`, `config.json:61-62`). A 2-layer
twin "with exact 1214 naming `layers.0..1`" (`prompt.txt:34`) therefore has **no compressor, no indexer, no KV sharing, no
ratio-2 path, no ratio-1 path and no candidate path.** Remapping ratios to fit 2 layers still covers only 2 of 6 backbone
classes, and model.py sharing is order-dependent. `SharedAttentionRuntime` publishes `compress_kv` / `topk_idxs` /
`candidates`, and each consumer reads whatever the **most recent** source published (`model.py:720-760,1170-1180`). A source
therefore has to come before its consumers in the same ratio band.

**Exact minimum: 6 backbone + 3 DSpark = 9 blocks.** The order is forced by the source-before-consumer rule:

```
L0 r0 window-only (+engram)           L3 r1 kv+index source (+candidate source)   L6 mtp.0 (main_proj, main_norm)
L1 r2 kv+index source                 L4 r1 non-source                            L7 mtp.1 (plain)
L2 r2 non-source                      L5 r1 index-only (uses candidates)          L8 mtp.2 (norm, markov, confidence)
dspark_target_layer_ids = [3,4,5]
```

**Recommended: 10 backbone + 3 DSpark = 13 blocks** (`ds41-mini13`). This mirrors every real transition, not just every class:

```json
"num_hidden_layers": 10, "num_nextn_predict_layers": 3,
"compress_ratios":        [0,0, 2,2,2,2, 1,1,1,1, 0,0,0],
"kv_source_layer_ids":    [2,4,6],
"index_source_layer_ids": [2,4,6,8],
"candidate_source_layer_id": 6,
"engram_layer_ids":       [1,4],
"dspark_target_layer_ids":[7,8,9]
```

| Twin layer | Mirrors real | Covers what the 9-block minimum misses |
|---|---|---|
| L1 window-only + engram | L1 | engram on a window-only layer (real topology) |
| L2 r2 source / L3 r2 non-source | L2 / L3-7 | |
| **L4 r2 source + engram / L5 r2 non-source** | L8 or L14 / L9 | **source handoff**: L5 must read L4, not L2 (an off-by-one source lookup bug). Engram on a kv-source (real L14) |
| L6 r1 kv+index+candidate source | L20 | |
| L7 r1 non-source | L21-23 | reads L6's index |
| L8 r1 index-only | L24 | own indexer, `owns_k=False` (reuses L6's index K), candidate-masked |
| L9 r1 non-source | L25-27 | reads **L8's** `topk_idxs` but **L6's** `compress_kv` (split producer) |
| mtp.0/1/2 | mtp.0/1/2 | 3-stage chain, 128 experts top-3, `main_proj` 3×d → d |

This 13-block layout also feeds `w13` `straight_coverage_report` real, non-placeholder input. w13 `REPORT.md:70` says the
all-`Mla` vector it uses is a placeholder.

### 2.2 Does `d < 5120` hide the geometry landmines? **Yes, every one of them.**

| Landmine | Real 1214 | Twin (`tiny-spec.json`) | Effect on the twin |
|---|---|---|---|
| L5 BAR0 flag aliasing | d=5120 → 20 AR tiles/token; **M=6 → 120 tiles > 64** (w8 `L5`, `PREEMPTIVE_OPT_CHECKLIST.md:52`) | d=256 → 1 tile/token, M=6 → 6 tiles | Cannot alias. You need d ≥ 2,731 for M=6 to exceed 64 tiles. **w13's own finding (`REPORT.md:65`)** says the fused straight path at d=5120 has *no legal tiling* for M≥4 except the never-run batch kernel. The twin can never reach that state |
| L6 `rx_b` overrun | 122,880 B (M=1) vs 737,280 B (M=6) | ~6 KB | Bounds never stressed |
| w12 sub-wave `K=768` | `moe_inter 2304 / 3 = 768` exactly | `moe_inter 128 / 3` = **ragged 43/43/42** | The `vj_subwave_dot8_k768` kernels are **dead code** on the twin. The twin instead runs a ragged-K split the real model never has |
| `wq_b` K=1280 sub-wave | q_lora 1280 | 64 | dead code |
| `o_groups` TP split | 8 → **3/3/2**, `wo_a` 3 groups × 4096 | 2 → **1/1/0** | The twin drives a *zero-group rank*, a degenerate path the real model never takes, and never runs the 3/3/2 imbalance (L13) |
| heads TP split | 64 → 22/21/21, head_dim 512 | 8 → 3/3/2, nope32+rope16 | Different attention architecture altogether (V3-style, not a 512-wide MQA latent with a 64-dim rope tail and inverse-RoPE on `o`, `model.py:782`) |
| vocab TP split | 129,280 → **43,094/43,093/43,093** (pad 43,136) | 512 → 171/171/170 | The remainder pattern differs. The tropical head and markov head never see real row counts |
| router kernel variant | 160 kept experts → `r3k6` (w3) and 128 DSpark → `r2k3` | 10 kept → `r1k6` | The shipping router kernels never execute |
| `.text` ≤ 24,576 B (L2) | — | — | **Already failing, unflagged:** w14 `HSACO_GATE_TABLE.md` lists `vj_router_sqrtsoftplus_topp` object `.text` = **181,220 B** and `vj_mla_olora_sliding_delta` = **56,796 B**, both with `gate=PASS` because the gate column ignores `.text`. Either split the objects or make the gate fail |
| mHC | `hc_fn [24, 20480]` fp32 | absent | The highest-ranked fusion (checklist item 2) has no tensor to fuse |

**Fix:** the CPU and GPU twin must keep **every width at its real value** (d 5120, 64×512 heads, q_lora 1280, o_lora 1024,
o_groups 8, index 32×128, moe_inter 2304, vocab 129,280 with the real tokenizer, hc 4). Shrink only **depth** (13 blocks) and
**routed expert count per layer** (for example 24 source → keep 10, plus one layer at 192 → keep 160 so `r3k6` runs). Size
estimate: about 600 MB/block FP8+FP4 source × 13 + embed 1.32 GB + head ≈ **9-11 GB** source, about 3-4 GB packed. That fits
3× MI50 and `$DEV_BULK` without trouble.

### 2.3 Can we test **real** downloaded layers right now? **Yes, and the plan should start there.**

I ran it (`scripts/realw4.py`, CPU, numpy). It decodes real FP8-E4M3 with E8M0 32×32 scales, then re-quantizes to an
approximation of `VJ_Q4_DOT8` (FP16 scale per 32, amax/7, clip [-8,7]) on real layers 2, 5 and 9:

| Role (real L2 / L5 / L9) | W4 weight cos | W4 relL2 | y=Wx relL2 (Gaussian x) | w11 Gaussian-twin relL2 (`REPORT.md:53-57`) |
|---|---|---|---|---|
| `attn.wq_b` | 0.9952 / 0.9952 / — | 0.0987 / 0.0994 / 0.0995 | 0.098 | 0.0692 |
| `attn.wo_b` | 0.9952 | 0.097-0.098 | 0.098 | 0.0703 |
| `ffn.shared_experts.w1` | 0.9952 | 0.098 | 0.098 | 0.0690 |
| `ffn.shared_experts.w2` | 0.9949-0.9951 | 0.099-0.101 | 0.100 | 0.0703 |
| `ffn.shared_experts.w3` | 0.9952 | 0.098 | 0.097 | 0.0690 |

**On real weights, W4 weight error is about 40 % higher than the twin reported (relL2 0.098 vs 0.069, roughly twice the
error power).** w11 predicted this ("Real weights have heavier tails", `REPORT.md:68-69`; measured kurtosis 3.1-8.0). This is
the number to carry into the KL gate, and the twin could never have produced it.

With what is on disk today, the following is possible:

* **CPU, now:** weight-level W4/FP8 fidelity per role for L0 and L2-L9, after P0-1 is fixed. Then **teacher-forced hidden-state
  cos/relL2/KL-proxy at each layer output** through the real L0→L9 prefix on w7's calibration tokens, FP8 reference vs
  `--trunk-w4`, one role ablated at a time. The engram contribution is zeroed in both arms until shard 47 arrives. Logit-level
  KL needs `head.weight` (shard 43).
* **Pack, now:** run w7's scorer on blocks 5-9 (≈300 s/block, `w7 REPORT.md:123`; blocks 0-4 already done) → pack the real
  slice `L0,L2-L9 + embed` with `--recipe b --trunk-w4 --verify-pack --verify-index`. That is the first time `vj_fp8_pack`
  would touch real bytes.
* **GPU, once a DS41 lowering exists (P0-3):** single-layer and 10-layer real-weight TP=3 parity on real L2 (source) + L3
  (consumer) + L8/L9 (handoff). Footprint ≈ 2 GB/layer at Recipe B keep160 → ≈ 22 GB across 3 cards. This is the only test
  that hits 22/21/21, 3/3/2, K=768 and 120-tile M=6 **with real numerics**.

### 2.4 Does w14 wire into the real `VmEngine`? **No.**

* w14's runner is explicitly "our unified CPU/emulated runner calling the real integrated w3 … w13" modules (`prompt.txt:39`),
  and GPU execution is forbidden (`prompt.txt:10`). It is a standalone harness. It **cannot** catch `VmEngine` descriptor,
  `m_resolve`, `status 1`, lowering or `bd.barrier` bugs (the Ling `Pass-Ling-3c` class).
* The w14 tree contains no DS41 code path for it to wire into anyway (P0-3). Even `vj_hc_mix` / `vj_flash_latent` from
  `vj-models-prep` appear only in `vm_lower_qwen4exp.cpp`, `vm_layer_program.cpp` and Qwen model files. No DS41 lowering
  references them.
* The w4 `layer_plan_kvshare_delta.patch` adds sharing *metadata* to `ops/layer_plan.hpp` ("nearest source at or before",
  per-layer `attn_kv_source_layer_id`). Nothing in `vm_engine.cpp` consumes it yet.
* Consequence: Step 2's `vegajet --tp 3 --raw -n 16 --sweep 3` on the twin `.vjpack` (`MEMORY.md:94`) will fail at model
  description or lowering, before any kernel runs.

### 2.5 Merge and sync story: **none exists.** Four divergent copies, and one base that was never recorded.

| Tree | `core/vm_engine.cpp` | Provenance |
|---|---|---|
| `w2-pack-prep/src-baseline` = `w2/src` = `w11/src` = **`w14/src`** | 8,696 lines, sha `bab681717999` | `rsync` of the **dirty working tree** of `vj-models-prep` at about 14:00, `.git` excluded, **no base SHA recorded** (`w2 PREP_REPORT.md` §1) |
| `/srv/dev-bulk/builds/vj-models-prep` (`feat/ernie-ling-prep`, HEAD `846b9c5`) | 8,708 lines, sha `ce1c13ba2f40`, **modified 16:07 while this audit ran**, 40 dirty paths | live, moving |
| `$EXP/src` (Ling, origin `r02/safe-A`) | **12,148 lines**, sha `38a4c4910971`, 82 dirty paths | **16 commits ahead** of `846b9c5`. Carries `mtp_mixer_for` (`:5529-5532`). Its `ds-ling-wire-straight` copy was being edited during this audit |
| w14 vs current `vj-models-prep` | — | 57 paths differ (`diff -rq`) |

The DS41 tree is based on the **oldest** engine, about 3,450 lines and 16+ commits behind the Ling engine that has actually
run on silicon. Every Ling fix that Step 2 expects to "carry straight over" (`MEMORY.md:60-64`, for example the MTP mixer fix)
is **absent** from the tree Step 2 would build. The plan also says "zero touch to Ling's `$EXP/src`" (`MEMORY.md:92`), so
there is currently no path by which those fixes could arrive.

Recoverable: `w2-pack-prep/src-baseline` is a pristine copy of the snapshot. So the DS41 delta is exactly
`diff -ruN w2-pack-prep/src-baseline w14-ds41-e2e-integrate/src` (40 paths as of 16:10). It can be rebased as a patch series.

### 2.6 Further blind spots in the plan

1. **Reference fidelity is load-bearing in model.py and will be easy to get wrong in a hand-written port.** Window KV is
   FP8-act-quantized after RoPE (`model.py:707`). Compressed latents are **FP4**-act-quantized in groups of 16 with E4M3
   scales (`:756`). `o` is FP8-act-quantized before the block-diagonal `wo_a` einsum (`:786-789`). Inverse RoPE is applied
   to `o` (`:782`). `attn_sink` is part of the softmax. Compressor `wkv` runs in fp32 for ratio>1 (`:446`). The real-config
   defaults trap (L12) is covered by w13. A non-mirrored port of any of these produces "parity" against the wrong function.
2. **model.py has no TP=3 reference.** `vocab % world_size` asserts (`:160`), and `n_heads // 3` and `o_groups // 3` truncate
   (`:628,635`). The reference must run at `world_size=1`, and TP=3 parity is engine(TP3) vs ref(TP1). Say so in the gates.
3. **There is no reference for DSpark speculation at all.** "nothing calls forward_spec" (`model.py:129-130`). M=6
   correctness can only be self-consistency: greedy M=6 output == M=1 output, slot m bit-equal for m = 0..5 (L1). Drafter
   numerics are checked against w6's `dspark_ref.py`, which is an independent port and therefore needs its own audit.
4. **Radix prefix hit (w10) on compressed caches.** A prefix that ends mid-group (odd length at ratio 2) must restore the
   Compressor's partial `kv_state`/`score_state` (`model.py:452`). A prefix longer than 128 must restore the window ring at
   `pos % 128`. A 16-token even-length prompt tests neither.
5. **The DSpark draft-weight pack is unspecified.** 3 stages × 128 FP4 experts. w8 item 10 estimates 3.8-13.6 GB, and no
   recipe in `vj_fp8_pack` targets `mtp.*.ffn.experts`. Recipe B's keep-list is scored only over `layers.N`.
6. **The w7 scorer's router input is a proxy** (embedding → `ffn_norm`, w7 `REPORT.md:64`). Once the real-prefix CPU
   reference from §3 exists, re-score L0-L9 from **real residual-stream hidden states** and compare keep-lists (overlap@160)
   before trusting the proxy for L10-L39.
7. **`calibrated_ds41_sim.py` has zero DS41 anchors.** The "0.0-4.1 %" error is an in-sample fit on Qwen/Hy4
   (the Hy4 M=6 row uses hand factors `1.15, 4.6, 0.82, 1.4`, `:84`). The DS41 byte budget (`:101-109`) omits mHC
   `hc_fn` (2 × 1.97 MB × 40 = **157 MB/token**, fp32, replicated; w8's own `ds41_model.py:45` counts it) and
   compressor/indexer weights (≈ 88 MB). It also uses the BF16 `wo_a` baseline. Label every DS41 tok/s in
   `MEMORY.md:39-42` as **[E]** until the first live run.
8. **GPU contention.** Ling `ds-ling-wire-straight` is live and will compete for `gpuq`. Put Step 2's slot needs into the
   reservation plan explicitly.

---

## 3. Upgraded test-and-iterate plan (actionable diff)

Rule for every step: **a test counts only if it runs on real-schema bytes, through the real `VmEngine`, against a reference
that was not written by the same worker that wrote the code under test.**

### Step 0: Fix what blocks everything (CPU, today, about 1-2 h)

| # | Change | Where | Gate |
|---|---|---|---|
| 0.1 | `scale_of()`: also probe `strip_suffix(weight, ".weight") + {".scale", ".scale_inv", "_scale"}` | `core/safetensors_reader.cpp:320` (in the w14 tree) | new unit test on a 3-tensor fixture named like 1214. **On the real index: 47,589 / 47,589 pairs resolve** (reuse the `scripts/names.py` logic) |
| 0.2 | Treat `I8` as **packed FP4 (2 E2M1 per byte)** when its scale is `F8_E8M0` and `scale.cols × 32 == 2 × weight.cols` (real: `[2304,2560]` + `[2304,160]`). Fail loudly on any other `I8`+scale combination | `tools/vj_fp8_pack.cpp:315-351` | `--dump-fp32` of `layers.0.ffn.experts.0.w1` byte-identical to w7's numpy decode (w7 proved its own decode exact on 24 real experts) |
| 0.3 | Drop the "BF16 `wo_a`" assumption everywhere: w14 `prompt.txt:34`, the generator spec, `MEMORY.md:36-38`, `calibrated_ds41_sim.py:101-109` (verbatim = FP8 `wo_a`) | docs + sim | ledger: the verbatim baseline on the real slice matches the file bytes |
| 0.4 | Make the `.text ≤ 24,576 B` column fail the HSACO gate; split `vj_router_sqrtsoftplus_topp` (181,220 B) and `vj_mla_olora_sliding_delta` (56,796 B) into per-variant objects | `w14 scripts/gate_table.py` | `HSACO_GATE_TABLE.md` has no PASS row above 24,576 B |
| 0.5 | Fetch **headers only** for shards 13-48 with HTTP `Range: bytes=0-<8+N>` (a few MB in total, same endpoint and User-Agent as `w1-download`) → `real_schema.json` with dtype and shape for all 96,085 tensors. This is the only way to know the L20 compressor, `mtp.*` and `head` schemas before the download finishes | new `w1-download/fetch_headers.py` | 96,085 / 96,085 tensors with dtype and shape |
| 0.6 | *(Optional, your call: it would pause the running download.)* Re-prioritize the downloader: shards **23 (L20), 27 (L24), 24 (L21), 43 (head/norm), 44-46 (mtp)** next. That is 7 × 7.4 GB ≈ 52 GB ≈ **70 min**. Then **all 7 classes exist as real weights** about 3 h earlier | `w1-download` | — |

### Step 1′: Independent reference + real-schema twins (CPU, replaces w14 deliverable 2)

1. **Reference = unmodified `inference/model.py` on CPU.** Create a CPU-only torch venv under `/srv/dev/opt/venvs/ds41-ref`
   (toolchain path per STORAGE.md; installing needs your approval because it downloads about 200 MB of wheels). Have a
   **separate worker (not w14)** write `kernel_cpu.py`: pure-torch `act_quant`, `fp4_act_quant`, `fp8_gemm`, `fp4_gemm`,
   `sparse_attn`, `hc_split_sinkhorn`, line-checked against `kernel.py`'s tilelang bodies. Inject it with
   `sys.modules['kernel'] = kernel_cpu` before `import model`. Run `convert.py --mp 1`. Gate: `kernel_cpu` ops vs w13 RoPE /
   w3 router / w6 DSpark numpy mirrors at relL2 ≤ 1e-6. The point is that **three independent implementations agree**.
2. **`ds41-realslice`**: real `embed` + real **L0, L2-L9**, renumbered to a 9-layer config that keeps the real class order
   (`compress_ratios [0, 2,2,2,2,2,2,2,2]`, `kv_source [1,7]`, `index_source [1,7]`, engram off). The head is synthetic with
   the real shape until shard 43 lands, then real. All bytes are real except the head.
3. **`ds41-mini13`**: **real widths** (§2.2), the 13-block topology from §2.1, and schema copied **exactly** from
   `real_schema.json` (names, dtypes, shapes, `.scale` naming, E8M0, I8-packed FP4, `bias_vl`, `attn_sink`, `hc_*`,
   compressor/indexer only on sources, `mtp.0/1/2` asymmetry). Weights for classes not yet downloaded are **cloned from the
   real on-disk layer with the same role** (for example ratio-1 trunk ← real L3-L9 trunk, indexer ← real L2/L8). Use Gaussian
   noise only for tensors with no on-disk role donor. Re-clone from the real L20/L24/mtp as their shards land. Experts: 24 →
   keep 10 on most layers, **one layer 192 → keep 160** (runs `r3k6`), mtp 128 → top-3 (`r2k3`).
4. **Scenario matrix** (replaces `prompt.txt:40-42`). Run every row on both twins, engine vs reference:

   | Scenario | Crosses |
   |---|---|
   | prefill 16, decode 4 | baseline |
   | prefill **300**, decode 8 | window wrap (128), `cutoff = seqlen % win` split |
   | prefill **1,537** (odd), decode 8 | ratio-2 `compress_len > 512` → `index_topk` truncates; odd tail = partial compressor group |
   | prefill **≥ 16,400 on ratio-1 layers**; on mini13 also a config variant with `candidate_topk_blocks 4` so it bites at about 40 tokens | candidate pre-filter actually selects |
   | Radix: turn-2 prefix = 129 and 1,537 tokens | hit lands past the window and mid-group: **0 recomputed, logits bit-equal to the cold run** |
   | M=6 DSpark, 3 stages | slot m == M=1 bit-for-bit for m = 0..5 (L1), greedy-identical over 64 tokens |
5. **Real-weight quality gates (from §2.3):** per-role W4 ablation on `ds41-realslice`, teacher-forced over 192-token windows
   of the w7 corpus (5 domains). Report hidden-state relL2/cos per layer now, and logit KL once `head` lands. Ship a role in
   W4 only if KL ≤ the threshold you set **from the FP8 reference noise floor**, not from the twin.

### Step 2′: GPU through the real `VmEngine` (replaces `MEMORY.md:92-95`)

0. **Before any `gpuq` slot:** build the DS41 engine path in the **rebased** tree (Step 4 below):
   1. loader name map for 1214 safetensors names → `ModelDesc`
   2. `vm_lower_ds41.cpp` that consumes w4's `attn_kv_source_layer_id` / `attn_index_source_layer_id`, w13's RoPE layout and
      `validate_config`, and w11's `VJ_Q4_DOT8`/`FP8_BLOCK` trunk planes
   3. `mtp_mixer_for` (port it from `$EXP/src:5529`)
   4. w13 `straight_coverage_report` printed at startup, with `VJ_DS41_STRICT_STRAIGHT=1` in CI

   Offline gate: `vegajet --plan-only` (or the equivalent dry-lower) on `ds41-mini13` and `ds41-realslice` prints
   **13/13 and 9/9 layers lowered, 0 generic fallbacks, 0 `status 1` descriptors**.
1. `Pass-DS41-1` (`gpuq run --cards 3`): `ds41-mini13`, real widths, M=1. Gate: per-layer hidden-state parity vs the CPU
   reference, layer by layer (dump after each block). The first divergent layer identifies the class that broke.
2. `Pass-DS41-2`: `ds41-realslice` (**real bytes**), M=1 then M=6, `VJ_BAR0_AR_BATCH` once (L5/L6, never run on silicon).
   Gate: 22/21/21 and 3/3/2 split parity, `plan_ar_tiles` not REJECT, 0 UE/CE/DE.
3. `Pass-DS41-3..N`: the full scenario matrix from Step 1′.4 on GPU, then **3/3 runs token-identical** (L17) before any
   tok/s is written down.
4. Each new real shard (23, 27, 43, 44-46) swaps a cloned layer in `ds41-mini13` for the real one. Rerun Pass-2/3. When the
   last donor is replaced, mini13 is effectively real L0-L9 + L20/21/24/25 + real mtp.

### Step 3′: Full 1214 drop-in (unchanged in spirit, now actually plug-and-play)

* Same commands as `MEMORY.md:96-99`, plus one pre-flight: `vj_fp8_pack --verify-index` on the **realslice pack** must
  already have passed (it has, by then). The full run then differs from realslice only in layer count.
* Add `w13 straight_coverage_report` = **43/43** and `validate_config` 0 errors as hard preconditions to the benchmark.
* Refit `calibrated_ds41_sim.py` with **DS41 anchors only** (realslice M=1/M=6, then full). Add `hc_fn` and
  compressor/indexer bytes to the ledger first.

### Step 4: Merge and sync protocol (new)

1. Pick **one** base: `$EXP/src` HEAD (most advanced, silicon-proven, already contains `846b9c5` and `29dbddc`). Get Ling's
   OK, then create a new worktree/branch `feat/ds41-1214` **from that commit**. This is a read-only branch point and edits
   nothing in Ling's tree.
2. Turn the DS41 delta into a patch series: `diff -ruN w2-pack-prep/src-baseline w14-ds41-e2e-integrate/src`, split per
   worker (w2, w3, w4, w6, w9-w13), and apply with `git am -3` onto `feat/ds41-1214`. Record the w14 base SHA and each
   borrowed kernel's source sha256 (L9).
3. Forward-port weekly: `git rebase` `feat/ds41-1214` onto Ling's HEAD. CI on the branch is `ctest` + `privacy_audit.sh` +
   HSACO gates (with `.text`) + the Step 1′ CPU matrix.
4. Upstream the model-agnostic pieces (scale-name fix, I8-FP4, `layer_plan` sharing, trunk consumers) to
   `vj-models-prep feat/ernie-ling-prep` as separate commits. Keep DS41-specific config handling under `models/`.

### Proposed replacement text for `DS41-1214-MEMORY.md` §5 (I did not edit it, because that file is outside my `$WORK`)

```
5. Live Bring-Up (revised by w15 audit, see w15-opus-plan-audit/OPUS_PLAN_AUDIT.md)
0. Step 0 (CPU): fix scale_of(".scale") + I8-packed-FP4 in vj_fp8_pack (0/47,589 real pairs resolve today);
   drop BF16-wo_a assumption; .text gate; fetch real headers for shards 13-48 -> real_schema.json.
1. Step 1' (CPU): unmodified inference/model.py on CPU torch + independent kernel_cpu.py;
   twins = ds41-realslice (real L0,L2-9 bytes) + ds41-mini13 (real widths, 10+3 blocks, real schema,
   role-cloned weights); scenario matrix incl. >128, >1,024 odd, >=16,400 ctx, Radix 129/1,537, M=6 x3 stages;
   real-weight per-role W4 KL gate (real W4 relL2 = 0.098, not the twin's 0.069).
2. Step 2' (GPU): vm_lower_ds41 + 1214 loader map + mtp_mixer_for in feat/ds41-1214 (rebased on $EXP/src);
   offline dry-lower 13/13 + 9/9, 0 fallbacks; then Pass-DS41-1 (mini13 M=1, per-layer parity),
   Pass-DS41-2 (realslice real bytes, M=1/M=6, BAR0 batch once), Pass-DS41-3..N (full matrix, 3/3 identical).
3. Step 3: full 1214 = realslice with 40 layers; coverage 43/43 + validate_config clean are preconditions.
```

---

## 4. Answer to the core question, in one paragraph

No. As written, Step 1 + Step 2 would show that a 256-wide DeepSeek-V3-shaped toy runs through a CPU harness that the real
engine never calls. Meanwhile the real checkpoint **cannot even be packed** (0 of 47,589 scale pairs resolve, and the I8
experts are read as integers). The real engine **has no DS41 lowering**. The real geometry (5120 / 22-21-21 / 3-3-2 / K=768 /
120 tiles / 43,094-row vocab) and the real context thresholds (128 / 512 / 16,384) **never execute**, and the only available
"reference" would be a port written by the same worker. The good news is that **10 of 40 real layers, covering 3 of 7 classes,
are already on disk**, plus the real embedding and tokenizer. With the Step 0 fixes (hours, not days), a CPU torch reference,
real-width role-cloned twins and a DS41 lowering in a branch rebased on Ling's engine, the arrival of shard 46 becomes a
change in layer count instead of first contact with the real model.
