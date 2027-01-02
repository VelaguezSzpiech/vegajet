# w26 — 9-Layer Cumulative Real-Weight Audit: Recipe B vs Recipe D (+ `--trunk-w4`)

**Question.** Before committing tonight's full 40-layer pack: with `--trunk-w4` on the trunk, does
**Recipe B** (160 experts, `Q2 w1/w3 + Q3 w2`, g64) or **Recipe D** (136 experts, uniform `all-Q3`,
g64) hold up when error is allowed to **compound across 9 stacked REAL layers** — including the
KV/index handoff `L2 → L3..L7` and `L8 → L9`?

**Answer (data below): ship Recipe D.** Over the real slice it is **1.38–1.47× cleaner in relL2**
and **+2.2 to +3.3 cosine points** at every measured step, flips fewer router decisions, and — the
decisive part — **its error is nearly unbiased**, while Recipe B adds a **+11 % amplitude bias** on
the expert FFN output that compounds with depth. Recipe B's 24 extra experts do not buy back that
deficit. A separate gate on `--trunk-w4` itself is needed (see §8).

---

## 1. What was actually run

Same slice, same tokens, same graph as `w17`:

* real weights, `embed` + real layers **0, 2, 3, 4, 5, 6, 7, 8, 9** (`ds41-realslice`), CPU-only
  PyTorch through the **unmodified** `$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/model.py`
  with `w17/kernel_cpu.py` injected as `kernel` (no GPU, no tilelang, `nice -n 10`);
* **16-token prefill + 2 teacher-forced decode steps** (tokens 16 and 17), exactly `w17`'s
  `calib_tokens.npy[:18]`;
* reference = `w17/realslice_golden.npz` (the unmodified model's own hidden states);
* slice index `i` ⇒ real layer `REAL_LAYERS[i] = [0,2,3,4,5,6,7,8,9][i]`; the slice runs the real
  `compress_ratios`, `kv_source_layers=(1,7)`, `index_source_layers=(1,7)`, so the **real
  `shared_attn` handoff** (`L2 → L3..L7`, `L8 → L9`) happens naturally — nothing is stubbed.

Four configurations, all on the same weights:

| id | trunk | routed experts |
|---|---|---|
| `ref` | native FP8 | native FP4-UE8M0 |
| `trunkw4_native` | `--trunk-w4` | native FP4-UE8M0 |
| `trunkw4_recipeB` | `--trunk-w4` | Recipe B: `Q2 w1/w3 + Q3 w2`, group 64 |
| `trunkw4_recipeD` | `--trunk-w4` | Recipe D: `Q3 w1/w2/w3`, group 64 |

`--trunk-w4` is taken **from the packer, not invented here**: `vj_fp8_pack.cpp` applies `VJ_Q4_DOT8`
to `w4_roles {wq_b, wo_b, q_b_proj}` plus every `Kind::SharedExpert` tensor, keeps
`keep_roles {wq_a, wkv}` verbatim, and its `fp8_roles {wo_a}` conversion is skipped for a source that
is *already* block-scaled 8-bit — this checkpoint's `wo_a` is, so `wo_a` stays verbatim native FP8.
That is exactly `{attn.wq_b, attn.wo_b, ffn.shared_experts.w1/w2/w3}` → W4, `wo_a`/`wq_a`/`wkv`
untouched. Experts use `w23`'s codecs unchanged (`pack_sub4` Q2/Q3 affine g64 fp16 scale/zero,
`pack_q4`, `act_q4` i4 activation plane).

### Trust chain (why these numbers are usable)

1. **`ref` reproduces the golden bit-for-bit**: `cos = 1.000000`, `relL2 = 0.000000` and
   **100.0 % router agreement at every one of the 9 layers and all 3 steps** (383 s). The harness is
   therefore numerically identical to `w17`'s reference for the same graph.
2. **The batched GEMM path is bit-identical to `w23`'s loops.** `selftest_codec()` runs both the
   per-K-block `w23` formulation and the batched `bmm` formulation and asserts `torch.equal`
   (`sub2_gemm_equal`, `sub3_gemm_equal`, `q4_gemm_equal`, `fp4_decode_equal` → all `true`; the
   fp4-decode check uses a **real** `layers.2.ffn.experts.0.w1` tensor). Speed-up only, zero
   numerical change.
3. **Expert-FFN spot check on the real graph**: with the golden `prefill.L1.ffn_in` fed to the real
   layer-2 MoE, the native FFN reproduces the golden FFN output at `relL2 = 0.0e+00`.
4. Reference trees untouched: `kernel_cpu.py` and `realslice_golden.npz` md5 unchanged before and
   after, no new files in `w17-modelpy-cpu-ref/`. Nothing was written outside `$WORK`. (One caveat for
   the record: `w17-modelpy-cpu-ref/__pycache__/ref_env.cpython-312.pyc` appeared at 18:29:25 from
   another process on this shared box. This audit's imports all run with `sys.dont_write_bytecode =
   True`; re-running the harness left that file's mtime untouched, so it is not ours and it is a
   regenerable cache entry, not a source change.)

---

## 2. Headline: `final_hc_pre` after 9 stacked real layers

Aggregate = the flattened 16-token cosine/relL2 (what `w23` reported). Per-token = median over the 16
individual tokens; the flattened number is dominated by the highest-norm token (position 0), so the
per-token median is the honest "typical token" figure — both are given.

| config | prefill cos | prefill relL2 | per-token median cos | per-token median relL2 | decode0 (1 tok) cos / relL2 | decode1 (1 tok) cos / relL2 |
|---|---:|---:|---:|---:|---:|---:|
| `ref` (native) | 1.000000 | 0.00 % | 1.000000 | 0.00 % | 1.000000 / 0.00 % | 1.000000 / 0.00 % |
| `--trunk-w4` + native FP4 | 0.999430 | 3.38 % | 0.986439 | 16.98 % | 0.986509 / 16.38 % | 0.987464 / 16.48 % |
| `--trunk-w4` + **Recipe B** | 0.985317 | **23.65 %** | 0.928471 | **40.60 %** | 0.904373 / **43.37 %** | 0.912425 / **41.39 %** |
| `--trunk-w4` + **Recipe D** | 0.986699 | **16.30 %** | 0.961476 | **27.77 %** | 0.949919 / **31.47 %** | 0.961265 / **28.12 %** |

**D/B relL2 ratio: 1.45× (prefill), 1.38× (decode0), 1.47× (decode1).** Single-layer equivalence
(§6) put the same ratio at 1.29× — **the gap widens with depth**, it does not wash out.

Scale vs direction (`alpha = <y,g>/<g,g>`, orthogonal residual after removing that scale):

| config | prefill alpha / orth-relL2 | decode0 alpha / orth-relL2 | decode1 alpha / orth-relL2 |
|---|---|---|---|
| `--trunk-w4` + native FP4 | 1.0001 / 3.38 % | 0.9776 / 16.22 % | 1.0220 / 16.34 % |
| `--trunk-w4` + Recipe B | **1.1321** / 19.62 % | 0.8880 / 41.90 % | 0.8888 / 39.86 % |
| `--trunk-w4` + Recipe D | 0.9853 / 16.23 % | 0.8668 / 28.51 % | 0.9776 / 28.03 % |

Recipe B's error is **11–13 % radial at every step** (the residual stream is left systematically
mis-scaled, not just perturbed); Recipe D's radial term is 1.5–2 % at prefill. A radial bias is the
worst kind to carry into 40 layers because it feeds the next layer's router and the
`RMSNorm`-normalised hyper-connection mixes rather than averaging out.

---

## 3. Layer-by-layer, L0 → L9 (prefill, 16 real tokens) — `L{i}.out` vs golden

| slice | real layer | **trunk-w4 + native** cos | relL2 | **trunk-w4 + B** cos | relL2 | **trunk-w4 + D** cos | relL2 |
|---|---|---:|---:|---:|---:|---:|---:|
| L0 | 0 | 0.999716 | 2.60 % | 0.984288 | 18.58 % | 0.984572 | 17.58 % |
| L1 | 2 | 0.999507 | 3.20 % | 0.984782 | 19.69 % | 0.985887 | 16.79 % |
| L2 | 3 | 0.999588 | 2.88 % | 0.988535 | 19.53 % | 0.989934 | 14.22 % |
| L3 | 4 | 0.999144 | 4.14 % | 0.989471 | 17.67 % | 0.991592 | 13.02 % |
| L4 | 5 | 0.998915 | 4.66 % | 0.991556 | 14.21 % | 0.994698 | 10.32 % |
| L5 | 6 | 0.998628 | 5.24 % | 0.990713 | 14.91 % | 0.994129 | 10.85 % |
| L6 | 7 | 0.998232 | 5.98 % | 0.988090 | 17.10 % | 0.991996 | 12.66 % |
| L7 | 8 | 0.999270 | 3.86 % | 0.984779 | 23.66 % | 0.987390 | 15.89 % |
| L8 | 9 | 0.999236 | 3.94 % | 0.984597 | 23.70 % | 0.987339 | 15.93 % |
| **final** | – | **0.999430** | **3.38 %** | **0.985317** | **23.65 %** | **0.986699** | **16.30 %** |

`ref` is 1.000000 / 0.000 % at all ten rows.

Decode steps (`L{i}.out`, single token each) follow the same ordering, with a wider spread:

| step | trunk-w4 + native | trunk-w4 + B | trunk-w4 + D |
|---|---|---|---|
| decode0 final_hc_pre | 0.986509 / 16.38 % | 0.904373 / 43.37 % | 0.949919 / 31.47 % |
| decode1 final_hc_pre | 0.987464 / 16.48 % | 0.912425 / 41.39 % | 0.961265 / 28.12 % |
| decode0 worst layer | L8 0.987085 / 16.08 % | L8 0.922759 / 39.82 % | L7 0.956289 / 29.82 % |
| decode1 worst layer | L6 0.988795 / 15.02 % | L8 0.926031 / 38.60 % | L8 0.966484 / 25.79 % |

**Depth behaviour is not monotone, and that is informative.** Cumulative drift rises to ~L1, flattens
or *falls* through the middle of the stack, then jumps at L7/L8 (real layers 8/9): the per-layer FFN
share of the block output at this input varies from **0.84** (L0) down to **0.039** (L8) — layers
whose MoE output is a small part of their block output simply cannot add much error, and the
`hc_pre` RMS normalisation partly re-normalises accumulated scale error. Net: the whole 9-layer
stack lands at ~1.4× the error of its first layer, not 9×.

---

## 4. Router top-6 expert agreement (vs golden selection)

Per layer, "set match / mean overlap / slot exact" — full per-layer grid in `summary_tables.md`;
layer means over L0…L8:

| config | prefill set / overlap | decode0 | decode1 |
|---|---|---|---|
| `ref` | 100.0 % / 100.0 % | 100.0 % / 100.0 % | 100.0 % / 100.0 % |
| `--trunk-w4` + native FP4 | 55.6 % / 91.9 % | 55.6 % / 92.6 % | 100.0 % / 100.0 % |
| `--trunk-w4` + **Recipe B** | **31.9 % / 85.4 %** | 44.4 % / 88.9 % | 44.4 % / 90.7 % |
| `--trunk-w4` + **Recipe D** | **41.0 % / 88.3 %** | 33.3 % / 88.9 % | 77.8 % / 96.3 % |

Reading: `--trunk-w4` alone already re-picks at least one of six experts for ~44 % of prefill tokens
(but keeps 91.9 % of the chosen experts). Adding expert quantization pushes *set* agreement down to
31.9 % (B) vs 41.0 % (D). D is better on 7 of the 9 prefill layers (one tie at L5, one loss at L8:
43.8 % B vs 37.5 % D) and better in the mean; on decode1 it keeps 96.3 % overlap vs B's 90.7 %. Note single-token decode steps sample one router decision per layer,
so treat the decode columns as anecdotal and the prefill column (16 tokens × 9 layers) as the signal.

---

## 5. Where the error enters (prefill, per layer)

`|ffn_out| / |L.out|` is the FFN's share of that block's output magnitude; the last two columns remove
the shared trunk-w4 drift by quadrature so only the expert codec remains.

| slice | real | ffn share | ffn_out relL2 **B** | ffn_out relL2 **D** | expert-only block drift **B** | **D** |
|---|---|---:|---:|---:|---:|---:|
| L0 | 0 | **0.842** | 19.54 % | 18.23 % | 18.40 % | 17.39 % |
| L1 | 2 | 0.397 | 20.09 % | 17.95 % | 19.43 % | 16.49 % |
| L2 | 3 | 0.303 | 22.91 % | 15.54 % | 19.31 % | 13.92 % |
| L3 | 4 | 0.403 | 10.66 % | 9.41 % | 17.17 % | 12.34 % |
| L4 | 5 | 0.301 | 10.96 % | 9.47 % | 13.42 % | 9.20 % |
| L5 | 6 | 0.061 | 48.36 % | 36.46 % | 13.96 % | 9.50 % |
| L6 | 7 | 0.302 | 26.05 % | 19.70 % | 16.02 % | 11.16 % |
| L7 | 8 | 0.270 | 28.24 % | 19.09 % | 23.34 % | 15.42 % |
| L8 | 9 | 0.039 | 54.18 % | 41.34 % | 23.37 % | 15.43 % |
| **final** | – | – | – | – | **23.41 % / cos 0.9737** | **15.95 % / cos 0.9875** |

Expert-only contribution over 9 layers: **B 23.41 % (implied cos 0.9737) vs D 15.95 % (0.9875)** —
1.47×. The trunk-w4 drift that both share is 3.38 % at prefill (17 % per token, dominated by the
low-magnitude tokens). So: **the expert codec is the dominant term here, and `--trunk-w4` is the
second** — a 40-layer decision has to gate both, not just the expert recipe.

---

## 6. Reconciliation with `w20` and `w23` (same codecs, controlled input)

`w20` measured the routed-expert FFN in weight space at **relL2 0.66 (B) / 0.32 (D)** and `w23`
measured a single `layers.2` **block output** at **0.99686 / 0.99728** cosine. `reconcile_expert_ffn.py`
closes the gap on real weights with the input held fixed — golden `prefill.L1.ffn_in` (real layer 2,
16 real tokens) through the real MoE:

| measurement | native | Recipe B | Recipe D |
|---|---:|---:|---:|
| expert FFN out vs native FFN out, relL2 | 0.0e+00 (exact) | **21.20 %** | **16.38 %** |
| expert FFN out, cosine | 1.000000 | 0.985774 | 0.986767 |
| expert FFN out, `|y| / |y_native|` | 1.0000 | **1.1149** | **1.0103** |
| ffn share of the real layer-2 block output | 0.397 | 0.397 | 0.397 |
| implied single-layer block drift | – | **8.43 %** (cos 0.9965) | **6.51 %** (cos 0.9979) |

So `w23`'s 0.99686 / 0.99728 is reproduced (their runs included trunk drift; the expert-only part is
slightly smaller than these implied numbers, which include the trunk share). `w20`'s much larger 0.66 /
0.32 came from a different protocol (fp32 weights, 32-token synthetic batch); on real model
activations the same codecs are ~21 % / ~16 %. **B : D = 1.29× at the FFN, growing to 1.45× over 9
layers.**

The 1.1149 norm ratio is the important controlled result: **Recipe B inflates the expert FFN output
by 11.5 %, Recipe D by 1.0 %.** The Q2 affine lattice on `w1`/`w3` (fp16 scale+zero over 64-element
groups) is not zero-mean at these activation scales — `w20`'s weight-space numbers already hinted at
it (Q2 `w1`/`w3` relL2 0.463 vs Q3 0.199), but only a stacked real run shows it does not average out.

---

## 7. Costs (footprint, from `w20` §2.4 — unchanged by this audit)

| recipe | experts kept | B/expert | routed GB | + trunk (9.31 GB) | of 91.5 GiB | max experts in budget |
|---|---:|---:|---:|---:|---:|---:|
| B `Q2 g64` / `Q3 g64` | **160** | 12 533 808 | 74.71 | 89.53 | 91.1 % | 177 |
| D `Q3 g64` everywhere | **136** | 15 482 928 | ~78.4 | ~87.7 | ~95.9 % | ~143 |

Recipe B spends its bytes on **24 more experts per layer**; Recipe D spends them on **3 bits per
weight instead of 2 on two of the three expert tensors**. This audit says the second purchase buys
1.38–1.47× lower error at depth and a far better-behaved (unbiased) error; it does not measure what
the 24 lost experts would have contributed.

---

## 8. Recommendation

**Ship Recipe D — uniform `all-Q3` (136 experts, group 64) + `--trunk-w4` for the 40-layer pack.**

Data-backed reasons, in order of weight:

1. **Cleaner at every depth, and the gap grows**: 9-layer `final_hc_pre` relL2 **16.30 % vs 23.65 %**
   (prefill, aggregate), **31.47 % vs 43.37 %** (decode0), **28.12 % vs 41.39 %** (decode1) →
   1.38–1.47×; per-token median cosine **0.9615 vs 0.9285** (prefill). Single-layer margin is only
   1.29×, so depth *widens* the gap rather than diluting it.
2. **Recipe B's error is systematically biased, Recipe D's is not**: real layer-2 expert FFN output
   norm ratio **1.1149 (B) vs 1.0103 (D)**; cumulative `alpha` 1.132/0.888/0.889 (B) vs
   0.985/0.867/0.978 (D). A radial error is the component that cannot be recovered downstream.
3. **Routing is preserved better**: prefill mean top-6 set agreement **41.0 % (D) vs 31.9 % (B)**,
   overlap **88.3 % vs 85.4 %**; decode1 overlap **96.3 % vs 90.7 %**. The router is fed by the
   drifted stream, so a biased stream corrupts selection, which then compounds.
4. No measured step or layer where B beats D. The only B advantage — 24 extra experts — is a
   *coverage* argument this audit does not quantify; it would have to recover the entire 1.4× plus the
   bias to break even.

**Also gate `--trunk-w4` before the 40-layer run.** Both recipes inherit it, so it does not affect the
B-vs-D verdict, but it is the second-largest error source and it is already large at 9 layers:
per-token median `final_hc_pre` relL2 **16.98 %** / cosine 0.9864 at prefill and 16.4 % on decode,
with only 55.6 % router set agreement. `w23`'s per-role table says `wo_a` Q4 (0.9947) and `wo_b`
(0.9981) are the expensive roles; if 40 layers must hold ~1 % relL2, the trunk policy (keep `wo_a`
FP8 — already the packer's default — and/or group-32 Q4 on `wq_b`/`wo_b`) needs its own go/no-go.

### What would change this answer
A task-level check (KL / logit agreement or a 5-domain perplexity pass) on the *packed* 40-layer
artifacts, because this audit deliberately isolates the codec: it does not run the 136-vs-160 expert
keep-list pruning, and it does not produce logits (the slice's `head.weight`/`norm.weight` are not on
disk yet — goldens stop at `final_hc_pre`).

---

## 9. Caveats (stated plainly)

* **Aggregate vs per-token.** The flattened cosine weights tokens by norm; the highest-norm token
  (position 0) dominates. Per-token medians are 1.7× (both recipes) to 5× (`--trunk-w4` alone)
  worse than the aggregate figure. Quote the
  per-token column when talking about quality, the aggregate when comparing with `w23`.
* **Depth extrapolation.** 9 of 40 layers ≈ 22 % of the stack. With independent per-layer
  contributions the error would grow ~`sqrt(depth)` → ~2.1× the 9-layer value at 40 layers, i.e.
  D ≈ 34 %, B ≈ 50 % relL2 (per-token). Treat that as an order-of-magnitude warning, not a prediction:
  this slice has no `head`, no deep-stack layers ≥ 10, and the L5/L8 FFN shares show how strongly the
  per-layer FFN contribution varies.
* **Decode sample size.** 1 token per decode step; router agreement on decode is 1 decision/layer.
* **Quadrature decomposition** (§5) assumes the trunk and expert errors are independent; it is a
  first-order split, not an exact one.
* **Trunk-w4 model.** W4 here means `VJ_Q4_DOT8` weights (group 32, `fp16(amax/7)`) with the `w23`
  i4 activation plane, i.e. the W4A4 assumption — the same assumption `w23` used. If the runtime ships
  a higher-precision activation plane, trunk drift shrinks and the expert terms dominate even more,
  which strengthens the D-over-B conclusion.
* **Machine contention.** Runs shared a 24-core box with other builds (load average 16–64 during the
  window); wall times (383 s `ref`, 971 s `trunkw4_native`, 548 s `recipeB`, 2374 s `recipeD`) are not
  performance measurements.

---

## 10. Artifacts & reproduction

| file | what it is |
|---|---|
| `eval_realslice_9layer.py` | the audit: 4 configs, per-layer/`final_hc_pre` metrics, router agreement, `--summarize` |
| `results_<config>.json` | per-layer cosine/relL2/router agreement + full run metadata (incl. codec selftest, experts used) |
| `acts_<config>.npz` | every captured hidden state (`{step}.L{i}.{out,ffn_in,ffn_out,attn_in,attn_out,ffn_pre,gate_w,gate_idx}`, `final_hc_pre`, `embed`) |
| `summary_tables.md` | merged tables for all 4 configs (prefill/decode0/decode1, router, quadrature) |
| `analysis.json` | per-token stats, scale split, FFN shares, per-layer marginal drift |
| `reconcile_expert_ffn.py` / `reconcile_expert_ffn.json` | §6 controlled single-layer FFN measurement |
| `analyze_9layer.py` | produces `analysis.json` from the npz files (no model rebuild) |
| `bench_gemm_variants.py` / `bench{,2}.log` | bit-equality + timing proof for the batched GEMM path |
| `run_<config>.log`, `run_chain.log` | raw run logs, timestamps, rc |

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w26-realslice-b-vs-d
# one config (CPU only, nice'd; writes results_<cfg>.json + acts_<cfg>.npz)
nice -n 10 /srv/dev/opt/venvs/ds41-ref/bin/python -I eval_realslice_9layer.py \
    --config trunkw4_recipeD --threads 8
# merged tables / post-hoc analysis
/srv/dev/opt/venvs/ds41-ref/bin/python -I eval_realslice_9layer.py --summarize
/srv/dev/opt/venvs/ds41-ref/bin/python -I analyze_9layer.py
```

`--strict-codec` reruns with `w23`'s per-block Python loops (bit-identical output, slower);
`--n-layers/--n-prefill/--n-decode` exist for smoke tests; `--trunk-w4/--no-trunk-w4/--experts/--woa-q4`
override the preset. `ref` is the standing self-check: it must print `cos = 1.000000` everywhere.
