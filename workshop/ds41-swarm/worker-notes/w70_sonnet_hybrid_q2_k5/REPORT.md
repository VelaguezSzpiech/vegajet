# W70 Sonnet — Recipe D byte-reduction audit for Raw M=1 (offline)

Scope: CPU/compilers/python only. No GPU, no `gpuq`, no `/dev/kfd`; `repo/` was only read (patch dry-run only).
Baseline = promoted defaults at `adbe687` (`golden-v67-raw`): 11.00 ms/tok = 90.92 tok/s (HANDOFF §1).

## Bottom line

1. **The 105–115 tok/s target is not reachable by byte reduction on Recipe D, at any quality ≥ 95%.** Every lever you listed
   adds up to ≈ −0.3 … −0.9 ms of the −1.5 … −2.3 ms needed (see §5). The best clean config reaches ≈ 93–95 tok/s.
2. **`VJ_DS41_HYBRID_Q2_LAYERS` does NOT stay on the Raw SOL kernels.** It still plans and lowers (same launch count),
   but each hybrid layer's gate/up leaves `vj_ds41_raw_gu` for `vj_ds41_k7_q2` (W2A4, non-raw). §1.
3. **`VEGAJET_DS41_MAX_EXPERTS=5` does keep the full fused Raw/SOL chain** (verified at plan level, all 40 layers). §2.
4. **Router Q8 is a no-op on DS4.1; the router is already BF16 (55.7 MB/card, not 131 MB).** HC BF16 saves 78.6 MB/card
   but is lossy and was measured speed-neutral. §3.
5. **Nothing here has a measured quality number.** The repo records zero-LUT Q2 as "gibberish" and the offline scorer cannot
   consume the existing w63 logs. Quality must be measured live before any Q2 layer is used. §4.

## 1. `VJ_DS41_HYBRID_Q2_LAYERS` in Raw M=1 SOL V2 — falls back (GU only)

Evidence (`core/vm_lower_ds41.cpp`, line numbers of `adbe687`):

* `:2541` `hybrid_q2 = k7_layer && !q2_moe && ds41_hybrid_q2_layer(S, li)`
* `:2551` `raw = T.raw_650 && … && !hybrid_q2 && !q2_moe …` → hybrid layers lose `raw_650`
* `:2552-2554` `v2/v3/ultra` also forced off for hybrid; `:2574` tag becomes `kTagK7Q2`
* `core/vm_ds41_dispatch.cpp:2225` `pack_k7_q2` → `vj_ds41_k7_q2` in `vj_ds41_k7_q2.hsaco`, grid `7×24`, 512 thr.
  The `raw_gu` symbol/object (`vj_ds41_raw_k7.hsaco`, `:2103`) is only chosen when the GU carries `raw_650`.
* `ops/kernels/vj_ds41_k7_q2.hip` header: activations are **Sub4 (packed int4)** + sdot8 — i.e. W2A4. That is the
  precision loss on top of Q2 weights; `raw_gu` is Q8-activation.

What does *not* break (offline `core/` lowering of the real 1214 headers, `results/plan_matrix.txt`):

| config | plan launches | k7 GU kernels | fused `hc_boundary`+router_super+sol_mega | k7_down |
|---|---:|---|---|---|
| promoted defaults | 383 | 40 × `raw_gu` | 40/40 | 40 × baseline 59-tile |
| `HYBRID=4-35` | 383 | 8 × `raw_gu` + **32 × `k7_q2`** | 40/40 | unchanged |
| `HYBRID=0-39` | 383 | **40 × `k7_q2`**, 0 × `raw_gu` | 40/40 | unchanged |
| `HYBRID=auto13` | 383 | 27 × `raw_gu` + 13 × `k7_q2` | 40/40 | unchanged |

So the loss is: the MoE GU of those layers runs a non-raw W2A4 kernel; attention/HC/router/AR stay on SOL. Launch count is
not the issue. (`279` is the post-engine-fold count; it is not reproducible from lowering alone, but no MoE lever changes
the 80 k7 launches, and the engine folds I traced are keyed on attention/indexer launches, not `k7_gu`.)

**Minimal patch** — `patches/0001-ds41-hybrid-q2-a8-raw-alias.patch` (10 added lines, `core/vm_lower_ds41.cpp`, applies cleanly
with `patch -p1 --dry-run`). Opt-in `VJ_DS41_HYBRID_Q2_A8=1`: when `raw_650` is armed, the hybrid list is moved onto the existing
Q8-activation `q2_moe` path (same load-time Q3→Q2 transcode, fused-Q single GU launch, baseline Q3 `k7_down`, 2 launches/layer).
Verified offline against a staged build: with `A8=1`, `HYBRID=4-35` → 32 `q2_moe` GU, 0 `k7_q2`, 383 launches, 40/40 fused chain;
with `VEGAJET_DS41_VERIFY=6` the patch is inert (raw_650=0, `k7_q2` ×13 as before). Equivalent **without any patch**:
`VJ_DS41_Q2_MOE_LAYERS=<list>` (identical plan, see matrix row).

Honest limits of the patch: `q2_moe` GU is `vj_ds41_k7_gu_q2` (K7-V2 schedule), **not a raw-burst Q2 kernel**; a true
`raw_gu`-class Q2 kernel (burst loads + `stage_gu`) needs new HIP + a GPU bit-exactness run, which this offline task cannot do.
The repo's own Card-0 bench of the Q2 kernels gives 1.07–1.15× (434/308/244 GB/s) versus the V2 Q3 kernel; `raw_gu` is already
faster than the V2-class GU (indicative only, different builds: 43.0 µs/call in `tag_mri_v58` vs 49.2 µs for `k7_gu_fused` in `S2Q`), so the net vs `raw_gu` may be ≈ 0 or negative.

## 2. `VEGAJET_DS41_MAX_EXPERTS=5` in full fused Raw M=1 — works

* `vm_lower_ds41.cpp:2463` `max_experts_ok = … || T.router_super` (set by `raw_mega`): the cap no longer breaks the fold
  (the old `399→479` regression in HANDOFF is fixed in this tree).
* Probe: `MAX_EXPERTS=5` → 383 launches (= baseline), `hc_boundary_fused` 40/40 with `raw_mega`+`sol_mega`, `max_experts=5` attr on all 40.
* `pack_router_super` (`vm_ds41_dispatch.cpp:2005`) writes the cap into the 64-byte Args; `vj_ds41_router_super.hip` emits
  `id=-1 / w=0` for rank ≥ cap and renormalises over the kept `cap` experts. `raw_gu` returns early on `eid<0` (no weight reads);
  `k7_down` skips inactive slots.
* Bytes: routed expert = 1.7203 MB × 3 matrices per rank = 5.1610 MB. Top-6 × 40L = **1238.63 MB/card**; k=5 saves **206.44 MB/card**
  (k=4: 412.88 MB).
* Time: the slot-ordering/dead-WG launch cost remains; GU is ~551 GB/s effective, down ~323 GB/s (AR-overlapped).
  **−0.25 ms (GU only) … −0.46 ms (GU + down); point −0.35 ms** → 10.65 ms ≈ **93.9 tok/s** (range 93.0–94.9). Needs a live run to confirm.
* Quality: **unmeasured**. Repo evidence only for k=4 ("coherent") and k=3 (degraded facts).

## 3. Router and HC bytes actually read per card

From `pack.json` (Recipe D, `$MNT/ai-active/.../recipe-d`) and kernel source:

| tensor | stored | per layer | ×40 per token per card | note |
|---|---|---:|---:|---|
| `ffn.gate.weight` (router) | **BF16 136×5120**, replicated | 1 392 640 B | **55.71 MB** | `router_super` already reads BF16 (`row stride 10240 B`). F32 would be 111.4 MB; 131.07 MB = 160 rows × F32, not this pack |
| router as `VJ_Q8_DP4A` (hypothetical) | — | 739 840 B | 29.59 MB | saves 26.11 MB = 0.04–0.06 ms |
| `hc_attn_fn`+`hc_ffn_fn` | F32 24×20480 ×2, replicated | 3 932 160 B | **157.29 MB** | BF16 → 78.64 MB (saves 75.0 MiB) |

* **`VEGAJET_ROUTER_Q8=1` is Ling-only**: it needs `LingFfnPre` in the plan and `is_kda_mla_family` (`hc_streams <= 1`); DS4.1 has
  `hc_streams=4` and no `LingFfnPre`, so it does nothing here (`vm_engine.cpp:1860`). Even if wired, it would change top-k selection
  (router must stay lossless), for ≤ 0.06 ms.
* **`VJ_DS41_HC_FN_BF16=1`**: −78.64 MB/card = 0.11–0.18 ms in the byte model, but w66 live = 87.40 tok/s ("speed neutral"), and it is **not lossless**
  (oracle: raw normalised projection relL2 0.0017/0.0017 fails the 0.001 bar; final HC pre/post/comb relL2 ≤ 1.3e-4 passes).
  Requires TP3 + SOL V2 + standard fused WO-B mega. Expected gain 0 … −0.14 ms. Not recommended without a live A/B.

## 4. Quality: what is and is not known

* Q3→Q2 transcode (`quant_repacker.cpp:1812`) re-quantises 8 affine levels → 4 per 64-weight group (the source is already FP4→Q3).
  Per-tensor output cosine over all 40 layers: w1 0.9447–0.9624, w3 0.9470–0.9648, mean ≈ 0.955 (≈ 30% relL2 per matrix).
  WHT-32 variants are **worse** (0.894 sym, 0.913 asym) — Q2_WHT32_REPORT. Only 2/40 layers reach mean cos ≥ 0.960.
* `PROVEN_MOVES_AND_DEAD_ENDS.md`: non-FWHT Q2 via `HYBRID_Q2_LAYERS`/`Q2_MOE_LAYERS` "produced gibberish". The hybrid kernel is
  additionally W2A4; `q2_moe` (W2A8) is better in principle but has no recorded clean eval.
* The user-suggested lists `4-35` / `0-39` include the worst layers by the sensitivity table (e.g. 4, 7, 9, 23, 32, 34 have min(w1,w3) cos < 0.95).
  If Q2 is tried at all, use the cleanest-N order (`auto13` = 39,10,15,38,6,31,11,37,19,13,20,3,1), never `4-35`.
* Offline scoring is not possible: `ds41_quality_eval.py` on `w63_qeval/{base,turbo_k4_t125,turbo_k3_t150}` returns "baseline invalid: empty output"
  for all six prompts (log format), and the logged baseline text itself loops ("60 * 2.5 = …"). So **no ≥95% number exists for any config here**;
  `live_validation_TEMPLATE.sh` lists the order to measure them (not executed).

## 5. Exact MB/card and ms/token (per card, per token; TP=3; `results/byte_budget.txt`)

ms = MB ÷ effective bandwidth. Bounds: 715 GB/s (empirical HBM2 ceiling) / 550 GB/s (measured `raw_gu`: 1002 MB in 1.82 ms) / 430 GB/s (`raw_gu`
rate if MoE-bound kernels degrade). "Kernel-adjusted" applies the repo's measured 1.07–1.15× to the Q2 GU time (1.82 ms × layer share).

| lever | MB/card saved | ms @715 | ms @550 | ms @430 | kernel-adjusted / measured | status |
|---|---:|---:|---:|---:|---|---|
| `MAX_EXPERTS=5` | **206.44** | 0.29 | 0.38 | 0.48 | −0.25 … −0.46 (GU vs GU+down) | plan-verified, quality unmeasured |
| `MAX_EXPERTS=4` (out of scope) | 412.88 | 0.58 | 0.75 | 0.96 | — | repo: coherent, not ≥95%-verified |
| Q2 w1/w3 auto13, k=5 | 63.90 | 0.09 | 0.12 | 0.15 | −0.04 … −0.08 | quality dead-end per repo |
| Q2 w1/w3 auto22, k=6 | 129.76 | 0.18 | 0.24 | 0.30 | −0.07 … −0.13 | " |
| Q2 w1/w3 layers 4-35, k=6 | 188.74 | 0.26 | 0.34 | 0.44 | −0.10 … −0.19 | worst layers included |
| Q2 w1/w3 layers 0-39, k=6 | 235.93 | 0.33 | 0.43 | 0.55 | −0.12 … −0.24 | " |
| `HC_FN_BF16` | 78.64 | 0.11 | 0.14 | 0.18 | 0 (w66 measured neutral) | lossy |
| Router Q8 | 26.11 | 0.04 | 0.05 | 0.06 | n/a — no-op on DS4.1 | not wired |

Stacked projections from 11.00 ms (90.9 tok/s):

| config | MB/card | ms/tok | tok/s |
|---|---:|---:|---:|
| A: `MAX_EXPERTS=5` (**recommended**) | −206 | 10.54–10.75 (pt 10.65) | 93.0–94.9 (pt 93.9) |
| A + HC BF16 | −285 | ≈ 10.5–10.65 | ≈ 93.9–95 |
| A + Q2 auto13 (W2A8) | −270 | ≈ 10.5–10.7 | ≈ 93.5–95.5 |
| ideal-bandwidth ceiling: k=4 + Q2 40L + HC BF16 + Q8 router (all quality-risky) | −675 | ≈ 9.8–10.1 | ≈ 99–102 |

Needed for 105 tok/s: −1.48 ms; for 115 tok/s: −2.30 ms. Even the quality-violating ideal row misses 105. The repo's MRI shows ~4.97 ms of the
13.1 ms live GPU wall is AQL/fence/BAR0 gap, not bytes; that, not weight bytes, is where 105+ has to come from.

## 6. Deliverables

* `env/common.sh` (explicit promoted spine), `env/A_k5.sh` (recommended), `env/B_k5_hcbf16.sh`, `env/C_k5_q2a8_auto13.sh` (experimental), `env/X_do_not_use.md`
* `patches/0001-ds41-hybrid-q2-a8-raw-alias.patch` (+ `src_patched/vm_lower_ds41.cpp`, the staged copy it was generated from and tested with)
* `tools/plan_count.cpp`, `run_plan_matrix.sh` → `results/plan_matrix.txt` (offline lowering of the real 1214 headers, 11 configs)
* `tools/byte_budget.py` → `results/byte_budget.txt` (exact byte/ms math from `pack.json`)
* `live_validation_TEMPLATE.sh` — coordinator-only template for the live A/B + `ds41_quality_eval.py`; **not executed**.

Not verified here: any GPU speed, any quality score, numerical parity of the Q2 kernels, the 279 post-fold launch count.
