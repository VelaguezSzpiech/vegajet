# DS41-1214 Router + swiglu_limit delta: REPORT

Scope: `sqrtsoftplus` + `noaux_tc` Top-K router, optional Nucleus Top-p tail-skip, and the
`swiglu_limit` clamp helper. Base `vj_hc_mix` (mHC) is NOT touched.
Offline only: CPU parity plus `hipcc --offload-arch=gfx906` compile. No GPU, `/dev/kfd`,
`gpuq` or `rocm-smi` was used. **Nothing here has run on a GPU.**

Files: `MATH_SPEC.md`, `vj_router_sqrtsoftplus_topp.hip`, `vj_router_math.h` (shared
host/device math), `test_router_cpu.cpp`, `test_router_parity.py`, `parity_run.log` (full
run output), `parity_result.json`.

## 1. gfx906 audit (from the linked code object, `llvm-readobj --notes`)

| kernel (R experts/lane, K) | n_experts covered | VGPR | SGPR | LDS | scratch | spills | code B |
|---|---|---|---|---|---|---|---|
| r1k3 | <=64 | 20 | 42 | 0 | 0 | 0 | 6628 |
| r1k6 | <=64 | 34 | 54 | 0 | 0 | 0 | 15736 |
| r2k3 | <=128 (dspark 128x3) | 23 | 43 | 0 | 0 | 0 | 8052 |
| r2k6 | <=128 | 35 | 54 | 0 | 0 | 0 | 17700 |
| r3k3 | 129-192 (160, 192) | 26 | 44 | 0 | 0 | 0 | 9408 |
| r3k6 | 129-192 | 34 | 48 | 0 | 0 | 0 | 19428 |
| r4k3 | <=256 | 28 | 44 | 0 | 0 | 0 | 10624 |
| r4k6 | <=256 | 34 | 50 | 0 | 0 | 0 | 20984 |
| r5k3 | <=320 | 30 | 46 | 0 | 0 | 0 | 11896 |
| r5k6 | <=320 | 36 | 52 | 0 | 0 | 0 | 22732 |
| r6k3 | <=384 | 34 | 48 | 0 | 0 | 0 | 13008 |
| **r6k6** (backbone 384x6) | <=384 | **39** | 54 | 0 | 0 | 0 | **24036** |

* Targets met: 0 scratch, 0 LDS, <=40 VGPR (max 39), no spills.
* `r6k6` is 540 B under the 24576 B code-size gate in
  `vj-models-prep/ops/kernels/hsaco_gates.txt` (that file exists; I did not re-read its
  rules, so the gate values are as the audit script encodes them). Expect that gate to
  trip on any growth of the 384-expert path.
* Occupancy reported by the compiler: 10 waves/SIMD (r1k3) down to 6 (r6k6).
* `vj_swiglu_apply` compiled separately in a throwaway kernel: 10 VGPR, 0 scratch, 0 LDS.
  It is a header helper only; **it is not wired into `vj_moe_dot8.hip`** (no live-tree edits).
* Reproduce: `hipcc --offload-arch=gfx906 -O3 --genco --no-gpu-bundle-output vj_router_sqrtsoftplus_topp.hip -o dev.hsaco`
  then `python3 -I test_router_parity.py`. The audit section reads `dev.hsaco`.

## 2. CPU parity

Ground truth is a **float64 numpy transcription of `Gate.forward` (model.py:813-828) and
`Expert.forward` (843-850)**, not an import of `model.py`: `torch` is not installed on this
box, so the torch cross-check is **SKIPPED**. The transcription's softplus branch is
spot-checked in `MATH_SPEC.md` s1.2, but the authoritative `F.softplus`/`topk` comparison
is still open (see s5).

The C++ side compiles the exact header the kernel uses and walks the kernel's control flow
with the 64 lanes serial. It validates the arithmetic and selection rule; it does **not**
validate the shuffle/register codegen of the real kernel.

| case | experts | k | ids equal | relL2 | max abs |
|---|---|---|---|---|---|
| ds41_backbone | 384 | 6 | 1.000 | 7.1e-8 | 6.0e-8 |
| ds41_backbone (f32 ref) | 384 | 6 | 1.000 | 1.8e-8 | 6.0e-8 |
| ds41_mtp | 128 | 3 | 1.000 | 6.2e-8 | 1.2e-7 |
| pad160 | 160 | 3 / 6 | 1.000 | 6.5e-8 / 6.9e-8 | 1.2e-7 / 6.0e-8 |
| 192x6 | 192 | 6 | 1.000 | 7.2e-8 | 6.0e-8 |
| 320x6 (R5) | 320 | 6 | 1.000 | 7.4e-8 | 6.0e-8 |
| gate_temp 0.7 | 384 | 6 | 1.000 | 7.3e-8 | 8.9e-8 |
| extreme logits | 384 | 6 | 1.000 | 6.3e-8 | 6.0e-8 |
| all-equal ties | 384 | 6 | 1.000 | 6.0e-8 | 1.5e-8 |

All `< 1e-5` relL2 and id-exact. The weights are float32-vs-float64 so they are *not*
bit-identical (max abs about 1e-7, i.e. float32 rounding); ids are exact. "Bit-exact"
holds for ids only. Ties resolve to the lowest expert index (documented in the spec; torch's
tie order is not guaranteed, so this can differ from torch only on exact ties).

## 3. Nucleus Top-p: bug found and fixed, and what the simulation says

**Bug (fixed this session):** the prior version of the cut compared the cumulative sum of
*already route_scale-scaled* weights (sum = 1.5) against `top_p=0.92`. It crossed after one
expert, so `k_eff` was always clamped to `min_k=4` (33% "savings", about 0.7 relL2 error) at
every logit scale. The parity suite did not catch it because the Python reference
shared the same flaw and the selftest only checked `4 <= k_eff <= 6`. Fix: cut at
`cum >= top_p * total_kept_mass` in `vj_router_math.h`, `test_router_parity.py` and
`MATH_SPEC.md` s5. New selftests pin it: flat 6 weights must give `k_eff = 6`; a graded
case must give `k_eff = 5`.

**Result after the fix:** Top-p is not in the reference model (zero grep hits); it is an
approximation and is **off by default** (`top_p_threshold <= 0`).

* `sqrtsoftplus` scores are flat, so at `p=0.92, min_k=4` the cut almost never fires:
  iid Gaussian logits (sd 1/4/12) give `k_eff = 6.000` and 0% savings; only 3 hot experts
  at +24 logit boost give 5.3% slot savings (p95 mock error 0.215).
* At `p=0.80` it cuts to 5 on peaked routers (16.7% slot savings) and to 4 only with
  several strongly boosted experts (up to 33%), at a mock relL2 of roughly 0.27-0.39
  median. That is a large per-token error for the mock.
* No real gate logits are available offline, so these numbers depend on the assumed logit
  distributions. **Do not enable Top-p on a real run without measuring `k_eff` on real
  gate logits and end-to-end quality.**

## 4. Integration notes (vj-models-prep / Genesis v2)

* Launcher: `vj_router_launch(logits, bias, top_ids, top_w, k_eff_out, n_tokens, n_experts,
  top_k, slot_stride, gate_temp, route_scale, top_p_threshold, min_k, renorm_after_top_p,
  stream)`. Returns -1 on bad shape, -2 if the (R,K) pair is not instantiated. K in {3,6}
  by default; `-DVJ_ROUTER_EXTRA_K` adds {1,2,4,5}; K up to 8 needs a new instantiation line.
* Inputs: fp32 gate logits `[n_tokens, n_experts]` (the gate GEMV is not part of this kernel)
  and the fp32 `noaux_tc` bias. The kernel applies `/ gate_temp` itself.
* Map config: `routed_scaling_factor -> route_scale` (1.5), `num_experts_per_tok -> top_k`,
  `swiglu_limit` (10.0). Note `model.py` ModelArgs defaults are `route_scale=1.0`,
  `swiglu_limit=0.0`, so they must be taken from config, not defaults.
* Outputs: `top_ids`/`top_w` padded to `slot_stride`, inactive slots `id=-1, w=0`;
  `k_eff_out` is the number to loop over.
* Not covered: image-span `bias_vl` (vision tokens use a second bias, model.py:821-822);
  the kernel takes one bias per launch, so a caller would have to pre-select it per token
  or split the launch. `norm_topk_prob=false` / `top_k=1` skip the renorm in the reference;
  the kernel always renormalises, which is correct only for DS41's `norm_topk_prob=true,
  top_k>1`.
* SwiGLU: replace the four `gu.x / (1.0f + __expf(-gu.x)) * gu.y` sites in
  `vj_moe_dot8.hip` with `vj_swiglu_apply(gu.x, gu.y, swiglu_limit)` (gate clamped from
  above only, up clamped both sides; `limit <= 0` = old behaviour). The line numbers in the
  `.hip` comment were taken from an earlier read of that file and were not re-verified.
* `rms_norm_eps = 1e-20` is a legitimate fp32 value but flushes to 0 in fp16; accumulate
  `mean(x^2)` in fp32 (`vj_rmsnorm_inv` does; see MATH_SPEC s6).

## 5. Open items

1. Run the torch cross-check on a host with `torch` (check #2 is skipped here).
2. GPU run to validate the shuffle argmax codegen and timing: not done, out of scope for this
   offline task.
3. Top-p behaviour on real gate logits.
