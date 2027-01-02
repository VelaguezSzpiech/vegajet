# MATH_SPEC — DeepSeek-V4.1-Flash-1214 Router + SwiGLU clamp

Source of truth (read-only):

- `$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/model.py`
- `$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/config.json`

Every equation below is quoted verbatim from that file with its line number. Where this
document adds something the reference does **not** contain, it is marked
**[DELTA — NOT IN REFERENCE]**.

---

## 0. Config keys that drive the router (verbatim, `config.json`)

```json
"n_routed_experts": 384,
"n_shared_experts": 1,
"n_activated_experts": 6,
"score_func": "sqrtsoftplus",
"route_scale": 1.5,
"swiglu_limit": 10.0,
"norm_eps": 1e-20,
"dspark_n_routed_experts": 128,
"dspark_n_activated_experts": 3,
```

Three naming corrections against the task brief, all confirmed by the source:

| brief says | reference actually says | evidence |
|---|---|---|
| `scoring_func` | `score_func` | `model.py:66`, `config.json` |
| `routed_scaling_factor` | `route_scale` | `model.py:69`, `config.json` |
| `rms_norm_eps` | `norm_eps` | `model.py:75`, `config.json` |

Two keys in the brief do **not exist** anywhere in the reference:

| brief says | status |
|---|---|
| `topk_method: "noaux_tc"` | No such key. `noaux_tc` behaviour is **hardcoded** in `Gate.forward` (`model.py:824-825`), not selected by a flag. |
| `norm_topk_prob: true` | Not in `config.json`. Comes from the dataclass default `norm_topk_prob: bool = True` (`model.py:68`), so the renormalisation in `model.py:826-827` is active. |
| `top_p_threshold = 0.92`, `min_k = 4` | **Not in the reference at all.** See §5. |

`gate_temp` is also not in `config.json`; it takes the dataclass default `1.0`
(`model.py:67`). The kernel keeps it as a runtime parameter so the divide is never
silently dropped.

### Which layer gets which router shape

`model.py:142-149`:

```python
def get_moe_config(self, layer_id: int) -> tuple[int, int]:
    """Return the routed/activated expert counts for a given layer."""
    if layer_id < self.n_layers:
        return self.n_routed_experts, self.n_activated_experts
    return (
        self.dspark_n_routed_experts or self.n_routed_experts,
        self.dspark_n_activated_experts or self.n_activated_experts,
    )
```

So one checkpoint contains two router shapes, which is why the kernel must stay
model-agnostic:

| layers | `n_experts` | `top_k` |
|---|---|---|
| backbone `0..39` | 384 | 6 |
| dspark / MTP `40..42` | 128 | 3 |

---

## 1. `sqrtsoftplus` scoring

`model.py:813-819` (inside `Gate.forward`):

```python
scores = linear(x.float(), self.weight.float()) / self.gate_temp
if self.score_func == "softmax":
    scores = scores.softmax(dim=-1)
elif self.score_func == "sigmoid":
    scores = scores.sigmoid()
else:
    scores = F.softplus(scores).sqrt()
```

With `score_func == "sqrtsoftplus"` the else-branch applies:

```
z_e        = (x · W_e) / gate_temp                  # float32, e in [0, n_experts)
sigma_e    = sqrt( softplus(z_e) )                  # "sqrtsoftplus"
softplus(z) = log(1 + exp(z))
```

Three properties that matter for bit-exactness:

1. **Both `x` and `W` are cast to float32 first** (`x.float()`, `self.weight.float()`).
   The router must run in fp32 regardless of the activation dtype.
2. **`softplus` is PyTorch's thresholded form.** `F.softplus(a)` defaults to
   `beta=1, threshold=20` and is computed as
   `(a * beta) > threshold ? a : log1p(exp(a * beta)) / beta`, i.e.

   ```
   softplus(z) = (z > 20) ? z : log1p(exp(z))
   ```

   The `z > 20` shortcut is **not** an approximation to drop: `exp(20) = 4.85e8` and
   `exp(z)` overflows float32 at `z > 88.7`, so omitting the branch turns large-logit
   experts into `inf`. Omitting `log1p` in favour of `log(1 + exp(z))` is worse than it
   looks — for `z = -17`, `exp(z) = 4.1e-8` and `1 + 4.1e-8` rounds to exactly `1.0` in
   float32, so the score collapses to `0` and the expert's routing weight is annihilated.
   `log1p` is mandatory.
3. **`sqrt` after `softplus`**, hence every score is `>= 0` and strictly `> 0` in exact
   arithmetic. Since `softplus(z) > 0` for all finite `z`, `sigma_e > 0` — this is what
   makes the renormalisation denominator in §3 safely non-zero.

`gate_temp` divides **before** `softplus`, so a non-unit temperature changes the ranking
non-linearly. Do not fold it into the output scale.

---

## 2. `noaux_tc` selection bias

`model.py:820-825`:

```python
bias = self.bias
if image_mask is not None and self.bias_vl is not None:
    bias = torch.where(image_mask.unsqueeze(-1), self.bias_vl, bias)
# the bias picks experts but does not scale them: weights come from the raw scores
indices = (scores + bias).topk(self.topk, dim=-1)[1]
```

The selection key and the weight are **different tensors**:

```
key_e      = sigma_e + b_e                     # selection key  (topk input)
idx        = topk_topK(key)                    # indices only
weight_j   = sigma_{idx_j}                     # UNBIASED score
```

where `b_e` is the per-expert fp32 correction bias. This is the whole of `noaux_tc`:
the bias is an auxiliary, training-only correction that steers *which* experts are
picked and never enters the value that scales the expert output. Adding the bias into
the weight — the single most common porting mistake — changes the gate by up to the
bias magnitude on every token.

Checkpoint wiring (`convert.py:115`), so the loader lands it on the right parameter:

```python
name = name.replace("e_score_correction_bias", "bias")
```

i.e. the HF tensor `...mlp.gate.e_score_correction_bias` becomes `...ffn.gate.bias`
(float32, shape `[n_experts]`). There is a second bias, `bias_vl`
(`model.py:809`, "training `noaux_tc_for_vl`"), selected per-token by `image_mask`:

```
b_e = image_mask[token] ? bias_vl_e : bias_e
```

It only exists when `vision_n_layers > 0` — true here (32 vision layers), so a
vision-capable deployment must pass both vectors and the per-token mask. `Gate.forward`
is called with `image_mask=None` from `MoE.forward` when the caller has no mask
(`model.py:891`), so text-only paths use `bias` only.

**Tie-breaking.** `torch.topk` on equal keys returns indices in an unspecified but
deterministic per-backend order. This kernel breaks ties toward the **lower expert
index** (see `vj_router_math.h`), which is the reproducible choice. Ties require exactly
equal fp32 `sigma_e + b_e`, i.e. measure-zero for continuous logits, but they do occur
in synthetic/degenerate inputs (all-zero logits, duplicated experts) and in tests.

---

## 3. `norm_topk_prob` renormalisation and `route_scale`

`model.py:826-828`:

```python
weights = scores.gather(1, indices)
if self.norm_topk_prob and self.topk > 1:
    weights /= weights.sum(dim=-1, keepdim=True) + 1e-20  # not norm_eps, matches training
weights *= self.route_scale
```

Full sequence:

```
weight_j  = sigma_{idx_j}                                    # §2, unbiased
weight_j /= ( sum_{i<K} weight_i + 1e-20 )                   # K = top_k > 1
weight_j *= route_scale                                      # 1.5
```

Four exactness notes:

1. The guard is the literal **`1e-20`**, and the comment says so explicitly: *"not
   norm_eps, matches training"*. It is numerically the same value as `norm_eps`
   (`1e-20`) in this checkpoint but it is a **different constant by intent** — a
   reimplementation must not "unify" the two, because a future checkpoint can move
   `norm_eps` without moving this one.
2. The divide happens **before** the multiply by `route_scale`, and the sum is taken
   **before** scaling. `w/(s+1e-20)*1.5` and `w*1.5/(1.5*s+1e-20)` differ in the last
   few ulp; only the first is the reference.
3. Because `sigma_e > 0`, the sum can never be zero, so `+1e-20` is purely a denormal
   guard and never changes a normal-range result.
4. `route_scale = 1.5` is applied **after** renormalisation, so the emitted weights sum
   to `1.5`, not `1.0`. Downstream must not renormalise again.

Post-conditions: `sum_j weight_j ≈ route_scale` and `weight_j > 0`.

---

## 4. `swiglu_limit = 10.0` FFN clamp

`model.py:832-852`, verbatim:

```python
class Expert(nn.Module):
    """One SwiGLU FFN. The clamps come straight from training, where they keep fp8/fp4
    activations in range: the up branch is clamped on both sides, the gate branch only from above."""

    def __init__(self, dim: int, inter_dim: int, dtype=None, swiglu_limit=0.0):
        ...
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))
```

Exact sequence, with `L = swiglu_limit = 10.0` (`L > 0` gate active):

```
gate = w1(x).float()                       # fp32 promote, BEFORE clamp
up   = w3(x).float()
gate = min(gate, +L)                       # upper clamp only — no lower bound
up   = min(max(up, -L), +L)                # symmetric clamp
y    = silu(gate) * up                     # silu(v) = v * sigmoid(v) = v / (1 + exp(-v))
y    = weight_j * y                        # if weights is not None
out  = w2( y.to(dtype) )                   # demote back before the down projection
```

Critical details:

1. **Asymmetric clamps.** The gate branch is clamped from above only; the up branch on
   both sides. A symmetric clamp on `gate` is wrong for all negative pre-activations
   below `-10` — that is the entire lower tail, so the error is large and one-sided.
2. **Clamp before `silu`**, on the pre-activation. `silu(clamp(gate))`, not
   `clamp(silu(gate))`. `silu` is not clamp-symmetric (its minimum is `-0.2785` at
   `v = -1.278`), so the two orders disagree for every `|gate| > 1.278`.
3. **`L == 0` disables both clamps** (`if self.swiglu_limit > 0`). The helper must
   reproduce that off-switch, not clamp to zero. The same applies to the shared expert
   (`model.py:889`) and to every routed expert (`model.py:881`), so the clamp is
   applied in **both** the routed and shared FFN paths.
4. **`silu` reference form is `F.silu(x) = x * torch.sigmoid(x)`**. Computed as
   `x / (1 + exp(-x))` it matches to well within the 1e-5 tolerance; the existing
   `vj_moe_dot8.hip` uses exactly `gu.x / (1.0f + __expf(-gu.x))`, which the helper
   mirrors for the fast path.
5. **fp32 promote/demote boundary.** `w1`/`w3` outputs are promoted to fp32 before the
   clamp and the `silu*up` product, then demoted to the activation dtype for `w2`. A
   kernel that clamps in fp16/bf16 still measures 10.0 exactly (10.0 is representable in
   both) but the product `silu(gate)*up` must be formed in fp32.

---

## 5. Nucleus Top-p tail-skip **[DELTA — NOT IN REFERENCE]**

**This rule is not in `model.py`, `config.json` or `kernel.py`.** Verified by
`grep -rn "top_p|nucleus|min_k|p_cum"` over all three: zero hits. The reference always
runs exactly `top_k` experts per token. Top-p tail-skipping is an *inference-time
approximation* that trades output fidelity for fewer expert FFN invocations, nothing
more. In this build it is **off by default (`top_p_threshold <= 0`) and any run that
enables it is outside bit-parity by construction.**

The implemented rule, stated once so it is auditable:

```
1.  Run §1-§3 unchanged  ->  K weights, all > 0, sum = route_scale
2.  Sort the K pairs by weight DESCENDING (not by selection key — the key carries the
    bias and can be ordered differently from the unbiased weight)
3.  cum_j = sum_{i<=j} w_i ;  total = sum_{i<K} w_i   (= route_scale when norm_topk_prob)
    k_eff = min{ j : cum_j >= top_p_threshold * total },   clamped up to min_k
    (relative to total: w is already multiplied by route_scale, 1.5 for DS41, so an
     absolute compare against 0.92 would fire after one expert)
    if no j satisfies it:  k_eff = K
4.  Emit slots [0, k_eff):  ids = the kept experts,  w = kept weights
    Emit slots [k_eff, K):  id = -1, w = 0.0f                  (inactive tail)
5.  if renorm_after_top_p (default true):
        w_i *= route_scale / (sum_{kept} w + 1e-20)
    else: keep step-1 weights (mass below top_p is discarded)
```

Why step 4 zero-fills instead of shrinking the array: the downstream
`vj_moe_dot8.hip` slot loop is a compile-time 8-wide unroll
(`if (m >= M || slot >= 8u) return;`). Writing `id = -1, w = 0` there needs one added
predicate and no ABI change. Actual time is saved when the host or kernel reads
`k_eff[token]` and skips those slots — zero-weight slots contribute nothing to the sum
either way, so the *numerics* are identical with or without the skip; only the *work*
differs.

Why step 2 sorts by weight and not by the selection key: `w_j = sigma_{idx_j}` is the
unbiased score, while the key is `sigma + b`. Two experts can be adjacent in key order
yet inverted in weight order, so sorting by key would truncate the wrong end. This is
the subtle bug the reference's split key/weight design (§2) makes easy to write.

Why the renorm in step 5 is on by default: without it, dropping the tail silently
shrinks the routed contribution by up to `1 - top_p_threshold` (8% at 0.92), which
shows up as a systematic magnitude error across every MoE layer, not as noise. With it,
the *scale* is preserved and only the *shape* of the mixture changes.

---

## 6. `norm_eps = 1e-20` / RMSNorm stability

`model.py:281-291`:

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(dtype)
```

```
rms_inv = rsqrt( mean(x^2) + 1e-20 )
y       = weight * (x * rms_inv)
```

Stability analysis, because `1e-20` is unusually small (`1e-6` is the common choice):

| concern | finding |
|---|---|
| fp32 representable? | Yes. `1e-20` is a **normal** fp32 (`FLT_MIN = 1.18e-38`). No flush risk. |
| fp16/bf16 representable? | **No.** `bf16` min normal is `1.18e-38` but its precision is 8 bits, `1e-20` rounds to `1.0e-20` fine; `fp16` min *normal* is `6.1e-5` so `1e-20` flushes to **0**. An fp16 accumulation of `mean(x^2) + eps` therefore loses the guard entirely and, on an all-zero row, yields `rsqrt(0) = +inf`, then `0 * inf = NaN`. This is why `model.py` promotes to fp32 first — the kernel must accumulate `mean(x^2)` and hold `eps` in fp32 too. |
| all-zero row | `rsqrt(1e-20) = 1e10`; `x = 0` so `y = 0`. Finite, no NaN. Safe. |
| tiny row, `mean(x^2) = 1e-22` | `1e-22 + 1e-20 = 1.01e-20` -> `rms_inv = 9.95e9` instead of the exact `1e11`. eps dominates below `rms ≈ 1e-10`, i.e. the guard is *load-bearing* for sub-1e-10 activations, exactly as intended. |
| `rsqrt` vs `1/sqrt` | `rsqrtf` is a hardware approximation (~2 ulp on gfx906 when not `-ffast-math`-collapsed). Keep the fp32 reciprocal square root, do not implement as `1.f/sqrtf(v)` + fast-math, and do not factor it out across the `weight` multiply. |
| overflow | `mean(x^2)` overflows fp32 only if `|x| > 1.8e19`; irrelevant for normalized activations. |

Kernel rule: `eps` is a runtime parameter, applied as `rsqrt(mean + eps)` in **fp32**,
with `mean` accumulated in fp32 (never fp16/bf16, never split-K-summed in reduced
precision).

---

## 7. Consolidated per-token algorithm (what the kernel implements)

```
input : x[dim] (fp32), W[n_experts][dim] (fp32), b[n_experts] (fp32)
params: n_experts, top_k, gate_temp, route_scale, swiglu_limit,
        top_p_threshold (<=0 disables), min_k, renorm_after_top_p

 1  z_e     = dot(x, W_e) / gate_temp                       for all e     §1
 2  sigma_e = sqrt( z_e > 20 ? z_e : log1p(exp(z_e)) )                    §1
 3  key_e   = sigma_e + b_e                                              §2
 4  idx     = arg-topK(key), ties -> lowest e                            §2
 5  w_j     = sigma_{idx_j}                                j < top_k     §2
 6  w_j    /= sum_j w_j + 1e-20                                          §3
 7  w_j    *= route_scale                                                §3
 8  [opt] sort j by w desc; k_eff from top_p/min_k; zero-fill tail;
          if renorm_after_top_p: w *= route_scale/(sum_kept + 1e-20)    §5
 9  emit (idx, w), and k_eff                                             §5
--- FFN, per active slot ---
10  gate = w1(x); up = w3(x)      (fp32)                                 §4
11  gate = min(gate, L); up = clamp(up, -L, L)   if L > 0                §4
12  y    = silu(gate) * up;  y = w_j * y                                 §4
13  out += w2(y)                                                        §4
```

Steps 1-9 are `vj_router_sqrtsoftplus_topp.hip`. Step 1's `dot` is the upstream gate
GEMV (owned elsewhere; this kernel consumes `logits[tok][e]` and applies the
`/ gate_temp` divide itself, so the split is numerically transparent). Steps 10-13 are
the existing `vj_moe_dot8.hip` SwiGLU site plus the `vj_swiglu_clamp` helper from
`vj_router_math.h`.

---

## 8. Verified vs. assumed

Verified by reading the cited lines: §§0-4, 6, plus the layer->shape split, the
checkpoint key rename, and the absence of top-p.

Assumed, not validated here (no torch, no checkpoint, no GPU on this box):

- `F.softplus`'s threshold form (§1.2) is from PyTorch's documented default
  (`beta=1, threshold=20`) and its `Activation*` kernels; the shipped torch version was
  not executed.
- Bit-exact equality of `log1pf/expf` between glibc and the torch CPU vectorised path is
  not claimed; `test_router_parity.py` measures the actual ulp gap and asserts the
  1e-5 relL2 bound.
- Whether the released checkpoint's `bias` vector is exactly the training-time
  `e_score_correction_bias` (no re-derivation) — inferred from `convert.py:115`.
