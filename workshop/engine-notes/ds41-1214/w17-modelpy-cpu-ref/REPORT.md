# REPORT w17-modelpy-cpu-ref: CPU stand-in for `kernel.py` + real-weight `ds41-realslice` goldens

Work dir: `/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref` (all outputs here). CPU only, `/srv/dev/opt/venvs/ds41-ref/bin/python -I` (torch 2.15.0+cpu).
No `/dev/kfd`, `gpuq`, `rocm-smi`. Reference `inference/model.py` and `kernel.py` were only read (sha256 below).

## Status

| Deliverable | Status |
|---|---|
| `kernel_cpu.py` (act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn, hc_split_sinkhorn) | Done. Injected via `sys.modules['kernel']` (`ref_env.py`), unmodified `model.py` imports and runs |
| `test_kernel_cpu_parity.py` (3-way + real FP4) | **ALL PASS** (29 checks, log `parity_run.log`, data `parity_results.json`) |
| `run_realslice_ref.py` -> `realslice_golden.npz` | Done on REAL `embed` + L0, L2..L9, prefill 16 + 2 decode steps. 224 arrays, all finite, reproduced bit-identically on a second run |
| Logits | **Not produced**: `head.weight` / `norm.weight` live in shard 43, not on disk. Goldens end at the final `hc_pre` (pre-final-norm) hidden |

Files: `kernel_cpu.py`, `ref_env.py`, `test_kernel_cpu_parity.py`, `run_realslice_ref.py`, `parity_run.log`, `parity_results.json`, `realslice_golden.npz`, `realslice_golden_meta.json` (per-array norms + sha256 + experts used), `realslice_run.log`, `realslice_run_rerun.log`.

Checksums: `model.py` sha256 `e5decd76...8d2d`, `kernel.py` `1236c350...2455`, `kernel_cpu.py` `ab17249d...fa55`, `realslice_golden.npz` `04d4c864063033dca1e680414a2bbe85e83e1e055939e37ab3a66d4124f1338a`.

## 1. kernel_cpu.py: how it was checked against `kernel.py`

Written op by op from `kernel.py` (not from w14). Points taken from the tilelang kernels:

- `act_quant`: fp32 amax over the group, floor `1e-4`; with `scale_fmt` the scale is `2^ceil(log2(amax*(1/448)))` through the same IEEE exponent bit trick (`fast_log2_ceil/fast_pow2`), otherwise `amax/448`; payload `clamp(x/s, +-448)` cast RNE to e4m3; inplace returns `bf16(deq(q)*s)` written back into `x`. Scale stored as e8m0 or fp32.
- `fp4_act_quant`: e8m0 mode floor `6*2^-126`, pow2 scale from `1/6`; e4m3 mode (block 16, compressed KV) floor `6*2^-9`, `s = float(e4m3(amax/6))`; value cast to e2m1 RNE with ties-to-even-code (0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2, 3.5->4, 5->4); packed output is low nibble first.
- `fp8_gemm` / `fp4_gemm`: per-K-block (32 or 128; always 32 for fp4) fp32 block product, scaled by `sa[m,k]*sb[n_block,k]` and added to an fp32 accumulator sequentially in k, exactly as `C_local_accum += C_local*sa*sb`; fp4 weights decoded (low nibble = even k); fp4 act scale indexed `k // n_sub`; result goes through the bf16 C tile.
- `sparse_attn`: replays the 64-wide block loop with running max initialised to `-1e30`, `-1` slots as zero rows and `-inf` scores, `exp(prev-new)` rescale, **P rounded to bf16 before P@V while `sum_exp` uses fp32 P**, sink added to the denominator only, bf16 O. An all-invalid row gives exactly 0 (checked).
- `hc_split_sinkhorn`: sigmoid pre/post, row softmax + eps, column normalisation, then `iters-1` row/column passes with `+eps` in the denominators.

Test hook: `kernel_cpu.EXACT_FP32=True` skips only the bf16 storage roundings (P, C tile, O). It is off for every model run. It exists because no fp32/fp64 reference can match bf16 output to 1e-6.

## 2. Parity numbers (`test_kernel_cpu_parity.py`)

Gate is relL2 <= 1e-6. Rows marked *info* are bf16-faithful (default-mode) numbers with no 1e-6 meaning.

### 3-way cross-check against sibling workers (their code, read-only)

| Check (model.py + kernel_cpu vs ...) | relL2 | Result |
|---|---|---|
| **w13 RoPE**, sliding (base 1e4, no YaRN): `precompute_freqs_cis`, `apply_rotary_emb` fwd/inverse vs w13 numpy mirror and w13 compiled C++ driver | 2.47e-08 (table 2.5e-08, fwd vs C++ 0.0, vs numpy 1.0e-08, inverse roundtrip 2.2e-08) | PASS |
| **w13 RoPE**, compressed (base 1.6e5, YaRN 16/65536) | 2.46e-08 (same breakdown) | PASS |
| **w3 router**, `Gate` 384 experts top-6, sqrtsoftplus + noaux_tc, incl. softplus>20 branch (vs w3 float64/float32 numpy and w3 C++ binary) | 7.86e-08, expert ids identical in all three | PASS |
| **w3 router**, 128 experts top-3 (DSpark/MTP config) | 6.81e-08, ids identical | PASS |
| **w3 router**, REAL `layers.2.ffn.gate` weight+bias (384x6) | 7.99e-08, ids identical | PASS |
| **w6 DSpark** block attention core (`sparse_attn` + inverse RoPE) vs `block_attention_core` | 1.32e-07 | PASS |
| **w6 DSpark** Markov logits + confidence head vs `markov_chain_ref` | 2.05e-07 (logits 6.2e-08, conf 2.0e-07), draft ids equal | PASS |
| **w6 DSpark** full `forward_spec`, 4 decode steps after a ring-wrapping prefill, `act_quant` set to identity, rest = real kernel_cpu in exact mode | 5.36e-07 (logits 3.0e-07, conf 5.4e-07), draft ids identical | PASS |
| w6 `forward_spec` with REAL fp8 `act_quant` (*info*) | logits 5.3e-01, conf 9.3e-02, draft ids differ | info, see caveat 3 |
| hc_split_sinkhorn vs w6 numpy (float64) | 1.06e-07 | PASS |

### Kernel unit checks against independent references

| Check | Result |
|---|---|
| act_quant ue8m0 scale vs independent `frexp` pow2; fp8 payload vs brute-force RNE grid built from e4m3 bit patterns; inplace == `bf16(deq*s)`; fp32-scale path | bit-exact (0.0) |
| fp4_act_quant e8m0 inplace, packed payload (nibble order), e4m3-scale block-16 inplace vs brute-force RNE incl. all tie points | bit-exact (0.0) |
| fp8_gemm block 32 / block 128 (exact mode) vs float64 of dequantised operands | 2.64e-08 / 2.47e-08 |
| fp4_gemm act block 32 / 128 (exact mode) vs float64 | 0.0 / 0.0 |
| sparse_attn (exact mode) vs float64 softmax+sink, 3 blocks, `-1` slots, all-invalid row | 1.58e-07 |
| default-mode bf16 effect (*info*): fp8_gemm 1.67e-03, sparse_attn 2.03e-03 | as expected for bf16 |

### Real FP4 expert weight vs `convert.py`

`layers.0.ffn.experts.0.w1.weight` is `I8 [2304, 2560]` (packed FP4), `.scale` is `F8_E8M0 [2304, 160]` (scale exponents -8..-5), 11,796,480 weights.

| Check | Result |
|---|---|
| kernel_cpu dequant (bytes viewed as `float4_e2m1fn_x2`, low nibble first, e8m0 per 32 along K) vs `convert.cast_e2m1fn_to_e4m3fn` dequant | relL2 **0.0**, max abs 0.0 |
| same vs `convert.FP4_TABLE` nibble decode x scale | relL2 **0.0** |
| `fp4_gemm` on the real weight (exact mode) vs float64 of the dequantised weight | 1.85e-08 (default bf16 C tile: 1.64e-03, *info*) |
| `fp8_gemm` on real `layers.0.ffn.shared_experts.w1` (exact mode) | 8.98e-08 |

## 3. ds41-realslice golden (`run_realslice_ref.py`)

Setup: `ModelArgs` = real 1214 dims, `n_layers=9`, `compress_ratios=[0,2,2,2,2,2,2,2,2]`, `kv_source=[1,7]`, `index_source=[1,7]`, engram off, vision off, `temperature=0`, `max_seq_len=256`. Slice index -> real layer: 0->L0, 1..8 -> L2..L9 (shards 02-12). Weights loaded exactly as `convert.py` (mp=1) would: `wo_a` dequantised to bf16, experts `I8` viewed as `float4_e2m1fn_x2`. 269 tensors loaded; only `norm.weight`, `head.weight` not loaded (not on disk).

Tokens (`calib_tokens.npy[:18]`): `[0, 128803, 9544, 344, 260, 2019, 538, 270, 15255, 5103, 11202, 16, 28231, 1205, 436, 1918 | 295 | 1234]`. Prefill `start_pos=0` with the first 16; decode steps are teacher-forced with tokens 16 and 17 at `start_pos` 16 and 17.

Mechanics (model.py itself untouched): routed experts are built lazily from the shard on first use (a placeholder replaces `model.Expert` only while the routed experts are constructed, then `MoE.experts` is swapped for a lazy container). 384 experts x 9 layers in fp4 would be ~65 GB; the router touched 66/44/60/43/42/31/35/54/36 experts per layer. Wall time about 6-8 min, deterministic: a second run with the final kernel_cpu is bit-identical (same sha256).

Arrays in `realslice_golden.npz` (float32 holding exact bf16 values; names `<step>.<name>`, steps `prefill`, `decode0`, `decode1`):
`embed`, per layer `L{i}.out` (block output, `[1,s,4,5120]`), `L{i}.ffn_pre` (pre_mix handed to the next block), `L{i}.attn_in`/`attn_out`, `L{i}.ffn_in`/`ffn_out`, `L{i}.gate_w`/`gate_idx` (router weights / chosen experts), `final_hc_pre` (`[1,s,5120]`), plus `tokens`, `real_layers`. Per-array L2 norms and sha256 are in `realslice_golden_meta.json`.

L2 norms of block outputs `L{i}.out` (slice index i; i=1..8 are real L2..L9):

| i (real) | prefill (16 tok) | decode0 (pos 16) | decode1 (pos 17) |
|---|---|---|---|
| 0 (L0) | 177.2329 | 5.1079 | 7.9472 |
| 1 (L2) | 226.0352 | 5.3234 | 8.8330 |
| 2 (L3) | 301.9863 | 6.6764 | 10.7121 |
| 3 (L4) | 347.1971 | 9.9785 | 12.6078 |
| 4 (L5) | 463.9841 | 12.1333 | 16.2389 |
| 5 (L6) | 462.6270 | 16.0734 | 20.5596 |
| 6 (L7) | 502.4330 | 20.8197 | 24.9971 |
| 7 (L8) | 914.5008 | 22.1056 | 26.3542 |
| 8 (L9) | 909.6749 | 23.3707 | 26.5186 |
| embed | 20.6778 | 2.4321 | 3.7373 |
| final_hc_pre | 470.5210 | 11.9084 | 13.4501 |

Other norms (prefill): attn_out L0 168.96, L8 157.66; ffn_out L0 149.21, L8 35.48; ffn_pre L0 3.792. All remaining norms and the per-array sha256 are in the meta JSON. `realslice_golden.npz` sha256 `04d4c864063033dca1e680414a2bbe85e83e1e055939e37ab3a66d4124f1338a`.

## 4. Caveats

1. **Not a bit-exact GPU emulation.** The CPU path accumulates each K block in fp32 (exact products); tensor-core accumulation order/truncation and tilelang's `exp` are not reproduced. The goldens are a fp32-accumulate reference with the kernels' documented quantisation and bf16 rounding points. Compare VmEngine layer outputs with a tolerance, not bit equality. The 1e-6 gates above are met in exact mode; in the real bf16 mode, expect ~1e-3 level differences against any non-bf16 reference.
2. **No logits.** Shard 43 (`head`, `norm`) is not on disk; `head.weight` was zeroed so the forward runs. Goldens stop at the final `hc_pre`.
3. **B3d (real fp8 `act_quant` through `forward_spec` vs the unquantised w6 numpy reference) differs by 0.53 relL2 and draft ids differ.** I attribute it to model.py's hard-wired fp8 fake-quant of kv and `o` plus the Markov chain feeding sampled ids back (one different id changes every later logit); the kernel-level quantisation checks A1-A7 are bit-exact against independent references. I did not separately bisect the 0.53, so treat the attribution as likely, not proven. The quantisation-free variant B3c passes at 5.4e-07.
4. **Prefill/decode cache consistency is not independently checked** (e.g. 17-token prefill vs 16 + 1 decode); decode steps just run model.py's own cache logic. Decode tokens are teacher-forced from the corpus, not sampled.
5. **PIL is stubbed** (not installed in the venv) so the real `image_processor.py` imports; `engram.py`, `vision.py`, `image_processor.py` are the real files. Engram is off in the slice.
6. The w3 C++ router binary and the w13 C++ RoPE driver were run from their existing builds (read-only); w6's Python reference and fixture builders were imported, nothing written into those directories.
7. **Observation:** `.../inference/__pycache__/model.cpython-312.pyc` and `image_processor...pyc` were created at 17:06:44 (the dir also holds `engram...pyc` from 14:21). My scripts set `sys.dont_write_bytecode` and `PYTHONDONTWRITEBYTECODE=1`, and my run did not import at that moment, so I believe another process wrote them; I did not touch or delete them. `model.py` itself is unchanged (mtime 14:08, sha256 above).
8. Only 21 of 48 shards are on disk at this time; the slice needs only shards 02-12 (all present, sizes complete, read without error).

## 5. Reproduce

```
cd /srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref
/srv/dev/opt/venvs/ds41-ref/bin/python -I test_kernel_cpu_parity.py        # ~2 min
/srv/dev/opt/venvs/ds41-ref/bin/python -I run_realslice_ref.py              # ~6-8 min, writes realslice_golden.npz
```
