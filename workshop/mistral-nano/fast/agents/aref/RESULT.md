# RESULT — `aref` Independent CPU Oracle for `rdsm` Swift LoRA Adapter

## Status
PASS (strictly offline CPU-only, `VJ_ALLOW_GPU=0`, `numpy 1.26.4`, no `torch`, no C++).

## Inputs Inspected (Read-Only)
- Model dir file: `/srv/dev-bulk/builds/m5n/fast/path-a/dir` -> `/srv/ai/models/mistral/nemochonk-nano-95b-concise-think-bf16`
- Upstream reference: `/srv/dev-bulk/builds/m5n/fast/agents/rdsm/inspection/upstream.txt`
- Adapter metadata verified: `adapter_config.json`, `adapter_manifest.json`, `train_metrics.json`, `SHA256SUMS.txt` (`4/4` OK)
- `adapter_weights.safetensors`: `7,605,467` bytes, SHA-256 `96f2893034c59200f943d3805657f2a84f1c17979de5229a387f33af2c01cd01`, `34` BF16 tensors (`3,801,088` params), computed fingerprint `5cce50507472f7c6` (matches `adapter_config.json`, `adapter_manifest.json`, and `train_metrics.json`).

## Deliverables (`/srv/dev-bulk/builds/m5n/fast/agents/aref/`)
| File | Bytes | SHA-256 |
|---|---:|---|
| [reference.py](file:///srv/dev-bulk/builds/m5n/fast/agents/aref/reference.py) | 38,686 | `6816dcdf7e99efd9e0037d072a70cdf388cfba83444bd4a0a049cdfd39de944e` |
| [ref.bin](file:///srv/dev-bulk/builds/m5n/fast/agents/aref/ref.bin) | 442,368 | `7b3580689ce00cfca9fce06ea6be8fc89e62a835c50d1440726a1be0ef9e36a4` |
| [manifest.json](file:///srv/dev-bulk/builds/m5n/fast/agents/aref/manifest.json) | 35,265 | `47c57060f8d9cb1667d3f14b761de3f00254a13e7c21f858e4172a15d80f4111` |
| [verify.log](file:///srv/dev-bulk/builds/m5n/fast/agents/aref/verify.log) | 6,303 | `ba4de88cb8599301de2d483210e953da90c8dc8f4406f2ffc0343f0f6c13403d` |

Note: `ref.bin` layout is C-contiguous little-endian `float32` (`<f4`), shape `[9, 4, 3072]` (`110,592` floats, `49,152` bytes per block), ordered `layers.32`, `layers.33`, `layers.34`, `layers.35`, `layers.36`, `layers.37`, `layers.38`, `layers.39`, `readout`.

## Oracle Definition
From `upstream.txt` (`LowRankAdapter.__call__`, `SwiftLoRAW2Wrapper`, `SwiftLoRASharedExpertWrapper`, `SwiftLoRAController.apply_readout`), with `scale_mult = 1.0` and no base weights:
- `x[t, i] = (((t * 177 + i * 13) % 109) - 54) / 64` (`[4, 3072]`, range `[-0.843750, 0.843750]`)
- `h[t, i] = ((t * 37 + i * 73) % 91) / 128` (`[4, 4096]`, range `[0.000000, 0.703125]`)
- Blocks `32..39`: `((x @ shared_in.lora_a) @ shared_in.lora_b + (h @ shared_w2.lora_a) @ shared_w2.lora_b) * (layer_scaling * scale_mult)`
- Readout (full, unsharded): `((x @ readout.lora_a) @ readout.lora_b) * (readout_scaling * scale_mult)`

## Key Findings & Confirmations
- **Orientation:** Confirmed `(inp @ lora_a) @ lora_b`:
  - `shared_in`: `[3072, 32] @ [32, 3072]` (flipped `(x @ B.T) @ A.T` differs by `4.8383e-02` max abs on `layers.32.shared_in`)
  - `shared_w2`: `[4096, 32] @ [32, 3072]` (flipped orientation non-conformable with `[4, 4096]`)
  - `readout`: `[3072, 64] @ [64, 3072]` (flipped differs by `5.7657e-02` max abs)
- **Scaling:**
  - `layer_scaling = lora_alpha / rank = 32.0 / 32 = 1.0`
  - `readout_scaling = readout_alpha / readout_rank = 64.0 / 64 = 1.0`
  - Effective scaling at `scale=1.0` is `1.0` for all 17 pairs. Linearity verified at `0.0`, `0.5`, `0.85`, `2.0` (max abs diff `2.980e-08` at `0.85`, `0.0` at `0.0`/`0.5`/`2.0`).
- **Dead Pairs (`4 / 17` have all-zero `lora_b`):**
  - `layers.35.shared_in`: `nzA=98304/98304`, `nzB=0/98304` (DEAD)
  - `layers.35.shared_w2`: `nzA=131072/131072`, `nzB=0/98304` (DEAD) -> entire `layers.35` residual is identically `0.0`
  - `layers.38.shared_w2`: `nzA=131072/131072`, `nzB=0/98304` (DEAD; matches dense MLP layer wrapping in `upstream.txt`)
  - `layers.39.shared_w2`: `nzA=131072/131072`, `nzB=0/98304` (DEAD; matches dense MLP layer wrapping in `upstream.txt`)
- **TP=3 Sharding vs Unsharded:**
  - `x` column splits: `[1024, 1024, 1024]` (`sum = 3072`)
  - `h` column splits: `[1376, 1376, 1344]` (`sum = 4096`)
  - `readout`: computed in full (unsharded)
  - Sum of 3 per-rank residuals vs unsharded:
    - Max abs diff `float32`: `1.490e-07` (`layers.32`)
    - Max abs diff `float64`: `5.551e-17` (`layers.32`)
    - Max abs diff unsharded `float32` vs `float64`: `1.455e-07` (`layers.32`)
    - Max abs diff residual-sum vs rank-32 intermediate reduction (`float32`): `1.192e-07`

## Per-Block Summary (`ref.bin`)
| Idx | Block | Offset (bytes) | Absmax | L2 Norm | Shard vs Unsharded (f32) | All Zero |
|---:|---|---:|---:|---:|---:|---|
| 0 | `layers.32` | 0 | `5.494176e-01` | `1.949518e+01` | `1.490e-07` | False |
| 1 | `layers.33` | 49152 | `3.239217e-01` | `1.192488e+01` | `1.043e-07` | False |
| 2 | `layers.34` | 98304 | `1.564397e-01` | `5.220683e+00` | `4.470e-08` | False |
| 3 | `layers.35` | 147456 | `0.000000e+00` | `0.000000e+00` | `0.000e+00` | True |
| 4 | `layers.36` | 196608 | `1.550375e-01` | `5.429899e+00` | `4.470e-08` | False |
| 5 | `layers.37` | 245760 | `9.625827e-02` | `3.118152e+00` | `2.980e-08` | False |
| 6 | `layers.38` | 294912 | `2.427857e-02` | `5.755153e-01` | `7.451e-09` | False |
| 7 | `layers.39` | 344064 | `2.083700e-02` | `6.143351e-01` | `6.519e-09` | False |
| 8 | `readout` | 393216 | `4.051954e-02` | `1.149165e+00` | `0.000e+00` (full) | False |

## Rejection Tests (`20/20` PASS)
All rejected with `ValueError`:
- Bad shard sums/counts: `x_shards_sum_short`, `x_shards_sum_long`, `x_shards_zero_rank`, `h_shards_sum_short`, `h_shards_sum_long`, `tp_rank_count_mismatch`
- Non-finite values: `input_x_nan`, `input_h_inf`, `weight_lora_a_nan`, `weight_lora_b_inf`, `scale_nan`, `safetensors_bf16_nan`
- Bad shapes / keys / config / container: `input_x_wrong_cols`, `input_h_wrong_cols`, `input_row_mismatch`, `weight_transposed_shape`, `weight_missing_key`, `weight_extra_key`, `safetensors_truncated`, `config_wrong_layers`

## Verification Runs (`verified-build`)
All executed under `B=/srv/dev-bulk/builds/m5n/fast VJ_ALLOW_GPU=0`:
- `aref-inspect`: `1737/1737` `rc=0`
- `aref-run`: `1737/1737` `rc=0` (`ORACLE_PASS`, log in `verify.log`)
- `aref-xcheck`: `1737/1737` `rc=0` (`XCHECK_OK`, independent re-read of `ref.bin` and per-block SHA-256 verification against `manifest.json`)

No performance claims are made.
