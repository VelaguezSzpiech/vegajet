# rdsm Concise-Think LoRA Staging & Audit

**Status:** Complete (offline staging + static audit only; no engine edits, no GPU, no remote code executed).

## Pinned Source & Downloaded Files

- **Repo:** `rdsm/NemoChonk-Nano-95B-A7B-Preview-concise-think-lora`
- **Pinned revision:** `adaf3e59f5abb512a13f424e07a01f0f0677a647` (`lastModified: 2026-12-21T01:25:52.000Z`, `private=False`, `gated=False`)
- **Staging directory:** `/srv/ai/work/nano-fast/rdsm`
- **Fetch transport:** Read-only `curl -fsSL` pinned to `/resolve/adaf3e59f5abb512a13f424e07a01f0f0677a647/<file>` (1 redirect each: `huggingface.co/api/resolve-cache/...` for text/JSON, `us.aws.cdn.hf.co/xet-bridge-us/...` for the LFS blob). Full log: [download.log](file:///srv/dev-bulk/builds/m5n/fast/agents/rdsm/tmp/download.log).

| File | Bytes | Local SHA-256 | LFS / Manifest / `SHA256SUMS.txt` | Status |
|---|---:|---|---|---|
| `adapter_weights.safetensors` | 7,605,467 | `96f2893034c59200f943d3805657f2a84f1c17979de5229a387f33af2c01cd01` | LFS: match, `SHA256SUMS.txt`: match, `adapter_manifest.json`: match, size: match | **VERIFIED** |
| `adapter_config.json` | 371 | `66aace0c148a7e90ec2a9aacabcf7b07949d611c2505c21d89461a1da649bc7c` | `SHA256SUMS.txt`: match, `adapter_manifest.json`: match | **VERIFIED** |
| `adapter_manifest.json` | 1,842 | `1311e0f256f88920ac071527bf9c3b5d4b43d5331efc52313eded7d38fcb4b35` | `SHA256SUMS.txt`: match | **VERIFIED** |
| `SHA256SUMS.txt` | 353 | `144fa0efa1eda27ff61c221f5e7863e0c5bd3a65ede4d088da9a8cd7d68d0151` | Self (unlisted) | Downloaded |
| `README.md` | 13,801 | `6e647375171ce07f0523a360ae4246c06c398072f0dc7774c9effbd2bf68fb5a` | Unlisted in `SHA256SUMS.txt` | Downloaded for README audit |
| `train_metrics.json` | 1,341 | — | Published SHA: `55403e96517ed248234e195ebdbf4dc69cf24cba39dedce089133db19decafdf` | Not fetched (outside requested set) |

Note: `adapter_config.json` and `adapter_manifest.json` both report `"fingerprint": "5cce50507472f7c6"`, which is not a prefix of `sha256(adapter_weights.safetensors)` (`96f2893034c59200`).

## Raw Safetensors Header & BF16 Audit

Logs: [audit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/rdsm/audit.log), [pair_audit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/rdsm/pair_audit.log), [checks.log](file:///srv/dev-bulk/builds/m5n/fast/agents/rdsm/checks.log) (all executed through `bash "$B/verified-build"`, all `1737/1737` protected checks passed).

- **File layout:** `header_len = 3,283` bytes, `data_start = 3,291` bytes, `payload = 7,602,176` bytes, total `7,605,467` bytes (`7.2531 MiB`). Contiguous offsets with **0 gaps and 0 overlaps**.
- **Parser gotcha (`__metadata__`):** Header begins with `{"__metadata__":null,"layers.32.shared_in.lora_a":...}`. Strict safetensors loaders expecting omitted `__metadata__` or `{string: string}` must explicitly accept JSON `null`.
- **Alignment gotcha:** `data_start = 3291` (`%4 == 3`, `%8 == 3`, `%16 == 11`). All 34 tensor offsets are 8-byte aligned *relative* to `data_start`, so **34/34 tensors are unaligned in the file** — copy into aligned buffers rather than casting `mmap` pointers directly.
- **Counts & dtype:** 34 tensors (17 `lora_a`/`lora_b` pairs), **100% `BF16`**, **3,801,088 total parameters** (matches `adapter_manifest.json`), **0 NaN, 0 Inf, 0 BF16 subnormals, 0 negative zeros**.
- **Shapes & ranks:**
  - `layers.{32..39}.shared_in.{lora_a,lora_b}`: `[3072, 32]` + `[32, 3072]` (`r=32`, 196,608 params/pair)
  - `layers.{32..39}.shared_w2.{lora_a,lora_b}`: `[4096, 32]` + `[32, 3072]` (`r=32`, 229,376 params/pair)
  - `readout.{lora_a,lora_b}`: `[3072, 64]` + `[64, 3072]` (`r=64`, 393,216 params)
- **Active vs dead pairs (exact match to NemoChonk-Nano `kFfns` in [m5n_model.hpp](file:///srv/dev/projects/m5n-fast/core/m5n_model.hpp#L31-L32)):**
  - **4 dead pairs (884,736 / 3,801,088 params = 23.28%)** have identically zero `lora_b` (`frob=0.0`) and untouched `N(0, 1/sqrt(in))` `lora_a` (`std*sqrt(in)` in `0.9964–1.0006`, excess kurtosis `-0.014` to `0.000`):
    - `layers.35.shared_in` & `layers.35.shared_w2` (`L35`: mixer=`G`, ffn=`.` — no FFN block)
    - `layers.38.shared_w2` & `layers.39.shared_w2` (`L38`, `L39`: mixer=`G`, ffn=`D` — dense FFN `12288`, no `shared_experts`)
  - **13 active pairs (2,916,352 params = 76.72%)**:
    - `L32, L33, L34, L36, L37` (`ffn='E'`): `shared_in` + `shared_w2`
    - `L38, L39` (`ffn='D'`): `shared_in` only
    - `readout`: active

### Active Pair Summary (`dW = (alpha/r) * (A @ B)`, `alpha/r = 1.0`)

| Pair | `A` / `B` shapes | `||A||_F` | `||B||_F` | `||dW||_2` | `||dW||_F` | `r_eff / r` | `s_max/s_min` |
|---|---|---:|---:|---:|---:|---:|---:|
| `layers.32.shared_in` | `[3072,32]`, `[32,3072]` | 5.7142 | 0.7996 | 0.62900 | 0.85859 | 17.14 / 32 | 14.27 |
| `layers.32.shared_w2` | `[4096,32]`, `[32,3072]` | 5.7538 | 0.8090 | 0.88715 | 0.98176 | 8.25 / 32 | 45.00 |
| `layers.33.shared_in` | `[3072,32]`, `[32,3072]` | 5.7260 | 0.7859 | 0.56731 | 0.83105 | 18.06 / 32 | 15.51 |
| `layers.33.shared_w2` | `[4096,32]`, `[32,3072]` | 5.7136 | 0.7990 | 0.75063 | 0.90726 | 12.58 / 32 | 23.78 |
| `layers.34.shared_in` | `[3072,32]`, `[32,3072]` | 5.7088 | 0.7479 | 0.57143 | 0.78159 | 16.83 / 32 | 15.02 |
| `layers.34.shared_w2` | `[4096,32]`, `[32,3072]` | 5.7354 | 0.7857 | 0.64048 | 0.85703 | 16.15 / 32 | 16.33 |
| `layers.36.shared_in` | `[3072,32]`, `[32,3072]` | 5.6838 | 0.7441 | 0.60677 | 0.77880 | 14.46 / 32 | 20.25 |
| `layers.36.shared_w2` | `[4096,32]`, `[32,3072]` | 5.6966 | 0.7453 | 0.73371 | 0.83644 | 9.92 / 32 | 41.52 |
| `layers.37.shared_in` | `[3072,32]`, `[32,3072]` | 5.6760 | 0.7478 | 0.69266 | 0.81161 | 10.59 / 32 | 33.91 |
| `layers.37.shared_w2` | `[4096,32]`, `[32,3072]` | 5.7133 | 0.7710 | 0.71930 | 0.85571 | 11.14 / 32 | 32.47 |
| `layers.38.shared_in` | `[3072,32]`, `[32,3072]` | 5.6815 | 0.6817 | 0.57663 | 0.71997 | 14.03 / 32 | 21.55 |
| `layers.39.shared_in` | `[3072,32]`, `[32,3072]` | 5.6970 | 0.6620 | 0.50687 | 0.68867 | 16.24 / 32 | 22.13 |
| `readout` | `[3072,64]`, `[64,3072]` | 8.0467 | 0.9667 | 0.56574 | 1.02640 | 35.69 / 64 | 17.18 |

Computed `||dW||_2` range is `0.50687–0.88715`, matching README's stated `0.51–0.89` and confirming row-vector convention `x @ A @ B` with `alpha/r = 1.0`.

## Target Mapping, Gate & Scaling vs Adapter README

1. **Custom non-PEFT target mapping:** As README notes, keys are not HuggingFace PEFT linear keys.
   - `shared_in` (`[3072, 32] -> [32, 3072]`) is a **hidden-to-hidden `3072 -> 3072` input perturbation**, *not* a LoRA on `ffn_up_shexp` (`[4096, 3072]` in GGUF).
   - `shared_w2` (`[4096, 32] -> [32, 3072]`) matches `ffn_down_shexp` (`[3072, 4096]` in GGUF, i.e., `in=4096, out=3072` in row-vector `x @ A @ B`). Under VegaJet's TP=3 plan (`kExpertHiddenSplit = {1376, 1376, 1344}` in [m5n_model.hpp](file:///srv/dev/projects/m5n-fast/core/m5n_model.hpp#L37)), `ffn_down_shexp` is split along the `4096` input axis, so `shared_w2` requires either row-sharding `lora_a` across `{1376, 1376, 1344}` and summing the partial rank-32 activations before multiplying `lora_b`, or gathering the 4096-dim activation first.
   - `readout` (`[3072, 64] -> [64, 3072]`) is a **pre-`lm_head` hidden-to-hidden `3072 -> 3072` perturbation**, *not* vocab-space (`262144`).
   - **Under-specified hook sites:** The downloaded config, manifest, and README do **not** specify exact insertion points relative to `ffn_norm`, `hc_ffn_read`/`hc_ffn_write`, `hc_head_read`, `output_norm`, or whether any RMSNorm/post-norm rescaling is applied around `shared_in`, `shared_w2`, or `readout`. Those require reading the separate runtime repo (`regismesquita/rdsm-omlx-chonk-m1max`), which was not fetched (outside authorized scope).
2. **README/manifest accuracy note:** `adapter_manifest.json` says `L32-L37 shared_experts (in + w2) + L38-L39 dense MLP input`, omitting that `L35` has no FFN (both `L35` pairs are dead zeros) and that `L38/L39` still store dead zero-`B` `shared_w2` tensors counted inside the reported `3,801,088` parameters.
3. **Normalization & scaling:**
   - `lora_alpha = 32.0, rank = 32` (`alpha/r = 1.0`); `readout_alpha = 64.0, readout_rank = 64` (`alpha/r = 1.0`). No bias, dropout, or per-layer scale tensors exist in the file.
   - **`default_scale` mismatch:** `adapter_config.json` sets `"default_scale": 1.0`, whereas `adapter_manifest.json` (`recommended_serving.OMLX_M1MAX_SWIFT_LORA_SCALE`) and README recommend `0.85` (README also describes `0.80` and `1.00` arms).
   - `adapter_config.json` also carries `"max_decode_seq_len": 6`, which is a runtime hint not enforced by the weights.
4. **Application gate:** `"think_only": true` in `adapter_config.json` (described in manifest/README as active strictly inside `[THINK]..[/THINK]` decode and bypassed during prefill and post-`[/THINK]` answer tokens). This gate is purely runtime-enforced; no `[THINK]`/`[/THINK]` token IDs are encoded in the adapter metadata. README also notes external serving-side policies (`anti_rut_only`, `unclipped_guard`) that are not part of the weights.

## Deliverables & Verification Runs

- Staged files: `/srv/ai/work/nano-fast/rdsm/{adapter_config.json,adapter_manifest.json,adapter_weights.safetensors,SHA256SUMS.txt,README.md}`
- Audit logs (outside `tmp/`):
  - [audit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/rdsm/audit.log) — `verified-build rdsm-header-audit` (`rc=0`, `1737/1737`)
  - [pair_audit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/rdsm/pair_audit.log) — `verified-build rdsm-pair-audit` (`rc=0`, `1737/1737`)
  - [checks.log](file:///srv/dev-bulk/builds/m5n/fast/agents/rdsm/checks.log) — `verified-build rdsm-verify-all` (`rc=0`, `1737/1737`)
  - Raw header `__metadata__` snippet check — `verified-build rdsm-raw-meta` (`rc=0`, `1737/1737`)
- Scratch scripts & metadata: `/srv/dev-bulk/builds/m5n/fast/agents/rdsm/tmp/{repo_info.json,download.log,audit_safetensors.py,pair_audit.py,verify_all.py}`
- No performance claims made; no engine or live files modified.
