# Mistral 5 Nano Depth-3 QAT Audit (`torchspec-vegajet` vs `m5n-fast`)

Worker: `spec-helium` (strictly offline, `VJ_ALLOW_GPU=0`, read-only on `P`, `B`, `R`, and `/srv/dev/projects/torchspec-vegajet`; no pytest, no training, no `vj` invocation, no GPU/gpuq, no private user text).

## 1. Executive Summary

- **`torchspec-vegajet` (`HEAD 6e730ad`, branch `vegajet`) is NOT ready for real Mistral 5 Nano depth-3 QAT as registered.** The `nano` entry in `vegajet_fleet.yaml` and the `MTPDepthDraftModel` class are a generic pure-PyTorch dense GQA SwiGLU stub relative to the actual Nano `blk.40` MTP architecture (`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`, `core/m5n_model.hpp`, `params.json`).
- **Three hard descriptor mismatches** were verified in `torchspec/vegajet/configs/vegajet_fleet.yaml`:
  - `hidden_size`: registered `4096` vs real Nano `3072`
  - `vocab_size`: registered `131072` vs real Nano `262144`
  - `aux_layer_ids`: registered `[31]` vs real Nano MTP block `40` (40 trunk blocks `blk.0..39`, 72 megatron sublayers; existing `.taps` capture normalized mixer inputs at blocks `[3, 12, 21, 22, 32]` plus post-norm readout `head_in`)
- **Existing `B/bench` captures pass structural verification** (`27/27` `.taps/.mtp` pairs, `51/51` `.f32` teacher logit dumps, `76/76` `.ids` files, `8` `.idx` radix captures), **but are insufficient for real QAT training**: `.taps` cover only 1 lane per prompt kind (`code.1`, `edit.1`, `prose.1`) across 3 wrapper suites (`original`, `answer`, `public`) and 3 context stops (`8192`, `249984`, `1047552`), and teacher `.f32` dumps are unpaired (`quality.{1..4}` at stop `249984` only).

---

## 2. Runnable Support vs Gaps / Stubs in `/srv/dev/projects/torchspec-vegajet`

| Area | Status | Concrete Evidence |
|---|---|---|
| Fleet registry (`vegajet_fleet.yaml`) | **Registered, wrong constants** | `engines.nano` has `read_only_workspace: true`, `preset: mtp_depth3_english`, `algorithm: mtp_depth`, `repack_format: mtp_safetensors`, `capture_format: http_openai`, `extra.depth: 3`. Wrong `hidden_size=4096`, `vocab_size=131072`, `aux_layer_ids=[31]`. |
| `MTPDepthDraftModel` (`torchspec/vegajet/models/mtp_draft.py`) | **Generic dense stub vs real `blk.40`** | Implements a single dense GQA SwiGLU layer (`q/k/v/o` + `gate/up/down` + `_RMSNorm`, `enorm`, `hnorm`, `eh_proj [2H,H]`, `final_norm`). **Missing** real Nano `blk.40` components: NoPE MQA (`16` Q / `1` KV, `hd=256`), DSA sparse indexer (`4` heads, `hd=128`, `topk=2048`, LayerNorm w/ bias, `proj [4,3072]`), 512-expert latent shortcut MoE (top-10, `latent=768`, `hidden=4096`, `routed_scale=3.16`, squared-ReLU tanh clamp `16.0`, `routed_norm`, score-space `router_biases`, 1 shared expert). Default `MTPDepthConfig` uses `H=2048, inter=6144, V=131072, H_q=16, H_kv=4`. |
| `MTPDepthModel` loss & memory (`torchspec/vegajet/models/mtp_draft.py:165-199`) | **Runnable on tiny dims; memory/feature gaps** | Computes full-vocab `F.linear(h, lm_head_weight)` **and** `F.linear(tgt_h, lm_head_weight)` + FP32 `softmax` over entire `[B, span, V]` at every depth step `d` (no anchor subsampling or chunking). At `S=4096, V=262144`, one FP32 logits tensor alone is `4.0 GiB` (×2 student+teacher + softmax/grads). Silently drops `l1_loss_alpha=0.8` if `last_hidden_states is None`. Ignores sparse `target` logits completely. `loss_pp` records CE only, while `loss` combines `ce_loss_alpha * ce + l1_loss_alpha * l1`. |
| Offline trainer (`torchspec/vegajet/trainer.py`) | **Runnable core; 2 key gaps for Nano** | Single-GPU ROCm/CUDA loop with zero Ray/Mooncake/FSDP, `BF16Optimizer` unfused fallback on ROCm, `gfx906` `bfloat16 -> float16` auto-fallback, `QATLinear`/`q8_0` STE hooks (`torchspec/vegajet/qat.py`). **Gap 1:** `use_sparse_target_logits: bool = True` (line 97) is never read; `prepared["target"]` (line 489) is never passed to any wrapper. **Gap 2:** `load_gguf_matrix_q8_or_bf16` (lines 222-286, 407-409) supports F32/F16/BF16/Q8_0 (enough for `token_embd.weight` and `output.weight`), does **not** support MXFP4 (type 39), and does **not** load `output_norm.weight` for GGUF (`norm_t` stays `None`, breaking `last_hidden_states_prenorm=true`). |
| Capture (`torchspec/vegajet/capture.py`, `loop.py`, `cli.py`) | **Duplicate parsers; no Nano format; HTTP unwired** | `cli.py`/`loop.py` call `loop.py`'s own `_read_vjhs`/`_read_vjlg`/`_read_npz_dump` instead of `capture.py`. `loop.py` saves dense `target` tensors whereas `capture.py` saves sparse top-64 dicts. Neither parses Nano `.taps`, `.mtp`, or `.f32` dumps. `cli.py cmd_capture` does **not** wire `capture_format: http_openai` (`capture_from_http_server` only collects text + optional token IDs, no hidden states). |
| Repack (`torchspec/vegajet/repack.py:802-880`) | **Pass-through stub for MTP** | `_repack_mtp_safetensors` only copies/saves tensors verbatim with metadata `{"format": "pt", "algorithm": "mtp"}`. No `Q8_0` or `MXFP4` packing, no `blk.40.*` key remapping, and `--verify` only parses the safetensors header syntax. |
| Offline A/B eval (`torchspec/vegajet/eval_ab.py`) | **Runnable acceptance metric; tautological token-diff check** | Deterministic anchor placement + `block_accept_counts` works for `mtp_depth` checkpoints. However, `_verified_token_stream` (lines 322-338) compares the dataset's **ground-truth** `input_ids` across `base_before`/`cand`/`base_after`; offline `token_diffs == 0` checks dataset invariance, not actual verifier-model losslessness. Real losslessness requires live/verifier replay. |
| `DraftTuningLoop` (`torchspec/vegajet/loop.py`) | **Refuses `nano` unless isolated flag given** | Enforces `read_only_workspace=True` unless `--allow-readonly-experiment` + isolated `--out`. For real runs, `_engine_config_for_real_run` builds `MTPDepthConfig` from the mismatched `vegajet_fleet.yaml` (`H=4096, V=131072, inter=16384`). |
| `torchspec/vegajet/qat.py` | **Exact `q8_0` / `mxfp4` STE helpers** | Supports `q8_0`, `fp8_e4m3_e8m0`, `mxfp8`, `mxfp4`, `w4_g32`, `vj_q2_dot8`. Preserves `state_dict` keys. `apply_qat_hooks` skips `embed_tokens.weight`, `lm_head.weight`, `gate.weight`, and non-multiple-of-`group_size` trailing dims. Note: `mxfp4` here is OCP MXFP4 via `mx.py`; verify exact scale-exponent convention against `m5n_gguf.py:decode_ggml_mxfp4` (`d = 2^(e-128)`, `{0,1,2,3,4,6,8,12}`) before QAT on Nano experts. |

Note: `vj spec` (`$HOME/.local/bin/vj` -> `/srv/dev/projects/vegajet-ops/vj:141-144`) simply `execv`s `/srv/dev/opt/venvs/rocm-kl-lora/bin/torchspec-vj`.

---

## 3. Exact Nano Shapes, Token Alignment, Labels & Tensors

### 3.1 Real Nano Constants (Verified Read-Only)
Sources: `/srv/dev/projects/m5n-fast/core/m5n_model.hpp`, `core/m5n_spec.hpp`, `/srv/ai/work/mistral5-nano-meta/params.json`, GGUF header of `/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`.

- `kDim = 3072`, `kVocab = 262144`, `kBlocks = 40` (`blk.0..39`), `kStreams = 3`, `kMtpBlock = 40`, `kMtpDepth = 3`.
- Attention (`blk.40`): MQA, `16` Q heads, `1` KV head, `head_dim = 256`, **NoPE**; DSA indexer `4` heads, `head_dim = 128`, `topk = 2048`.
- MoE (`blk.40`): `512` routed experts, top-`10`, `routed_scale = 3.16`, `expert_latent_dim = 768`, `expert_hidden_dim = 4096`, `1` shared expert, squared-ReLU tanh clamp `16.0`, score-space `router_biases`, shortcut MoE reads pre-mixer state.
- `OfflineDataset` (`version: 1`, `pt` backend) expected sample dict:
  - `input_ids`: `[S]` or `[1, S]` `int64` token IDs in `[0, 262144)`
  - `hidden_states`: `[S, num_aux_layers * 3072]` (`bf16`/`fp16`/`fp32`)
  - `last_hidden_states`: `[S, 3072]` **post-norm** (`last_hidden_states_prenorm: false`) when sourced from `.taps[5]` (`head_in(r[0])` after `open_reads(s, ..., nblocks)` applies `output_norm.weight` + `hc_head_read.weight` — verified at `vj_m5n_engine.cpp:2066-2069, 2905-2906, 2934-2936, 3422`).
  - `packed_loss_mask` (optional RLE) or `loss_mask`: `[S]` float mask (`1.0` supervised, `0.0` prompt).

### 3.2 Token Alignment & Target Labels (`MTPDepthModel` vs `m5n_spec_engine.inc`)
- Verified alignment matches between `MTPDepthModel.forward` (`mtp_draft.py:169-185`) and `m5n_fast_offline.inc:25-44`:
  - Starting from `h = last_hidden_states[:, :span, :]` (state after consuming `tok[pos]`), for depth `d in {0, 1, 2}`:
    - Condition on token `in_toks = input_ids[:, d+1 : d+1+span]` (`tok[pos+d+1]`) and previous hidden `h`.
    - Target token label: `tgt_toks = input_ids[:, d+2 : d+2+span]` (`tok[pos+d+2]`).
    - Supervision mask: `valid = loss_mask[:, d+2 : d+2+span] > 0.5`.
    - Target teacher state for L1/KL: `tgt_h = last_hidden_states[:, d+1 : d+1+span, :]` (post-norm state predicting `tok[pos+d+2]`).
    - `span = seq_len - k_depth - 1` (`k_depth = min(depth, max(1, seq_len - 2))`).
- In `B/bench/*.taps` + `*.mtp`:
  - `.taps` holds `n_tokens = question_rows + 255` tokens and `[6, n_tokens, 3072]` float32 features.
  - `.mtp` holds `255 × 24` values: `col 0` = absolute pos (`stop + len(tokens) - 255 + t`), `col 1` = anchor token (`== tokens[-255:]`), `cols 2..22` = 7 × `(draft_tok, margin, ms)`, `col 23` = verified next token (`[:-1] == col[1][1:]`). Full token sequence of length `n_tokens + 1` is `r_[tokens, mtp[-1, -1]]` (`fast_drafts.py:55`).

### 3.3 Real GGUF Tensor Inventory (`blk.40.*` & Global Heads)
| Tensor Name | Shape (numpy) | GGUF Type | Role |
|---|---|---|---|
| `token_embd.weight` | `(262144, 3072)` | `Q8_0 (8)` | Frozen embedding lookup |
| `output.weight` | `(262144, 3072)` | `Q8_0 (8)` | Frozen LM head |
| `output_norm.weight` | `(3072,)` | `F32 (0)` | Final RMSNorm (trunk `head_in` already applied) |
| `hc_head_read.weight` | `(3,)` | `F32 (0)` | 3-stream head read weights |
| `blk.40.nextn.eh_proj.weight` | `(3072, 6144)` | `Q8_0 (8)` | `[enorm(e), hnorm(h)] -> D` |
| `blk.40.nextn.enorm.weight` | `(3072,)` | `F32 (0)` | Token embedding RMSNorm |
| `blk.40.nextn.hnorm.weight` | `(3072,)` | `F32 (0)` | Previous hidden RMSNorm |
| `blk.40.nextn.shared_head_norm.weight` | `(3072,)` | `F32 (0)` | Output RMSNorm (fed back into next depth step) |
| `blk.40.attn_norm.weight` | `(3072,)` | `F32 (0)` | Attention RMSNorm |
| `blk.40.attn_q.weight` / `attn_output.weight` | `(4096, 3072)` / `(3072, 4096)` | `Q8_0 (8)` | 16-head Q / O projections |
| `blk.40.attn_k.weight` / `attn_v.weight` | `(256, 3072)` | `Q8_0 (8)` | 1-head MQA K / V projections |
| `blk.40.indexer.attn_q_b.weight` / `attn_k.weight` | `(512, 3072)` / `(128, 3072)` | `Q8_0 (8)` | DSA indexer projections |
| `blk.40.indexer.{q_norm,k_norm}.{weight,bias}` | `(3072,)` / `(128,)` | `F32 (0)` | DSA indexer LayerNorms |
| `blk.40.indexer.proj.weight` | `(4, 3072)` | `F32 (0)` | DSA head weights projection |
| `blk.40.ffn_norm.weight` / `ffn_pre_exp_norm.weight` / `ffn_routed_norm.weight` | `(3072,)` / `(3072,)` / `(768,)` | `F32 (0)` | Shared / shortcut / latent RMSNorms |
| `blk.40.ffn_gate_inp.weight` / `exp_probs_b.bias` | `(512, 3072)` / `(512,)` | `F32 (0)` | Router weights / score-space bias |
| `blk.40.ffn_latent_down.weight` / `ffn_latent_up.weight` | `(768, 3072)` / `(3072, 768)` | `Q8_0 (8)` | Latent shortcut projections |
| `blk.40.ffn_up_shexp.weight` / `ffn_down_shexp.weight` | `(4096, 3072)` / `(3072, 4096)` | `Q8_0 (8)` | Shared expert |
| `blk.40.ffn_up_exps.weight` / `ffn_down_exps.weight` | `(512, 4096, 768)` / `(512, 768, 4096)` | `MXFP4 (39)` | 512 routed experts (ggml MXFP4) |

Note on `blk.40` training/eval weights: `torchspec-vegajet` `MTPDepthDraftModel` expects flat keys (`embed_tokens.weight`, `enorm.weight`, `hnorm.weight`, `eh_proj.weight`, `layer.*`, `final_norm.weight`), which do **not** match `blk.40.*` keys.

---

## 4. Comparison: `B/*capture*`, `B/bench`, and `P/tools/m5n` vs `vj spec`

| Artifact / Tool | Format & Purpose | Compatibility with `vj spec` |
|---|---|---|
| `B/capture-a.log` | CPU validation log for `.idx` indexer radix captures (`1047552-*.idx`). | Unrelated to draft training. |
| `B/pi-capture/` | `capture.js` / `offline.js` payload capture harness (logged `Connection error.: bad port`). | No hidden states or `.vjhs`/`.npz`. |
| `B/bench/*.taps` + `*.mtp` (27 pairs, `1.04 GB`) | `m5n_fast_capture.inc` chunks: `[u32 n][i32 ids[n]][f32 taps[6, n, 3072]]` (mixers `{3,12,21,22,32}` + post-norm `head_in`), paired with `255 × 24` MTP traces. Generated from `fast_cases.py`/`fast_controls.py`/`fast_public.py`. | **Incompatible format** (not `VJHS` or `ds41-dump-hidden/1` `.npz`). Needs a thin converter for format smoke/eval; too small/repetitive for real QAT. |
| `B/bench/*.f32` (51 files, `34.2 GB`) | `m5n_fast_offline.inc` teacher logit dumps: `640` rows (`4 × 160`) of `[u32 i][u32 t][f32 logits[262144]]` (`1,048,584` B/row) on `quality.{1..4}` at stop `249984`. | **Incompatible format** (not `VJLG v1`) and **unpaired** with `.taps`. |
| `B/bench/*.idx` (8 files, `227 MB`) | Indexer radix/score captures (`fast_index_capture.py`). | Unrelated to MTP training. |
| `B/bench/*.ids` (76 files) | Raw little-endian `i32` token sequences. | Token IDs only; no hidden states. |
| `P/tools/m5n/vj_m5n_engine.cpp` | Built-in `blk.40` MTP engine (`--spec mtp`). No `--dump-hidden` / `--dump-logits` / `VJHS` / `VJLG` flags exist. | Only `M5N_FAST_BENCH` build has `features` (`.taps`/`.mtp`) and `teacher` (`.f32`). |
| `P/tools/m5n/m5n_llama_taps.cpp` | CPU llama.cpp hook writing `.npy` (`attn_norm`, `l_out` 3-stream, `result_norm`). | Not ingested by `torchspec-vj`. |
| `P/tools/m5n/fast_drafts.py` | CPU evaluator of existing `mtp`, `eagle` (`eagle3_v10_crown.safetensors`), and `dflash` (`model.safetensors`) against `.taps`/`.mtp`. | Separate from `vj spec eval`; directly consumes `B/bench/*.taps`/`.mtp`. |

---

## 5. Offline Command Reference (Not Executed by Worker)

For reference only — parent handles any `vj` / training execution:

```bash
# Inspect registered fleet & presets (read-only)
vj spec fleet

# Standalone CPU smoke test on synthetic mtp_depth (NOT real Nano blk.40!)
torchspec-vj smoke --device cpu --algorithm mtp_depth --qat q8_0 --max-steps 2 \
  --hidden-size 32 --vocab-size 128 --seq-len 24 --block-size 3 --out <isolated_dir>

# Preflight once a valid OfflineDataset (matching descriptor) exists
vj spec preflight --engine nano --data <dataset_dir>

# Standalone manifest check created by this worker
VJ_ALLOW_GPU=0 /srv/dev/opt/venvs/rocm-kl-lora/bin/python -B \
  /srv/dev-bulk/builds/m5n/fast/agents/spec-helium/check_nano_captures.py \
  --self-test --out /srv/dev-bulk/builds/m5n/fast/agents/spec-helium/manifest_report.json
```

---

## 6. Standalone Manifest Check & Deliverables

Files created under `/srv/dev-bulk/builds/m5n/fast/agents/spec-helium/`:
- `check_nano_captures.py`: read-only validator for `.taps/.mtp` alignment/finiteness/norms, `.f32` row framing/meta, `.ids` range, and `vegajet_fleet.yaml` consistency, plus `--self-test` using synthetic valid/corrupted fixtures under `tmp/`.
- `manifest_report.json`: full structural JSON report (zero private user text).
- `manifest_check.log`: stdout/stderr verification log from `verified-build`.
- `RESULT.md`: this report.

Verification run (via `verified-build`, `PROTECTED.sha256` `1737/1737` OK, `rc=0`):
```
SELF_TEST PASS
TAPS valid=27/27 stops=[8192, 249984, 1047552] groups=9 unique_token_seqs=27 F32 valid=51/51 IDS valid=76/76 IDX=8 fleet_ok=False fleet_mismatches=3
2026-12-29T01:16:22Z	1737/1737	spec-helium-manifest-v2 build rc=0
```

---

## 7. Recommendation

1. **Do NOT launch real Nano depth-3 QAT training with current `torchspec-vegajet` or `B/bench` inputs.**
2. **Use existing `B/bench/*.taps` + `*.mtp` (27/27 valid) strictly for format/plumbing checks and offline draft acceptance eval** (via `fast_drafts.py`, or a thin `.taps -> OfflineDataset` smoke converter).
3. **Before any real Nano QAT run**, complete these prerequisites in an isolated lane (preserving `read_only_workspace: true`):
   - Fix `vegajet_fleet.yaml` `nano` constants (`hidden_size: 3072`, `vocab_size: 262144`, `aux_layer_ids: [40]`).
   - Add a real Nano `blk.40` draft adapter (NoPE MQA + DSA indexer + 512E latent shortcut MoE + `blk.40.*` loader/repacker) matching `Q8_0` and ggml `MXFP4` (`d = 2^(e-128)`), or restrict scope explicitly to an alternate standalone drafter.
   - Add anchor subsampling / chunked CE+L1 loss (and wire sparse top-k `target` logits + GGUF `output_norm.weight` loading when `prenorm=true`) so `V=262144` stays inside 24 GiB VRAM.
   - Capture a diverse, multi-hundred-sample English dataset paired with `last_hidden_states` and assistant-only `loss_mask`, plus verify losslessness against the actual Nano verifier (not dataset self-comparison).
