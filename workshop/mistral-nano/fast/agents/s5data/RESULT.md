# Track 5 Independent Audit: Nano `track1` Captures vs `B/bench/*.taps` & `*.mtp`

Worker: `s5data` (strictly offline, `VJ_ALLOW_GPU=0`, CPU-only, 1 thread, `torch.cuda.is_initialized() == False`, read-only on `P=/srv/dev/projects/m5n-fast`, `B=/srv/dev-bulk/builds/m5n/fast`, `R=/srv/dev-bulk/builds/m5n/release`, `/srv/dev-bulk/datasets/torchspec/nano-english/track1`, and `/srv/dev/projects/torchspec-vegajet`; no builds, no source changes, no training, no subagents, no network, no GPU/gpuq, zero token IDs or text emitted). No performance claims.

## VERDICT

- **Export & Alignment Integrity (`track1` vs `B/bench/*.taps` & `*.mtp`): `PASS`** (0 errors across all 27 pairs; bit-exact tensor, hash, `metadata.mtp`, and RLE mask agreement).
- **Native `blk.40` MTP Head Training Readiness on `track1`: `BLOCKED / NO-GO`** — existing captures are format/eval fixtures only:
  1. Only **3** distinct underlying workloads (`code`, `edit`, `prose`) and **9** exact prompt token sequences repeated across **3** context stops (`8192`, `249984`, `1047552`).
  2. **26/27** captures have **no** paired target logits; **1/27** (`249984-prose`) has only partial (`160/256`) paired target logits in `B/bench/249984-control.f32` slot `0`.
  3. **0** paired Concise captures/features exist anywhere under `track1`, `B/bench`, or `B`.
  4. `MTPDepthModel` (`span = T - k_depth - 1`) silently drops `r = 252, 253` at `d = 0` and `r = 253` at `d = 1`; `r = 254` lacks a tap for `last_verified_token`.
  5. `torchspec-vegajet` still uses the dense GQA/SwiGLU `MTPDepthDraftModel` stub with default `rms_norm_eps=1e-6` instead of Nano's `1e-5`, and `vegajet_fleet.yaml` still lists wrong `hidden_size`/`vocab_size`/`aux_layer_ids`.

## Deliverables (`/srv/dev-bulk/builds/m5n/fast/agents/s5data/`)

| File | Purpose |
|---|---|
| `verify_track1_alignment.py` | Independent CPU-only, single-thread verifier (no imports from `nano_spec_export.py` or `fast_drafts.py`). Re-parses raw `.taps`/`.mtp`, compares all 27 `track1` `.pt` tensors & metadata bit-for-bit, audits `MTPDepthModel` indexing, 18/9 split leakage, distinct questions, tap RMS vs GGUF norm weights, `B/bench/*.f32` & `truth.i32`, and Concise files. |
| `verify_track1_report.json` | Privacy-safe JSON audit output (zero tokens or text). |
| `verify_track1.log` | Verifier stdout summary (`AUDIT_ALIGNMENT_PASS=True errors=0 cuda_init=False`). |
| `RESULT.md` | This report. |

Command executed (`rc=0`, 23 s, zero GPU init):
```bash
VJ_ALLOW_GPU=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  /srv/dev/opt/venvs/rocm-kl-lora/bin/python -B \
  /srv/dev-bulk/builds/m5n/fast/agents/s5data/verify_track1_alignment.py \
  --report /srv/dev-bulk/builds/m5n/fast/agents/s5data/verify_track1_report.json \
  | tee /srv/dev-bulk/builds/m5n/fast/agents/s5data/verify_track1.log
```

## 1. Exact Position Alignment: Raw `.taps`/`.mtp` vs Native MTP vs `MTPDepthModel`

Audited sources:
- `P/tools/m5n/m5n_fast_capture.inc`
- `P/tools/m5n/m5n_fast_offline.inc`
- `P/tools/m5n/m5n_spec_engine.inc`
- `P/tools/m5n/vj_m5n_engine.cpp`
- `/srv/dev/projects/torchspec-vegajet/torchspec/vegajet/models/mtp_draft.py`

For each capture with `Q` prompt-suffix rows (`tokens[0..Q-1]`) and `255` captured continuation rows (`tokens[Q..Q+254]`), total stored length is `T = Q + 255`:
- `tokens[Q]` (`first`) is produced by target prefill from prompt row `Q - 1`.
- Raw `.mtp` row `r ∈ [0, 254]` has:
  - `abs_pos = stop + Q + r` (contiguous `+1` in all 27 captures).
  - `anchor = tokens[Q + r]` (exact match in all 27 captures).
  - `k=0` draft input = `(h_prev = head_in[Q + r - 1], tok = tokens[Q + r])`, predicting `tokens[Q + r + 1]`.
  - `verified_next = mtp[r, 23] = tokens[Q + r + 1]`, chaining `verified_next[:-1] == anchor[1:]` in all 27 captures.
  - **`r = 254`**: `verified_next[254]` (`last_verified_token`) is at sequence index `T = Q + 255`, which has **no** row in `.taps` (`has_last_verified_tap=False`).
- Every `track1` `.pt` sample matches its source verbatim:
  - `input_ids`: `[T]` `int64`, exact equality to `.taps` tokens (27/27).
  - `last_hidden_states`: `[T, 3072]` `float32`, bit-exact equality to `.taps[5]` (27/27).
  - `hidden_states`: `[T, 3072]` `float32`, bit-exact equality to **`.taps[5]` only** (`aux_tap_indices=[5]`, `aux_layer_ids=[40]`, 27/27; min max-abs-diff vs taps `0..4` is `75.77–146.37`). **Note:** `spec-export/RESULT.md` and `bench_dry_run_report.json` defaulted to `aux_tap_indices=[0,1,2,3,4]` (`[T, 15360]`, `bfloat16`, `mask_mode=continuation`), whereas `track1` was exported with `aux_tap_indices=[5]`, `float32`, `mask_mode=mtp_targets`.
  - `packed_loss_mask`: `f"{Q+1},254"` (`mask_mode="mtp_targets"`), unmasking indices `Q+1 .. T-1` (254 tokens = `verified_next[0..253]`).
  - `metadata.mtp`: exact match across all 15 fields (`abs_positions`, `anchor_tokens`, `verified_next_tokens`, `draft_tokens`, `draft_margins`, `draft_ms`, `accepted_len_k3/k7`, `accept_flags_k7`, `token_match_flags_k7`, `valid_target_mask_k7`, `by_depth_k3/k7`, `baseline_mean_accept_k3/k7`) (27/27).
  - `has_target_logits=False`, no `target` tensor present (27/27).

Mapping to `MTPDepthModel.forward` (`k_depth = 3`, `span = T - 4 = Q + 251`):

| Depth `d` | `in_toks` | `tgt_toks` | Valid slots (`mask=1`) | Covered `.mtp` target `r` | Differences vs native `.mtp` |
|---|---|---|---|---|---|
| `d=0` | `seq[pos+1]` | `seq[pos+2]` | **252** | `r = 0 .. 251` | Exact match to native `k=0` (`h_prev = last_hidden_states[Q-1+r]`, `in_toks = anchor[r]`, `tgt_toks = verified_next[r]`, `tgt_h = last_hidden_states[Q+r]`). **Drops `r = 252, 253`** due to `span = T - 4`; **`r = 254` un-tapped**. |
| `d=1` | `seq[pos+2]` | `seq[pos+3]` | **253** | `r = 0 .. 252` | Includes `1` prefill-seeded slot (`pos = Q-2`, starting at `d=0` predicting `first`). Teacher-forces ground-truth `in_toks` while feeding back draft hidden `h`; matches closed-loop native `.mtp` prefix only where `k=0` draft was accepted (`97–214` of `252` per capture). **Drops `r = 253`**. |
| `d=2` | `seq[pos+3]` | `seq[pos+4]` | **254** | `r = 0 .. 253` | Includes `2` prefill-seeded slots (`pos = Q-3, Q-2`). Teacher-forced `in_toks` + draft hidden `h`; matches closed-loop native `.mtp` prefix only where `k=0,1` drafts were accepted (`29–158` of `251` per capture). Covers all `254` masked targets. |

## 2. The 18/9 Split & Leakage Audit

- **`/srv/dev-bulk/datasets/torchspec/nano-english/track1/manifest.jsonl`:**
  - `train` (**18** samples): `code` (9, `wl-code-551a1fbcff`) + `prose` (9, `wl-prose-56cfb4de93`).
  - `eval` (**9** samples): `edit` (9, `wl-edit-37ceb6c201`).
  - Cross-split leakage counts: **0** on all 10 checks (`workload_id`, `workload_label`, `question_sha256`, `prefix{8,16,20,32}_sha256`, `full_sha256`, `cont_sha256`, `ngram12_jaccard >= 0.30`).
  - `max_cross_split_q_ngram12_jaccard = 0.0158`, `max_cross_split_q_unigram_jaccard = 0.0728`.
- **Discrepancy vs `B/agents/spec-export/bench_dry_run_report.json`:**
  - `spec-export`'s dry run (`eval_fraction=0.34, seed=0`) put `code` (9) in `eval` and `edit` + `prose` (18) in `train` (`max_cross_split_question_jaccard = 0.1304`). `track1` puts `edit` (9) in `eval`.

## 3. Distinct Questions Count

- **3** distinct underlying workload topics (`code`, `edit`, `prose`) / cluster IDs.
- **3** wrapper suites (`original`, `answer`, `public`) sharing near-identical prefixes within each workload:
  - `code`: `Q ∈ {42, 44, 66}`, common prefix `41–42` tokens, 12-gram Jaccard `0.5172–0.9394`.
  - `edit`: `Q ∈ {699, 701, 733}`, common prefix `698–699` tokens, 12-gram Jaccard `0.9476–0.9971`.
  - `prose`: `Q ∈ {33, 35, 60}`, common prefix `32–33` tokens, 12-gram Jaccard `0.4038–0.9167`.
- **9** distinct exact `question_sha256` token sequences (`3 workloads × 3 suites`), mapped 1:1 (identical across all 3 stops) to `B/bench/{code,edit,prose}.1.ids`, `answer-{code,edit,prose}.1.ids`, `public-{code,edit,prose}.1.ids` (with `prose.1.ids == quality.1.ids`).
- **27** distinct full sequences and continuations (different context documents at stops `8192`, `249984`, `1047552` cause greedy continuations to diverge, e.g. `first_diff_idx` in `0..33`, `exact_eq_of_256` in `0..71`).

## 4. Hidden Norm / Gain Semantics (Verified Against HIP Kernels & GGUF)

From `P/ops/kernels/m5n/vj_m5n_mix.hiph`, `vj_m5n_prefill_glue.hip`, `vj_m5n_mtp.hip`, `P/tools/m5n/vj_m5n_engine.cpp`, `m5n_spec_engine.inc`, and read-only header scan of `/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`:
- GGUF metadata: `general.architecture="nemochonk"`, `nemochonk.block_count=41`, `nemochonk.nextn_predict_layers=1`, `nemochonk.attention.layer_norm_rms_epsilon = 9.999999747378752e-06` (`1e-5f`). Both `vj_m5n_mix.hiph` and `vj_m5n_mtp.hip` hardcode **`1e-5f`**.
- **All 6 taps are post-RMSNorm (`eps=1e-5`) AND post-gamma gain multiplication** (not unit-RMS):

| Tap | Source (`m5n_fast_capture.inc`) | GGUF Norm Tensor | GGUF Weight RMS | `.taps` Median Row RMS (14,124 rows) | Min–Max Row RMS |
|---|---|---|---|---|---|
| 0 | `blk.3` mixer input (`s.h`) | `blk.3.attn_norm.weight` | `0.5545` | `0.6243` | `0.5314 – 0.7376` |
| 1 | `blk.12` mixer input (`s.h`) | `blk.12.attn_norm.weight` | `0.6429` | `0.6445` | `0.4928 – 0.7772` |
| 2 | `blk.21` mixer input (`s.h`) | `blk.21.attn_norm.weight` | `0.9561` | `0.9512` | `0.7843 – 1.2505` |
| 3 | `blk.22` mixer input (`s.h`) | `blk.22.attn_norm.weight` | `0.6708` | `0.6181` | `0.5018 – 0.7035` |
| 4 | `blk.32` mixer input (`s.h`) | `blk.32.attn_norm.weight` | `0.7232` | `0.6680` | `0.3966 – 0.7414` |
| 5 | `head_in(r[0])` (`blk.40` readout) | `output_norm.weight` | `1.9443` | `2.0948` | `1.1265 – 3.3286` |

- **Native `blk.40` double-norm path:**
  - `tap 5` (`head_in`) IS post-`output_norm.weight`, so `output.weight @ tap5` yields target logits directly -> `last_hidden_states_prenorm=False` is **correct**. Do **not** apply `output_norm.weight` a second time.
  - Inside `vj_m5n_mtp_front`, native `blk.40` takes post-`output_norm.weight` `head_in` (`tap 5`) as `h_prev` and applies `RMSNorm(eps=1e-5) * blk.40.nextn.hnorm.weight` (RMS `1.7161`, max `14.5`) alongside `RMSNorm(eps=1e-5) * blk.40.nextn.enorm.weight` (RMS `0.4565`), projects via `eh_proj`, runs `blk.40`, then applies `RMSNorm(eps=1e-5) * blk.40.nextn.shared_head_norm.weight` (RMS `2.3566`, max `5.65625`) before `output.weight`.
  - Earlier mixer taps `0..4` (`blk.3, 12, 21, 22, 32`) are **not** used by native `blk.40` (they are for EAGLE-3 / DFlash2).

## 5. Companion Target Logits (`B/bench/*.f32` & `truth.i32`) — Correction to `spec-export`

- Found **61** `*.f32` files in `B/bench/` (not 51 as noted in `spec-export/PREREQUISITES.md`), each `671,093,760` bytes (`4 × 160 × (2 + 262144) × 4`), keyed by `(i, t)` headers.
- `B/bench/truth.i32` (`[4, 160]`) corresponds to `quality.1 = prose.1.ids`, `quality.2 = code.2.ids`, `quality.3 = edit.3.ids`, `quality.4 = code.4.ids`.
- `B/bench/249984-control.f32` has sequential `(i, t)` headers and slot `0` argmax matches `truth.i32[0]` and `249984-prose` continuation for **160/160** steps (`.taps` rows `32..191`, predicting `tokens[33..192]`). (Batch `.f32` files such as `249984-batch-j2.f32` are interleaved by batch order, though keyed by `(i, t)`.)
- **26/27** captures have **no** paired `.f32` logits; `249984-prose` is missing steps `160..255` (`.taps` rows `192..287`).

## 6. Paired Concise Features Check

- `track1`: **0** Concise files or metadata fields.
- `B/bench`: **0** Concise captures/features.
- Under `B` (`/srv/dev-bulk/builds/m5n/fast`): **21** path hits matching `*concise*`, consisting solely of **18** copies of `long20_concise.co` (9,344-byte AMD GPU kernel code object) and **3** launcher scripts (`nano-swarm*-concise`, 4,308 bytes).
- **Zero paired Concise `.taps`/`.mtp`/`.pt` feature captures exist.**

## 7. What Must Be Regenerated to Train the Native `blk.40` Head

1. **Diverse English corpus** (not the 3 benchmark workloads): hundreds+ of strictly English multi-domain sequences (code, edit/agentic loops, reasoning, prose) with **strictly disjoint** workloads/questions across `train` and `eval`, plus **paired Concise-mode captures** if training for Concise serving.
2. **Paired hidden features:** post-`output_norm.weight` `head_in` (`tap 5`, `[T, 3072]`, `last_hidden_states_prenorm=False`) aligned to exact token IDs, including the row for the final verified token if supervising step `r = 254` (otherwise stop `input_ids` at `T` and mask `r = 254`). Early mixer taps `0..4` are unnecessary for native `blk.40`.
3. **Paired sparse top-k target logits** (e.g., top-64 logprobs/logits aligned row-for-row with supervised target positions), avoiding the missing-logit gap (26/27 missing, `249984-prose` missing 160..255) and full-vocab `[B, span, 262144]` FP32 materialization.
4. **Optional but important:** fix `MTPDepthModel` span/end indexing (don't drop last 2 `d=0` / 1 `d=1` slots), set `rms_norm_eps=1e-5`, replace `MTPDepthDraftModel` stub with real `blk.40` architecture + `shared_head_norm`, wire sparse target logits in `trainer.py`, and fix `vegajet_fleet.yaml` (`hidden_size=3072`, `vocab_size=262144`, `aux_layer_ids=[40]`).

Audit complete. Ready to stop.
