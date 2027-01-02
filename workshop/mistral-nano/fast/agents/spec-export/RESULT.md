# Mistral 5 Nano Offline English Spec-Dataset Converter (`spec-export`)

Worker: `spec-export` (strictly offline, `VJ_ALLOW_GPU=0`, `OMP_NUM_THREADS=1`, CPU-only, read-only on `P`, `B`, `R`, and `/srv/dev/projects/torchspec-vegajet`; no subagents, network, GPU, `gpuq`, CMake, installs, live edits, or fleet edits; zero private tokens or text printed). No performance claims.

## 1. Deliverables (`/srv/dev-bulk/builds/m5n/fast/agents/spec-export/`)

| File | Purpose |
|---|---|
| `nano_spec_export.py` | Standalone CPU Python converter (`m5n-fast` `.taps` + `.mtp` -> TorchSpec `OfflineDataset` v1 `pt` or pure-numpy `.npz`). Supports `--dry-run`, strict position/tap alignment checks, English filtering via read-only `tekken.json`, connected-component workload clustering across context lengths and wrapper suites, leakage auditing (`--fail-on-leakage`), explicit `--out` enforcement, and zero private token/text output. |
| `test_nano_spec_export.py` | CPU-only unit & integration test suite using small synthetic fixtures strictly under `./tmp`. Runs under both `/usr/bin/python3` (verifies zero `torch` import) and `/srv/dev/opt/venvs/rocm-kl-lora/bin/python` (verifies real `OfflineDataset` round-trip). |
| `PREREQUISITES.md` | Software, dataset, `torchspec-vegajet` blockers (from `spec-helium/RESULT.md`), unpaired `.f32` status, `mask_mode` semantics, and `numba` import note for `torchspec.data.utils`. |
| `bench_dry_run_report.json` | Privacy-safe structural `--dry-run` report over all 27 `B/bench/*.taps` + `*.mtp` pairs (zero private tokens/text, zero `torch` import). |
| `test_cpu_pure.log` | Verification log from `verified-build` (`spec-export-test-cpu`). |
| `test_offline_pt.log` | Verification log from `verified-build` (`spec-export-test-pt-v2`). |
| `bench_dry_run.log` | Verification log from `verified-build` (`spec-export-bench-dryrun`). |
| `smoke_2samples.log` | Verification log from `verified-build` (`spec-export-smoke-2samples` and `spec-export-smoke-verify`). |
| `tmp/smoke_2samples_pt/` | Temporary 2-sample real `OfflineDataset` smoke output (`8192-code`, `8192-prose`, `bfloat16`, isolated inside `tmp/`). |

## 2. Key Design & Alignment Guarantees

- **True Nano position/tap alignment (verified against `m5n_fast_offline.inc`, `m5n_fast_capture.inc`, `fast_drafts.py`, and `MTPDepthModel.forward`):**
  - `.taps` holds `T = question_rows + 255` tokens and `[6, T, 3072]` float32 features (`[0..4]` = normalized mixer inputs at blocks `[3, 12, 21, 22, 32]`; `[5]` = post-norm `head_in` readout `blk.40`, so `last_hidden_states_prenorm=False`).
  - Default export stores `input_ids: [T]`, `hidden_states: [T, 5*3072]` (taps `0..4`), `last_hidden_states: [T, 3072]` (tap `5`).
  - Omits any pair with shifted `abs_pos`, anchor mismatch (`mtp[:,1] != tokens[-255:]`), broken chain (`mtp[:-1,23] != mtp[1:,1]`), non-contiguous positions, `MTPDepthModel` `d={0,1,2}` indexing mismatch, non-finite/zero-norm taps, truncated/trailing bytes, out-of-range tokens, negative margins, non-positive timings, or missing `.mtp`.
- **No synthesized states or logits:**
  - `input_ids` stops at length `T` so every token has a real captured hidden state.
  - Final verified token `mtp[-1,23]` is preserved in metadata (`last_verified_token`) with `has_last_verified_tap=False`.
  - No `target` logits tensor is written (`has_target_logits=False`). Existing `B/bench/*.f32` dumps (`quality.{1..4}`, `stop=249984`) remain unpaired.
- **Real captured draft tokens, labels, mask, and metadata preserved:**
  - `metadata["mtp"]` retains all `255` `abs_positions`, `anchor_tokens`, `draft_tokens [255][7]`, `draft_margins [255][7]`, `draft_ms [255][7]`, `verified_next_tokens [255]`, `accepted_len_k7`, `accepted_len_k3`, `accept_flags_k7`, `token_match_flags_k7`, `valid_target_mask_k7`, `by_depth_k7`, `by_depth_k3`, and baseline means.
  - Canonical TorchSpec RLE `packed_loss_mask` supports `--mask-mode continuation` (`f"{Q},255"`, default) and `--mask-mode mtp_targets` (`f"{Q+1},254"`, excluding prefill token `first`).
- **Strictly English filtering (privacy-safe):**
  - Uses read-only `/srv/dev-bulk/builds/m5n/engine/work/tekken.json` (fails closed when missing unless `--allow-no-tokenizer` or `--english-filter off` is passed).
  - Checks question, continuation, and combined text for non-Latin scripts, Latin ratio (`>= 0.92`, matching `torchspec/vegajet/capture.py` so minor math symbols in English proofs pass), foreign stopword dominance, and explicit language tags. Only numeric/boolean status fields are emitted.
- **Disjoint workload splitting & leakage audit:**
  - Union-Find clusters records across all context stops and wrapper suites (`original`, `answer`, `public`) by `question_sha256`, `question_prefix_sha256`, `workload_label` (unless `--no-group-by-workload-label`), and question token n-gram Jaccard (`>= 0.50`).
  - Splits strictly by cluster (single-cluster inputs stay in `train` with warning `single_cluster_no_eval`).
  - Always audits cross-split leakage across cluster ID, workload label, exact question, question prefix, full sequence, and question n-gram Jaccard (`>= 0.30`). `--fail-on-leakage` exits `rc=2` and writes no dataset.
- **Explicit destination safety & CPU-only execution:**
  - Requires explicit `--out` (unless `--dry-run`); refuses `P`, `R`, `B/bench`, `B/agents/spec-helium`, `/srv/dev/projects/torchspec-vegajet`, and non-empty directories without `--overwrite`.
  - Forces `VJ_ALLOW_GPU=0`, `CUDA_VISIBLE_DEVICES=""`, `HIP_VISIBLE_DEVICES=""`, `ROCR_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`. `dry-run` and `npz` backend never import `torch`; `offline-pt` imports `torch` lazily on CPU and asserts `not torch.cuda.is_initialized()`.

## 3. Verification (All via `bash "$B/verified-build"`, `PROTECTED.sha256` `1737/1737` OK)

| Run Label | Command Scope | Result |
|---|---|---|
| `spec-export-test-cpu` | `test_nano_spec_export.py` under `/usr/bin/python3` | `Ran 7 tests in 0.096s — OK (skipped=1)` (`offline-pt` skipped: no `torch` in system python), `1737/1737`, `rc=0`. |
| `spec-export-test-pt-v2` | `test_nano_spec_export.py` under `rocm-kl-lora` venv python | `Ran 7 tests in 2.523s — OK` (0 skipped; `OfflineDataset` round-trip verified, `torch.cuda.is_initialized()==False`), `1737/1737`, `rc=0`. |
| `spec-export-bench-dryrun` | `nano_spec_export.py --input $B/bench --dry-run --fail-on-leakage` (`/usr/bin/python3`) | `accepted=27 omitted=0 workloads=3 train=18 eval=9 leakage=False written=0 torch_imported=False rc=0` (`max_cross_split_question_jaccard=0.1304`, all 7 leakage counts `0`), `1737/1737`. |
| `spec-export-smoke-2samples` | `nano_spec_export.py --input 8192-code.taps 8192-prose.taps --out tmp/smoke_2samples_pt --backend offline-pt --dtype bfloat16 --eval-fraction 0.5 --fail-on-leakage` | `accepted=2 omitted=0 workloads=2 train=1 eval=1 leakage=False written=2 torch_imported=True rc=0`, `1737/1737`. |
| `spec-export-smoke-verify` | Load `tmp/smoke_2samples_pt` via `OfflineDataset` & compare verbatim against `fast_drafts.py:read_trace` + `lengths` and `MTPDepthModel` `d={0,1,2}` indexing | `8192-prose` (`train`, `T=288`, `q=33`, `mask=33,255`, `mean_acc_k3=1.1804`, `mean_acc_k7=1.3843`), `8192-code` (`eval`, `T=297`, `q=42`, `mask=42,255`, `mean_acc_k3=1.4706`, `mean_acc_k7=1.7608`), `SMOKE_VERIFY_PASS checked=2 torch_cuda_initialized=False`, `1737/1737`, `rc=0`. |

Note on `torchspec` imports in `rocm-kl-lora`: `torchspec.offline.dataset` = OK, `torchspec.vegajet.trainer` = OK, `torchspec.data.utils` = `ModuleNotFoundError: No module named 'numba'` (recorded in `PREREQUISITES.md`; no installs performed).

## 4. Example Future Invocation (Not Executed to Any Live Path)

```bash
VJ_ALLOW_GPU=0 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
  /srv/dev/opt/venvs/rocm-kl-lora/bin/python -B \
  /srv/dev-bulk/builds/m5n/fast/agents/spec-export/nano_spec_export.py \
  --input <taps_dir_or_files> \
  --out <explicit_destination_dir> \
  --backend offline-pt \
  --dtype bfloat16 \
  --mask-mode continuation \
  --eval-fraction 0.34 \
  --fail-on-leakage
```

Ready to stop.
