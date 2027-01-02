# Stage 3 Disk & ROCm 6.3 gfx906 Venv Prep — Result

Date: 2026-12-19 (offline worker)
Scope: Two safe offline prep tasks per `docs/stage3-roadmaps/plan_1_deepseek_v41_finish_and_iq_recovery.md`.
Hard rules respected: no `/dev/kfd` open, no `gpuq`, no `vj_fp8_pack`, no `/srv/backup` deletion, no writes to `/srv/dev-bulk/vj-ds41-swarm/repo`.

---

## Task 1 — `/srv/dev-bulk` Cleanup (COMPLETE)

### Before / After
Before:
```
$ df -h /srv/dev-bulk
Filesystem      Size  Used Avail Use% Mounted on
/dev/sdb1       229G  222G  6.6G  98% /srv/dev-bulk
```
After authorized removals:
```
$ df -h /srv/dev-bulk
Filesystem      Size  Used Avail Use% Mounted on
/dev/sdb1       229G   96G  133G  42% /srv/dev-bulk
```
- `du -sh` pre-check sizes: `builds/vj-raw-1212-230606` 43G, `builds/vj-product-8h-20261213-1125Z` 27G, `builds/vj-r2-1212-161834` 19G, `models/flint-q8` 40G (nominal sum 129G).
- Net `df` change: used 222G → 96G, available 6.6G → 133G.

### Removed (only the four authorized paths)
- `/srv/dev-bulk/builds/vj-raw-1212-230606` (43G)
- `/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z` (27G)
- `/srv/dev-bulk/builds/vj-r2-1212-161834` (19G)
- `/srv/dev-bulk/models/flint-q8` (40G)

Final absence check:
```
absent /srv/dev-bulk/builds/vj-raw-1212-230606
absent /srv/dev-bulk/builds/vj-product-8h-20261213-1125Z
absent /srv/dev-bulk/builds/vj-r2-1212-161834
absent /srv/dev-bulk/models/flint-q8
```

### Reference / Symlink Audit Before Deletion
- No symlinks in `/srv/dev-bulk/vj-ds41-swarm` were found pointing into any of the four target paths.
- No process cwd was inside any target path (`/proc/*/cwd` check).
- Active non-log/non-artifact references to `vj-raw-1212-230606` were found only as stale hard-coded default `hsaco-dir` / `EXP` paths in copied test/diagnostic sources and gate tools inside `vj-ds41-swarm` (e.g. `w72_*`, `w73_*`, `w79_*`, `w75_*`, `lanes/*`, `tools/vj_strict_gate.py`, `vj_mri_kernel.py`). These source files were left untouched. References to `vj-product-8h-20261213-1125Z` appeared in `*.txt` artifact listings / logs only. The roadmap document also lists all four obsolete paths intentionally.

### Preserved Mandatory Docs (copied before removal)
- Source `/srv/dev-bulk/builds/vj-raw-1212-230606/continuation24/neon/genesis-exp/OPTIMIZATION-LEDGER-2026-12-14.md`
  → `/srv/dev-bulk/vj-ds41-swarm/docs/OPTIMIZATION-LEDGER-2026-12-14.md`
  sha256 (source == destination): `3defaa4a9116dd0d96191ec206bc63aaf9be1003f1927b6f8c12ce721e728bda`
- Source `/srv/dev-bulk/builds/vj-raw-1212-230606/continuation24/neon/genesis-exp/docs/MI50-LARGE-MODEL-RUNBOOK.md`
  → `/srv/dev-bulk/vj-ds41-swarm/docs/MI50-LARGE-MODEL-RUNBOOK.md`
  sha256 (source == destination): `54d39ead841605c5612404f70b44ffafff371e3320c2a85c02a038c6424ca436`

### Strictly Preserved Paths (verified present after cleanup)
- `/srv/dev-bulk/vj-ds41-swarm/` (27G; untouched; docs added only)
- `/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus/`
- `/srv/dev-bulk/builds/vj-ds41-1214/w25-rolling-razor-scorer/`
- `/srv/dev-bulk/builds/vj-ds41-1214/DS41-1214-MEMORY.md`
- `/srv/dev-bulk/builds/vj-ds41-1214/calibrated_ds41_sim.py`

---

## Task 2 — Isolated ROCm 6.3 gfx906 Venv (COMPLETE, CPU-only verified)

### Location & Disk
- Venv: `$MNT/coding/opt/venvs/rocm-kl-lora`
- Python: `/usr/bin/python3.12` (3.12.3), created with `uv venv`
- Venv size after install/cache cleanup: 23G
- `$MNT/coding` before: `234G total, 57G used, 166G available (26%)`
- `$MNT/coding` after: `234G total, 79G used, 144G available (36%)`
- Temporary uv cache `$MNT/coding/opt/venvs/.uv-cache-tmp` removed after install.

### Installed Stack
Selected framework: **`torch==2.8.0+rocm6.3`** cp312 official PyTorch ROCm 6.3 wheel (`https://download.pytorch.org/whl/rocm6.3`), chosen as the official ROCm 6.3 wheel documented externally as shipping gfx906 kernels (also verified locally via bundled `*gfx906*` ROCm artifacts; see below).

Verified installed versions (exact):
- `torch 2.8.0+rocm6.3` (`torch.version.hip = 6.3.42131-fa1d09cbd`)
- `peft 0.22.0`
- `safetensors 0.8.0`
- `transformers 5.27.1`
- `accelerate 1.16.0`
- `numpy 2.5.5`
- plus resolved dependencies (`pytorch-triton-rocm 3.4.0`, `tokenizers 0.23.3`, `huggingface-hub 2.8.0`, `pydantic 2.14.4`, etc.; full list in `pip_list.txt`).

Install/verification logs in this directory:
- `venv_create.log`
- `torch_install.log`
- `deps_install.log`
- `pip_list.txt`
- `import_check.txt`

### Offline CPU Import Verification (fresh, no GPU init)
Command:
```
$MNT/coding/opt/venvs/rocm-kl-lora/bin/python -c "import torch, peft, safetensors; print(torch.__version__, torch.version.hip)"
```
Output:
```
2.8.0+rocm6.3 6.3.42131-fa1d09cbd
```
Additional checks:
- `import torch; torch.cuda.is_initialized()` → `False`
- Full package imports succeeded: `torch`, `peft`, `safetensors`, `transformers`, `accelerate`, `numpy`.
- gfx906 presence verified offline in wheel artifacts:
  - 156 files matching `*gfx906*` under `.../site-packages/torch/lib` (including `rocblas/library/TensileLibrary*_gfx906*` and `-gfx906-xnack-*.hsaco`).
  - `libtorch_hip.so` contains 3 `gfx906` string references.
- No `/dev/kfd` access, no `gpuq`, and **no GPU smoke test was run** (per instruction). Live one-card matmul / attention fwd+bwd test remains for the coordinator via `gpuq`.

---

## Notes / Follow-ups
1. Stale hard-coded paths in copied worker test/gate sources still reference deleted `/srv/dev-bulk/builds/vj-raw-1212-230606/.../genesis-exp`; if any of those tools are executed, they will need their `EXP`/`hsaco-dir` defaults repointed to a current build tree.
2. Before KL-LoRA training, run a sanctioned one-card tiny matmul + attention backward smoke test using this venv; keep attention chunks at 2–4K per the roadmap note for gfx906 packet-format safety.
3. The venv includes the wheel-bundled ROCm 6.3 libs; host `/opt/rocm-6.4.1` and `$MNT/coding/opt/rocblas-gfx906-tensile-6.3` were left untouched.
