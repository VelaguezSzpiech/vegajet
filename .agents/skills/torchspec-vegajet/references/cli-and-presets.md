# TorchSpec-VegaJet CLI & Presets Reference

Repo: `/srv/dev/projects/torchspec-vegajet` (branch `vegajet`, symlink `/srv/ai/projects/torchspec-vegajet`).
Venv: `/srv/dev/opt/venvs/rocm-kl-lora` (PyTorch 2.8+ROCm 6.3, Transformers 5.27).
Docs: `/srv/dev/projects/torchspec-vegajet/AUDIT.md`, `README.vegajet.md`, `docs/VEGAJET_CAPTURE_CONTRACT.md`.

## Baked-In TorchSpec v2 English Presets
| Engine | Preset | Key Settings | Deployed Output |
|---|---|---|---|
| `hy41` | `hy41_dfly21_english` | 512 anchors, 6 ep, linear decay, exact ggml `q8_0` QAT | Drop-in `dfly2.1-q8_0.safetensors` (`--draft-q8`) |
| `ds41` | `ds41_dspark_english` / `ds41_dspark_q2_english` | 512 anchors, 4–6 ep, linear decay, `10×` Expert LR (never ≥20×), `fp8_e4m3_e8m0` + `w4_g32`/`vj_q2_dot8` | 23-plane `VEGAJET_DSPARK_DRAFT_OVERLAY` safetensors |
| `qwen4` | `qwen4_dflash2_english` | 512 anchors, 10 ep, linear decay, `q8_0` QAT, YaRN RoPE fix (N ≤ 8 interactive) | DFlash2 serving safetensors |
| `nano` | `mtp_depth3_english` | Pure-PyTorch depth-3 unrolled MTP (`read_only_workspace: true`, never auto-deployed) | Isolated safetensors only |

## End-to-End Commands (`vj spec` or `torchspec-vj`)
```bash
vj spec fleet
vj spec preflight --engine hy41 --data /srv/dev-bulk/datasets/torchspec/hy41-en
vj spec capture --engine ds41 --npz /path/to/*.npz --out /srv/dev-bulk/datasets/torchspec/ds41-en
vj spec capture --generate-english-corpus /srv/dev-bulk/datasets/torchspec/en_200.jsonl --num-samples 200
vj spec train --engine hy41 --data /srv/dev-bulk/datasets/torchspec/hy41-en --out /srv/dev-bulk/builds/torchspec-vegajet/hy41-r1 --gpuq
vj spec train --engine ds41 --data <fresh_ds> --load-path <prev_final> --continual --out <out_r2> --gpuq
vj spec repack --format hy41_dfly21_q8 --src <model.safetensors> --dst <dfly2.1-q8_0.safetensors> --verify
vj spec eval --mode offline --algorithm dfly21 --base <base> --cand <cand> --data <eval_ds>
vj spec loop --engine hy41 --data <ds> --out /srv/dev-bulk/builds/torchspec-vegajet/runs/hy41
vj spec bundle --export --data <ds> --config <train_config.json> --out /srv/dev-bulk/builds/torchspec-vegajet/burst.tar.gz
```
MI50 Card-0 smoke test: `/srv/dev/projects/torchspec-vegajet/scripts/mi50_smoke_test.py` (via `gpuq run --cards any`).
