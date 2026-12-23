# Stage 3: measure before healing

Use the [shared DS41 paths](../mri/README.md#set-paths-once). Reports and checkpoints go to `VJ_STAGE3_WORK` (default: `$VJ_SWARM_ROOT/stage3`), never beside the scripts.

## Compare first

```bash
python3 tools/stage3/fast_kld_report.py --ref teacher_16.vjlg \
  --cand D=D.vjlg --cand GIGA=GIGA.vjlg --baseline D
bash tools/stage3/run_post_giga_eval_and_heal.sh --mode compare \
  --reports D.json E.json GIGA.json
```

KLD uses NumPy and full-vocabulary logits. Eval50 measures pass@1 on 50 original tasks, not an official benchmark. Run `eval50_openai.py --recipe E --model ds41` against an already loaded local server. The wrapper's `--mode eval50` also checks the GIGA marker and resident state. Python answers require bubblewrap, `prlimit` and a Linux multiarch system Python; there is no unsandboxed fallback.

## Plan a GIGA repair

```bash
bash tools/stage3/run_post_giga_eval_and_heal.sh --mode heal-giga --dry-run
```

- Use a fresh private workspace per recipe, with at least 192 GiB free for repacking. Set `VJ_STAGE3_PYTHON` to an absolute Python 3.11+ executable with PyTorch (ROCm 6.3 for GPU), NumPy, safetensors, tokenizers and SymPy.
- Supply the original `run_stage3_resumable/` calibration, `super_experts_ds41_1214.json`, pinned GIGA mask and `mtp_keep44_optimal.{json,vjscore}` under `VJ_SWARM_ROOT`. Receipts must match the installed paths and packer. Q3 uses `build-gpu/vj_fp8_pack`; FITQ uses `build-fitq-gpu/vj_fp8_pack`.
- `run_stage3b_gpu.sh --self-test` runs CPU fixtures. For live healing, the coordinator needs a trusted queue, heartbeat, card IDs, an approved no-argument `GUARD` and explicit certification, owner and GPU approvals. Repacking stays on the host unless `--fitq-gpu` is requested.

Resume with `--from STAGE` only after checking the previous drain. `heal/pack` is a candidate: certify it independently before serving.
