# DS41 MRI and live certification

Start with a saved bench run. No server or GPU is needed for either command.

```bash
bash tools/mri/pre_gpu_armor.sh --self-test
python3 tools/mri/fast_hot_bench.py parse /path/to/bench-run
```

The parser reads `server.log` and `rpc_results.jsonl`. Find `MRI_BOARD.md` and the raw records in `$VJ_SWARM_ROOT/mri`. Use Python 3.11+ on Linux.

## Set paths once

Use absolute paths. `VJ_REPO_ROOT` defaults to this checkout. `VJ_SWARM_ROOT` is private state, not another checkout; it defaults to `~/.local/state/vegajet-ds41`.

| Setting | Default | Contents |
|---|---|---|
| `VJ_MODEL_ROOT` | `$VJ_SWARM_ROOT/packs` | Recipe and GIGA pack directories |
| `VJ_SOURCE_DIR` | `$VJ_MODEL_ROOT/source` | Original checkpoint and tokenizer |
| `VJ_ENGRAM_DIR` | `$VJ_MODEL_ROOT/engram` | Engram backing shards |
| `VJ_GUARD_DIR` | `$VJ_SWARM_ROOT/run` | Owner heartbeat, latches and shared cooldown |

## Pick the check

- **Pack identity:** `release_gate.py PACK HSACO_DIR BINARY q3` (or `fitq-t3`). FITQ also needs `model.fitq_t3_6248_pinned.vjscore` in the state root.
- **Quality or speed:** `certify_giga_live.py` keeps `kld` and `speed-and-1m` separate. KLD needs NumPy, pinned `D.vjlg`, `teacher_16.vjlg` and both `.jsonl` sidecars in the state root. `--self-test` uses only the D pair.
- **Flag promotion:** `ab_promote_flags.py --plan` reads `run04_recipe_e_1m_m12_clean/` there. For another reviewed Recipe E baseline, pin `pins.json` with `VJ_AB_PINS_SHA256`. It maps `launch.json`, `rpc_results.jsonl`, `server.log` and `vegajet` to their approved SHA-256 digests. The scoreboard never edits the launcher.

**Live runs are operator-only.** Use a trusted PATH, monitored TP3 lease and approved guard. Set `VJ_CARD_BDFS` to the three distinct, comma-separated full PCI IDs for ranks 0–2. Card-48 armor checks all three. Initialize `--mark-end` only after confirming idle, then wait 40 seconds. Never reset `PENDING` on an uncertain drain. The hot bench relies on your external guard for admission.

For daily use, preview `tools/daily_driver/vegajet-ds41 --dry-run`. The installer checks the Pi profile without editing it; the installed command points back to this checkout.
