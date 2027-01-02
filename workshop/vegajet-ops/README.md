# vegajet-ops: one place to save the VegaJet work

| Command | What it does |
|---|---|
| `./backup.sh` | commits tools, notes and scripts to local Git, then backs up everything except models |
| `./backup.sh check` | verifies the backup and restores a sample |
| `./save.py` | only the Git part |
| `./save.py --list` | shows what would be committed |

- Backup folder: `/srv/ai/hot/LocalAI/vegajet-backup` (INTENSO drive), key in `key.txt` beside it, copy in `~/.config/vegajet-backup`. The key does not protect against theft.
- When `/srv/backup` exists: `VEGAJET_BACKUP=/srv/backup/vegajet ./backup.sh`
- Not backed up: models, files over 64 MB, simulator traces (5.8 GB), one root-only queue file.
- Nothing is pushed to GitHub.

## vj: one workflow for all engines

`vj` without arguments shows every command. The order of work is the same for each engine:

1. `vj status`, then `vj next ENGINE LANE`
2. measure the whole step, rank the gaps, look the idea up, prove it on the CPU
3. `vj run ENGINE LANE NAME -d "..." -p PROOF -- COMMAND`
4. `vj explain ...` after a failure, otherwise note the result; then `vj save`

| File | Purpose |
|---|---|
| `check.py` | fail-closed pre-queue checks (`strict_gate_hsaco` + `gpuq` hold-stop), also called by `card.sh` and `ab.sh` |
| `ceiling.py` | 5-minute ceiling ablation gate before writing new kernels (`vj ceiling`) |
| `heat_guard.py` | unified `mem` + `junction` + Card 48 `VrMem1` thermal guard (`vj heat-guard`, owner-approved `88/71 °C` baseline) |
| `warm_arms.py` | single-load multi-arm runner (`vj warm-arms`) |
| `dispatch_gate.py` | per-`(shape, M)` auto-dispatch & token-parity/KL quality gate (`vj dispatch-gate`) |
| `factory.py` | async CPU candidate factory -> 3-card batch drain queue wired to `climb.py` (`vj factory`) |
| `replay_suite.py` | real-life English single + swarm replay scorecard (thermal-pause effective tok/s) & Pareto auto-dispatch (`vj suite`) |
| `sweep.py` | zero-token deterministic parameter/schedule sweeper (`grid|lhs|random|coord`, `vj sweep`) |
| `climb_init.py` + `profiles/` | one-file model onboarding (`profiles/*.json|.yaml` -> full hillclimb flow, `vj climb-init`) |
| `playbook.py` + `playbooks.json` | cross-model proven win registry & Auto-MRI next-target diff (`vj playbook`) |
| `kb.py` | SQLite FTS5 institutional memory harvester, dead-end blocker & 40-line briefing (`vj kb`) |
| `engines.json` | where each engine lives; a new engine is one more entry |
| `runs/` | run lists, logs and causes for Qwen4 and Nano; simulator accuracy per version |
| `tests/` | `test_vj.py`, `test_card.py`, `test_shapes.py`, `test_fastloop_desilo.py`, `test_sim_heat_ceiling.py` (all CPU-only) |
| `backup.sh` / `save.py` | commits tools/notes (`REAL_HOME`-safe) and backs up all Git histories (incl. `torchspec-vegajet`, `vegajet-spine`) to INTENSO |
