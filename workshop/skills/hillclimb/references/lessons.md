# Measured lessons
Kept current by `scripts/maintain.py`, newest last, each with its evidence. Unreviewed: check the evidence before relying on a line.
- Round 1 kept `fast` (combined solo conv, recurrence, latent opening, and attention): gain 0.302076, stderr 0.0, 16 s. Evidence: `/srv/dev-bulk/builds/m5n/fast/flow-1/log.jsonl`.
- Round 1 rejected `turbo` (INT8 target full row and latent exchanges with separate native MTP cells, frozen index, no tail pruning): candidate was not exact. Evidence: `/srv/dev-bulk/builds/m5n/fast/flow-2c/log.jsonl`.
- Round 1 kept `pathb` (S8 crossover, fused dense collapse and regroup 1M score, frozen 16K): gain 0.137181, stderr 0.0, 14 s. Evidence: `/srv/dev-bulk/builds/m5n/fast/flow-bpath/log.jsonl`.
- 2026-12-29 swarm4 rounds 1–4 (`q8`, `turbo0`, `turbo`, `max`) failed with `card48_vrmem1=110`; rounds 5–8 failed with the same `AssertionError` signature after 1641 s. Neither batch produced candidate results. Evidence: `/srv/dev-bulk/builds/m5n/fast/swarm4/flow/log.jsonl`.
