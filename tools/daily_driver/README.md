# DS41 daily driver

[Configure the paths and guard](../mri/README.md#set-paths-once), then preview the server. `auto` prefers a marked GIGA pack and otherwise selects Recipe E.

```bash
tools/daily_driver/vegajet-ds41 --dry-run
tools/daily_driver/install_daily_driver.sh --dry-run
```

The installer checks `vegajet-local` in the existing Pi profile. `--execute` installs a launcher in `~/.local/bin`; keep this checkout in place. Live use requires a trusted queue on PATH, a monitored guard directory, card IDs and an absolute `GUARD` executable. Wait for `READY`. On shutdown, let the server drain.

**Move a pack:** `migrate_ds41_to_single_m2.sh --target /path/to/mount` previews a verified copy to a separate mounted volume. Review `--help` before executing. It never switches the active model.

**Quarantine old files:** `cleanup_after_giga.sh` previews an owned `VJ_CLEANUP_PLAN` (default `$VJ_SWARM_ROOT/cleanup.plan`). Each row is `model|scratch ALLOCATED_BYTES RELATIVE_PATH`. Use `du -sx -B1` for the size. Model paths are the Recipe D, Recipe E or MTP overlay directory name under `VJ_MODEL_ROOT`; scratch paths are CMake build directories under `VJ_SWARM_ROOT`. Pin the corresponding mountpoints with `VJ_MODEL_MOUNT` and `VJ_SWARM_MOUNT`.

Only after cutover and with all users stopped, `--execute --confirm-giga-verified` renames reviewed directories to hidden siblings. Save the restore commands. Nothing is deleted and no space is freed by renaming.
