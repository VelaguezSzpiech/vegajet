---
name: machine-layout
description: "Use when choosing where files go on this workstation, checking disk or mount state, or diagnosing a missing drive; reads the auto-generated /var/lib/machine-layout/state.md and enforces the active-model, test-model and coding storage policy."
---

# Machine layout

This workstation keeps a machine-generated storage map at `/var/lib/machine-layout/state.md`.

## Read first

1. Read `/var/lib/machine-layout/state.md`.
2. If it is older than ~15 minutes or a mount looks wrong, run `sudo machine-layout` and read it again.

## Policy

- Active AI models: `$MNT/ai-active` (`~/AI`), NTFS.
- Test/download/evaluation models: `$MNT/ai-test` (`~/AI-test`), NTFS.
- Coding projects: `$MNT/coding/projects` (`~/code`), ext4.
- Docker data-root: `$MNT/coding/docker`; never move it off this mount.
- Never place model files or Docker data on `/` or `/home`.

## Verify

- `findmnt $MNT/ai-active $MNT/ai-test $MNT/coding`
- `lsblk -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINT`
- `gio mount -l` for the file-manager names.
- Docker: `sudo docker info --format '{{.DockerRootDir}} {{.Driver}} {{.ContainersRunning}}'`

## Refresh mechanism

- `/usr/local/sbin/machine-layout` writes the state file.
- `machine-layout.timer` runs it at boot and every 5 minutes.
- `/etc/udev/rules.d/90-machine-layout.rules` triggers it on block-device add/change/remove.
- Mounts come from `/etc/fstab` (UUID-based), so they survive reboots; `x-gvfs-show`/`x-gvfs-name` keep the friendly names in This PC.
