---
name: serve-local-engine-through-gpuq
description: "[quote removed]"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Serve a local engine through the gpuq broker

Use when a local engine's systemd --user unit will not come up, or when wiring a
broker-gated engine into an agent client's model picker.

## Symptom → cause

**A. Unit starts, never healthy, VRAM stays at idle baseline.**
The launcher requires `GPUQ_TOKEN`; the user manager does not inherit it, so the launcher
refuses ("No GPU window") and the unit idles. Cards look idle the whole time, so it reads
like a queue delay.

**B. `.../run_flint.sh: line N: $HOME/.local/bin/gpuq: No such file or directory`.**
Not a missing file: `gpuq` is `#!/usr/bin/env python3` and works under a clean env. It is
the unit's PATH/interpreter resolution. Confirm with:

```bash
env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=$HOME \
  ~/.local/bin/gpuq status
```

## Fix

1. Drop-in `~/.config/systemd/user/<unit>.d/40-gpuq-path.conf`:

```ini
[Service]
Environment=PATH=$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
Environment=GPUQ=$HOME/.local/bin/gpuq
```

2. A router cannot mint a token, so the **window must own the serve**:

```bash
gpuq run --purpose "serve <engine> for OMP" --max-sec 1800 --loads 1 -- bash -c '
  systemctl --user set-environment GPUQ_TOKEN="$(gpuq token)"
  systemctl --user reset-failed <unit>
  systemctl --user restart <unit>
  until curl -sf http://127.0.0.1:<port>/health >/dev/null; do sleep 1; done
  while systemctl --user is-active --quiet <unit>; do sleep 10; done'
```

3. Verify from `/proc`, never from the log: `exe`, `--spec-*` flags, and the env vars of
the `llama-server` process (a unit's MainPID is the launcher shell, not the server).

## After the window

- `systemctl --user reset-failed <unit>`; a normal stop otherwise leaves it `failed`.
- VRAM takes a few seconds to drain. A release-time residue check can fire on a load that
  is already gone — re-read sysfs a moment later before believing it.
- Confirm: engine procs 0, KFD empty, VRAM at idle baseline, caps restored.

## Traps

- `/health` answering does not prove the listener is *your* pid; a stale engine from the
  previous config silently serves your probe. Require VRAM idle AND port closed AND
  listener pid == launched pid.
- Leaving a stale drop-in in `<unit>.d/` can point a "live" unit at a test overlay long
  after the test ended. Check before declaring live.
- A short cold generation measures nothing about throughput; state it as a liveness check.
