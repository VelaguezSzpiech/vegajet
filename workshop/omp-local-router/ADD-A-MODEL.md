# Adding a model / engine to the router (so it shows up in OMP)

Written 2026-11-15 from doing it for Flint Q8. Everything here was exercised on this box
except where marked. The pattern is deliberately boring: one route entry, one unit, one OMP
provider entry.

## 1. What "docking" means

Three files must agree:

| Piece | Where | What it holds |
|---|---|---|
| route | `$MNT/coding/projects/omp-local-router/router.py` → `ROUTES` | `'<model-id>': ('<unit>.service', <port>, <ctx>)` |
| unit | `~/.config/systemd/user/<unit>.service` | how to start the engine (and, if it needs the GPUs, how to get a window) |
| OMP provider | `~/.omp/agent/extensions/local-switch.ts` | `id: "<model-id>"`, name, port, `contextWindow` matching the route |

Rules that bite if ignored:

- **`<model-id>` must equal the engine's `--alias`.** OMP sends that id in requests; a mismatch
  means 400s that look like engine failures.
- **`contextWindow` in the provider must equal the route's ctx** (32768/262144 here), or OMP
  will send prompts the engine rejects.
- The route's port must be the port the unit actually binds.
- Nothing else in `ROUTES` needs editing when you add one — `flint` (Q4) was untouched
  throughout.

## 2. Two unit shapes

### Simple engine (no GPU broker) — use this if the engine starts freely

```ini
[Service]
Type=simple
Environment=PORT=8021
Environment=MY_ENGINE_CONFIG=/path/to/config
ExecStart=/path/to/engine --host 127.0.0.1 --port ${PORT} --alias my-model -c 16384
KillMode=control-group
KillSignal=SIGINT
Restart=no
```

### Engine that must hold a `gpuq` window — use this if it loads on the MI50s

The router starts units with no token, and the broker requires one, so **the unit must own the
window itself**. `gpuq run` injects `GPUQ_TOKEN` into the process it launches, which sidesteps
the whole "systemd doesn't inherit the token" problem:

```ini
[Service]
Type=simple
Environment=PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin   # gpuq must be findable
Environment=MY_ENGINE_CONFIG=/path/to/config
ExecStart=/bin/bash -lc 'exec $HOME/.local/bin/gpuq run \
  --purpose "serve my-model for OMP" --max-sec 1750 --loads 1 -- \
  /bin/bash /path/to/engine-launcher.sh'
KillMode=control-group
KillSignal=SIGINT
Restart=no
```

Then point the route at **this** unit, not at a bare engine unit:

```python
'my-model': ('my-model-window.service', 8021, 16384),
```

Verified shape on this box: `flint-q8` → `flint-q8-window.service` → `gpuq run … kit/flint.sh`,
which came up healthy in 99 s (queue wait + 42 GB load) and served `/v1/models` = the model at
the routed ctx.

## 3. Checklist for a new model

1. Launch the engine by hand once and capture what actually runs:
   `pgrep -x <engine>` → `readlink /proc/<pid>/exe`, `tr '\0' '\n' </proc/<pid>/cmdline`.
   Trust this, never the config you wrote.
2. Confirm the engine answers: `curl -s localhost:<port>/v1/models` (check the id and ctx).
3. Write the unit; `systemctl --user daemon-reload`.
4. Start it the way the router will: `systemctl --user start --no-block <unit>` then poll
   `/health`. If it never becomes healthy, read `journalctl --user -u <unit> -n 30 -o cat` —
   the two failure signatures here were a missing `gpuq` on the unit PATH and a stale
   listener answering from a previous engine.
5. Add the route entry, restart the router, add the OMP provider entry, reload OMP.
6. Stop it and verify cleanup: `engine=0`, `kfd=0`, VRAM back to idle, unit `inactive`
   (call `reset-failed` if it reports failed after a clean stop).
7. Only then trust it in OMP.

## 4. Engine-side requirements (what your engine must support)

- An OpenAI-compatible `/v1/chat/completions` and `/v1/models`, plus a `/health` that returns
  non-empty **only when the model is loaded**.
- `--alias <model-id>` (or equivalent) so responses carry the id OMP expects.
- SIGINT/SIGTERM that exits promptly — `KillMode=control-group` plus a matching signal avoids
  leaving VRAM resident, which the broker will report as `residue`.
- If it needs exclusive GPUs, it must be launched under `gpuq run` and must not take its own
  lock (kits that flock independently will refuse to start inside a window — a safe refusal,
  but it looks like a hang).

## 5. Gotchas learned the hard way (all on this box)

- **Unit PATH**: a systemd user unit has a minimal PATH. A `#!/usr/bin/env python3` tool that
  works in your shell can be "No such file or directory" inside a unit. Set `PATH` explicitly.
- **Stale listener**: `/health` answering does not prove the listener is *your* process. Require
  VRAM idle + port closed + listener pid == launched pid before trusting any probe.
- **Caps as precondition**: the Flint Q8 kit refuses to start unless both cards read
  `power1_cap == 150000000`. For such kits 150 W is a precondition, not a burst budget.
- **Reasoning models**: with a small `max_tokens`, `content` can be empty while
  `reasoning_content` has the text. Compare/serve both, or you will "measure" an empty reply.
- **Route ctx vs provider ctx** must match; a mismatch shows up as prompt rejections, not a
  clear error.
- **Queue wait is normal**: with the broker, a start can legitimately take ~100 s (window wait
  plus model load). Do not treat that as a failure; poll `/health` instead of timing out.
