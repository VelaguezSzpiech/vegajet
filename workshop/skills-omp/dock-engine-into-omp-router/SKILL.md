---
name: dock-engine-into-omp-router
description: "Add a new model/engine to the OMP local router so it is selectable in OMP: the three-piece contract (ROUTES entry, systemd unit, OMP provider), the gpuq-window-owning unit shape for GPU engines, and the verification checklist."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Dock an engine into the OMP local router

Use when adding a model or a custom engine so it appears in OMP's Local provider.
Full worked example: `$MNT/coding/projects/omp-local-router/ADD-A-MODEL.md`.

## The three-piece contract (all must agree)

| Piece | Path | Content |
|---|---|---|
| route | `omp-local-router/router.py` → `ROUTES` | `'<id>': ('<unit>.service', <port>, <ctx>)` |
| unit | `~/.config/systemd/user/<unit>.service` | how to start the engine |
| provider | `~/.omp/agent/extensions/local-switch.ts` | `id: "<id>"`, name, port, `contextWindow` = route ctx |

Hard rules:
- `<id>` must equal the engine's `--alias`. OMP sends the id in requests; a mismatch shows up as 400s that look like engine faults.
- provider `contextWindow` must equal the route ctx.
- route port = the port the unit binds.
- Back up `router.py` and `local-switch.ts` before editing (`.bak-*`). Existing routes never need touching to add one.

## Unit shape A — engine that starts freely

```ini
[Service]
Type=simple
Environment=PORT=8021
ExecStart=/path/to/engine --host 127.0.0.1 --port ${PORT} --alias my-model -c 16384
KillMode=control-group
KillSignal=SIGINT
Restart=no
```

## Unit shape B — engine that needs the GPU broker

The router starts units with no token; the broker requires one. So the **route target unit owns the
window** — `gpuq run` injects `GPUQ_TOKEN` into the child it launches:

```ini
[Service]
Type=simple
Environment=PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin
Environment=MY_CONFIG=/path/to/config
ExecStart=/bin/bash -lc 'exec $HOME/.local/bin/gpuq run --purpose "serve my-model for OMP" --max-sec 1750 --loads 1 -- /bin/bash /path/to/launcher.sh'
KillMode=control-group
KillSignal=SIGINT
Restart=no
```

Point the route at this wrapper unit, not at a bare engine unit:
`'my-model': ('my-model-window.service', 8021, 16384)`.

## Checklist

1. Launch by hand, then trust `/proc`: `readlink /proc/$(pgrep -x <engine>)/exe` and dump its cmdline. Never trust the config you wrote.
2. `curl -s localhost:<port>/v1/models` — confirm id and ctx.
3. Write the unit, `systemctl --user daemon-reload`.
4. Start as the router will: `systemctl --user start --no-block <unit>`, poll `/health`. Failure → `journalctl --user -u <unit> -n 30 -o cat`.
5. Add route, restart router, add provider entry, reload OMP.
6. Stop and prove cleanup: engine/kfd processes 0, VRAM at idle baseline, unit `inactive` (`reset-failed` after a clean stop that still reports failed).
7. Only then use it from OMP.

## Engine-side requirements

`/v1/chat/completions`, `/v1/models`, `/health` that passes only when loaded, `--alias`, prompt
SIGINT/SIGTERM exit. An engine that takes its own GPU lock will refuse to start inside a window
(safe, but reads as a hang).

## Failure signatures seen on this box

- `No such file or directory` for a tool that works in a shell → unit PATH is minimal; set `Environment=PATH=`.
- `/health` answers but requests return 0 bytes or empty content → stale listener from the previous engine (require VRAM idle + port closed + listener pid == launched pid), or a reasoning model whose `max_tokens` was consumed by `reasoning_content`.
- Start takes ~100 s → normal: window queue plus model load. Poll `/health`; do not treat as failure.
- Kit that hard-requires `power1_cap == 150000000` → that is a precondition for the engine, not a burst budget.
