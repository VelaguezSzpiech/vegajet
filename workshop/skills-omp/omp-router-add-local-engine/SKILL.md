---
name: omp-router-add-local-engine
description: "Wire a locally built llama.cpp engine into the OMP local router (systemd unit, ROUTES entry, OMP Local provider) so it is selectable from OMP with automatic exclusive GPU switching"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Add a local engine to the OMP router

Use when a locally built llama.cpp engine (new quant, new profile) must be selectable from
OMP like `ornith-122b` or `flint`, with automatic exclusive GPU switching.

## Topology (verified 2026-11-15 on workstation)

- Router: `$MNT/coding/projects/omp-local-router/router.py`, user unit `omp-local-router.service`,
  listens on `127.0.0.1:8099`. `ROUTES = {model: (systemd_unit, port, context)}`.
- Router endpoints: `GET /v1/models`, `POST /prepare {model}`, plus chat passthrough.
  **`/prepare` stops every other routed engine first** — it will stop a peer session's
  server. Never call it while another session owns the GPU.
- OMP side: `~/.omp/agent/extensions/local-switch.ts` registers provider `Local` at
  `http://127.0.0.1:8099/v1`, lists models in `fetchDynamicModels`, and calls
  `/prepare` on model change.

## Steps

1. **Create a systemd user unit** for the engine (copy an existing one, e.g.
   `flint-server.service`):
   - `ExecCondition` latches: `! -e ~/local-ai/run/TRIPPED`, `! -e ~/local-ai/run/NO-GPU-STOP`.
   - `Environment=MI50_CONFIG=<release>/<name>.env` — a config that pins `BIN`/`RUNTIME`
     to *this* release's build. Do not inherit a copied `native.env`: it usually still
     points at the previous release's binary, and the engine then silently runs old code.
   - `Environment=MI50_PYTHON=$HOME/code/flint-validation-env-59afbb/bin/python`
     when the launcher runs `prepare_dflash.py` (system python3 lacks numpy).
   - Quote any env value containing spaces: `Environment="SUSTAINED_POWER_APPROVAL=..."`.
   - Serving units need `MAX_RUN_SECONDS=86400`; the functional default is 170 s.
   - `ExecStart=/bin/bash <release>/kit/flint.sh <profile>`; never wrap in another `flock`
     — the kit launcher self-locks `run/gpu.lock`.
2. **Add the route**: one line in `ROUTES`, e.g. `'flint-q8': ('flint-q8-server.service', 8018, 32768)`.
   Back up `router.py` first (`router.py.bak-<tag>`). Check with `ast.parse`, then
   `systemctl --user daemon-reload && systemctl --user restart omp-local-router.service`
   and confirm `curl -s 127.0.0.1:8099/v1/models` lists it.
3. **Expose it to OMP**: add an entry to `fetchDynamicModels` in `local-switch.ts` with
   `id` equal to the route name, correct `contextWindow`, and the same `compat` block.
   Back up the file; verify with `bun build --no-bundle local-switch.ts`.
4. **Leave the unit disabled** until you can verify end to end in a free GPU window:
   `systemctl --user enable --now <unit>`, `POST /prepare {model}`, `curl 127.0.0.1:<port>/health`,
   then **check `pgrep -af llama-server` shows the new release's binary** and one real OMP turn.
   Stop it again if the window belongs to someone else.

## Failure modes seen

- Unit "running" but no VRAM: launcher stuck in verification; check `journalctl --user -u <unit>`
  for `DFLASH_PREPARE_FAILED` (missing `MI50_PYTHON`).
- `Invalid environment assignment, ignoring:` repeated in the journal: unquoted value with spaces.
- Router refuses with "Unmanaged listener on <port>; refusing engine switch": something is
  listening that no active unit owns.
- Router refuses with "[quote removed]": another session holds `run/gpu.lock`.
- Router returning `{}` for `/models`: the installed handler is `/v1/models`, not `/models`.
