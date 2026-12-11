# Brief B8 — Easy run on any Linux MI50 box (OpenCode + Gemini A · Days 1–10)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/error.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Goal:** a stranger with MI50s and stock Linux goes from nothing to chatting in **< 10 minutes**, without ROCm.

- Installer script + **AppImage**; `.deb`/`.rpm`/OCI (`--device=/dev/kfd --device=/dev/dri`) with the SHA-256 `.hsaco` bundle.
- `vegajet setup` wizard: kernel/amdgpu checks → groups → udev rule (asks consent) → calibration → advisor → model download (resume + SHA) → serve.
- `vegajet doctor --fix` (safe fixes only: groups, udev, permissions; **never** VBIOS, power tables, `pp_table`, module params).
- `vegajet bench` → shareable result card (JSON + PNG/markdown).
- `vegajet models list|pull|rm`, `vegajet service enable` (systemd user unit).
- Error-message catalogue: every KFD/ioctl/mmap failure → cause + one-line fix.
- Auto defaults: TP from cards found, KV quant by VRAM, context cap, speculation auto on/off by acceptance rate.
- Docs: 5-minute Quickstart + Troubleshooting, tested on fresh Ubuntu 24.04 / 26.04 and Fedora (VMs for install path; rig for GPU path).

**Acceptance:** scripted fresh-install test passes on all three distros; the time from download to first token is recorded in CI on the rig's 1-card lane.
