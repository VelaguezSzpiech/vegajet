# Brief B5 — Hardware tiers (OpenCode + Gemini A profiles · Claude transport · Codex gfx908 · Days 2–10)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/transport.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**Spec:** `specs/HARDWARE_SUPPORT.md`.
- **Profiles (OpenCode + Gemini A):** MI50-16, MI60 (64 CU → 256-WG grids), Radeon Pro VII, Radeon VII; ECC-absent → RAS WARN; 16 GB arena caps; SKU detection from device id + `/sys/class/kfd` properties. Unit tests with recorded sysfs fixtures.
- **USERPTR transport (Claude):** COHERENT-WC pinned host staging when BAR0 < VRAM. Test by running the rig with peer BAR access disabled.
- **gfx908 port (Codex):** build every kernel for gfx908, ELF audit (AGPR usage, 0 spill), runtime ISA dispatch; **code-complete** without hardware; parity on arrival of the MI100.
- **Community qualification:** `vegajet doctor --report` (anonymised) + `vegajet qualify` (parity + 10-min soak + ECC delta).

**Acceptance:** each SKU profile passes fixture tests; USERPTR path parity on the rig; gfx908 builds in CI with 0 spill. "Supported" only after a qualification record.
