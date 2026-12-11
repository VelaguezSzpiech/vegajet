# Brief B6/B7/B9 — Advisor, UI, Windows client, Docking API (Gemini A + Gemini B + OpenCode · Days 1–9)

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.
> Paste this into the agent as its task. It must also load `AGENTS.md` at the repo root.
> Report back as a PR with the AGENTS.md template. End every session with a handoff note.

**Frozen interface references:** `include/vegajet/planner.hpp`, `include/vegajet/error.hpp`. See `docs/CONTRACTS.md`; REST stub: `docs/contracts.openapi.json`.

**B6 Advisor (Gemini A, Days 1–4)** — `specs/MODEL_ADVISOR.md`. `vegajet fit --goal coding|chat|reasoning|long-context`; separate `vegajet-catalog` repo: hourly HF discovery for a curated org list, daily score refresh, minisign-signed JSON, bundled offline snapshot. Scores always carry source + date + est/meas.

**B7 Web UI (Gemini B, Days 1–8)** — `specs/UI_AND_WINDOWS.md` Part A. Static SPA embedded in the binary, served by `vegajet serve`; panels Rig / Advisor / Plan (live re-plan slider) / Chat / API / Logs; API-key protected. **Windows client (OpenCode, Days 6–9):** `vegajet.exe` = UI shell + advisor + remote-node connection (no GPU work on Windows in this phase).

**B9 Docking API (Gemini B + Claude review, Days 4–9)** — `specs/DOCKING_SDK.md`. OpenAPI spec for `/v1/*` + `/vj/v1/*`, generated Python client (MIT), C ABI header draft, router recipes for Claude Code / OpenCode / Cline / OpenHands, run in CI against a 1-card endpoint.

**Acceptance:** a fresh user can pick, download and chat with a model from the UI only; advisor predictions within ±10% on the reference rig; the OpenAPI spec validates; the 3 router recipes pass smoke tests.
