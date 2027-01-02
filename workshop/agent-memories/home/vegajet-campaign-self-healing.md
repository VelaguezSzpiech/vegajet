---
name: vegajet-campaign-self-healing
description: Owner decision 2026-12-12 — VegaJet Native 15 Hermes campaign must self-heal and never halt on software GPU faults; watchdog location
metadata:
  node_type: memory
  type: project
  originSessionId: <uuid>
  modified: 2026-12-12T14:35:17.920Z
---

On 2026-12-12 the user rejected the "[quote removed]" rule in
$HOME/Documents/VegaJet-Audit/Build-and-closeout.md and asked for a fully self-healing campaign that runs until done.
§B/§C were amended (original: VegaJet-Audit/Archive/Build-and-closeout.md.pre-selfheal-20261212).

**Why:** the Hermes goal (vegajet profile, session local-efa07e9f…) paused as "blocked" on a software CPF page fault
(queue setup bug, fixed candidate 68d963a) while cards were healthy, and nothing ever resumed it.

**How to apply:**
- Software faults = failed attempt, fix and continue. Hardware hazards (TMem ≥75 °C, UE/DE, lost card, guard latch
  TRIPPED in $HOME/local-ai/run, missing telemetry) only pause GPU submissions; CPU lanes keep running.
  Claude kept those hazard checks and never clears the guard latch or writes clocks/power/firmware: the user said [quote removed] about
  halting but the hazard limits protect the hardware.
- Tools: ~/.local/bin/vj-gpu-health (classifier, exit 0/1/2), ~/.local/bin/vj-campaign-watchdog (+ .py), run by
  systemd user timer vj-campaign-watchdog.timer every 5 min; log ~/.local/state/vj-campaign-watchdog.log.
  It resumes a paused goal with backoff, renews an expired goal as "[campaign 7d …]", and keeps a 15-min idle-wake
  session heartbeat. It disables itself when the goal is done.
- 2026-12-12 Hermes was updated v0.23.6 → v1.0.2 (f0c5acb). The "[campaign Nd yolo strict]" goal mode was a LOCAL
  patch (old hermes_cli/goals.py, 24 files) that upstream never had; it is kept in hermes-agent stash
  "hermes-update-autostash-20261212-141224" and does not apply to the new hermes_cli/goals/ package. Replacement:
  two judge subgoals (strict per-ID PROOF gate, self-healing) added to the campaign goal.
- gpt-6.3-astra-900k needs a local allowlist patch in hermes-agent agent/model_metadata.py (_CODEX_900K_ELIGIBLE_BASES);
  saved as ~/.hermes/local-patches/astra-6.3-900k.patch. Every `hermes update` stashes it: reapply with git apply. Restart-free equivalent already in both
  ~/.hermes/config.yaml and profiles/vegajet/config.yaml: model_overrides.openai-codex.gpt-6.3-astra.context_window: 872000
  (user wanted no gateway restart; picker shows plain gpt-6.3-astra, budget 872K).
