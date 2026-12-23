# Common lane rules (VegaJet sprint, parallel mode)

Repo: github.com/VelaguezSzpiech/vegajet (AGPL-3.0 C++/HIP LLM engine for AMD MI50 gfx906, own KFD runtime,
no ROCm runtime). Integration branch: `sprint/v0.2-base`. You work in ONE worktree on ONE branch; the parent
merges your branch. There is NO GPU on this machine.

These rules describe this sprint's CPU-only lanes, not current repository-wide policy. Start with [AGENTS.md](../../../AGENTS.md) for current guidance. For the sprint, see the [technical implementation index](../../plan/TECHNICAL_IMPLEMENTATION.md), [status history](../../plan/STATUS.md), [contracts](../../CONTRACTS.md) and the plan for the assigned task.

## Scope
- Touch ONLY the files your brief owns. If you must change a file outside your list, keep it minimal and name it
  in your final answer. Never edit the top-level `CMakeLists.txt`; register targets/tests in
  `cmake/lanes/<your-lane>.cmake` (included automatically).
- Do NOT edit `.github/workflows/*` unless your brief owns it. Do NOT edit `models/ornith/ornith_gpu.cpp` (frozen oracle).
- Do NOT edit `docs/plan/STATUS.md` (the parent owns it). Update only your own `docs/plan/TECH_*.md` section
  ("Done in branch" + exact next step).
- Anything that needs a GPU: write it as a job list file `ops/rig_jobs/<task-id>.sh` with one
  `tools/rig_queue.sh --cards N --label <task-id> -- <cmd>` line per job plus a comment with the pass criterion.
  ALSO add a step (or a `skip` line with the reason) to `ops/rig_jobs/MANUAL_RUN.sh` in the right order:
  it is the one script the owner runs by hand; it may use only VEGAJET_MODEL_PATH and VEGAJET_ROCM_PATH.
  Do not wait for GPU results. Never connect to the owner's rig (no SSH/tailnet/remote control).

## Build and test (CPU only; RAM and CPU are shared with 7 other agents)
- `cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON`
- Build ONLY your targets plus existing targets you modified, with `-j2`. Never build the whole project.
- `ctest --test-dir build-lane -R '<anchored regex>' --output-on-failure`; also run the existing tests of any
  target you modified. New warnings are errors in CI (`-Werror`): handle every enum value in switches, no unused vars.
- Never commit build dirs.

## Code rules
- Smallest complete change. Reuse existing helpers. No speculative abstractions. No new dependencies
  (stdlib / existing deps only; numpy is available for Python test-fixture generation, torch is NOT).
- `SPDX-License-Identifier: AGPL-3.0-only` on new source files (MIT only where the brief says).
- Privacy: never write home-directory paths, `/mnt` paths, PCI BDF addresses (domain:bus:device.function style), or the
  lowercase GGUF / VBIOS file extensions in committed files or commit messages (write `model.GGUF`). Check with:
  `git diff sprint/v0.2-base --name-only --diff-filter=AM | xargs grep -nIE '/ho''me/|/mn''t/|[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]|\.gg''uf\b'` → must print nothing.
  Then run `bash tools/privacy_audit.sh; echo rc=$?` before your final commit: it must print rc=0 (never pipe it
  into tail/grep for the verdict). Its absolute-path rule also rejects `/models` after a quote or space, e.g.
  a quoted variable directly followed by a models directory; keep the whole path inside one quoted string.
- Commit with a clear message and trailer `Agent: <your model alias>`. Do NOT push. Do NOT start Hermes sessions.
- No tags, no version bump, no `release/*` edits from a lane. This is not a policy about agents in general: the integrator
  session owns the release commit (owner decision 2026-12-01, `docs/NEEDS_DECISION.md` DEC-004/DEC-009) and cuts the tag
  **only** after the gate's evidence passes (`GATE_NIGHT.sh A|B` exit 0, rig rows in `docs/release/GATES.md` with their
  artifacts under `gate-evidence/`, privacy `rc=0`, oracle freeze PASS, clean tree). It edits the top-level
  `CMakeLists.txt` version line in that one commit; every other lane keeps treating it as read-only.

## Final answer
Commits (hash + subject), files, exact test commands with the observed result lines, rig job file path (if any),
open issues, and any decision the owner must make.
