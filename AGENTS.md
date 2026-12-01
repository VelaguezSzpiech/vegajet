# AGENTS.md — rules for every AI agent working on VegaJet
(Drop this file at the repo root. Claude Code, Codex, Gemini CLI and OpenCode all read it.)

## Project
VegaJet: AGPL-3.0-only, ROCm-free inference engine for AMD gfx906 (MI50/MI60/Radeon VII/Pro VII), expanding to gfx908 (MI100). It talks to the Linux `/dev/kfd` driver through raw AQL queues.

## Before you write code
1. Read `docs/CONTRACTS.md`. Code only against the frozen interfaces. If you need a change, stop and open a `contract:` PR. Don't work around it.
2. Check `CODEOWNERS`. Edit only paths your lane owns, plus your own tests.
3. Work on branch `lane/<lane>/<issue-id>-<slug>` in your own worktree.

## Hard gates: a PR that breaks any of these is not mergeable
- **0 B private segment / scratch spill** on every kernel (ELF audit in CI and at load time).
- **Bit-exact parity** on the reference set (129/129) for any change touching runtime, kernels or the IR.
- **No perf regression** > 1% on the reference rig unless the PR says why and the owner approves.
- **0 UE / 0 DE** ECC delta across all 6 RAS blocks during rig jobs.
- `scripts/privacy_audit.sh` exits 0 (no hostnames, serials, PCIe BDFs, personal paths, keys).
- Format + lint clean; unit tests added for new logic.

## Rig rules (`/dev/kfd` is single-owner)
- **Never open `/dev/kfd` directly.** Wrap every GPU job: `tools/rig_queue.sh --cards 0 -- <cmd>` (or `--rig` for all cards).
- Default to one card. Whole-rig jobs belong in the nightly queue unless the job is P0/P1.
- Never change power caps, clocks, `pp_table`, VBIOS, amdgpu module params, or reboot the machine.
- Attach the queue's JSON result to your PR.

## Never
- Push to `main`, force-push shared branches, delete others' branches.
- **Tags and the version line are the integrator's call, gated by evidence** (owner decision 2026-12-01, `docs/NEEDS_DECISION.md` DEC-004/DEC-009): a tag is cut only after the gate's evidence passes — `bash ops/rig_jobs/GATE_NIGHT.sh A|B` exit 0, the rig rows in `docs/release/GATES.md` with artifacts under `gate-evidence/`, privacy `rc=0`, oracle freeze PASS, clean tree — and the `project(VegaJet VERSION ...)` bump ships in the same commit as `CHANGELOG.md` and the release notes. Lanes never tag or bump; they land code, tests and notes.
- Add ROCm/HIP runtime dependencies to the runtime path (build-time `clang`/`lld` for `.hsaco` only).
- Commit model weights, VBIOS image files, credentials, or machine-specific config.
- Mark hardware "supported" without a qualification record. Use "code-complete" instead.

## Every PR description
```
Lane / issue:
What changed:
Contract touched: none | <link to contract PR>
Evidence: CI link · rig result JSON · parity · tok/s before→after · vj-eval delta (if weights change)
Risks / follow-ups:
Handoff: status, next step, blockers (so another agent can continue)
```

## Review (cross-vendor)
You don't review PRs from your own vendor. As a reviewer: check out the branch, build it, run the relevant tests, then post `VERDICT: approve | changes | block` with reasons tied to the gates above.
