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

## Performance work loop (model ports, kernels, decode speed)
- **Autonomous execution:** the maintainer agent does not pause for confirmation between sub-steps; it resolves
  ambiguity itself and ships complete vertical slices. No placeholders or unimplemented plans in commits; a path that
  is implemented, correct and measured slower may stay behind a default-off flag only with its numbers in the docs.
- **Inner loop (seconds):** rebuild only the touched `.hsaco` (`hipcc --genco --offload-arch=gfx906 -O3`, plus
  `-mllvm -disable-machine-licm` on persistent super-kernels) or the one touched target, into a scratch directory.
  Check the ISA gate per kernel: 0 B SGPR/VGPR spill and private segment, VGPR <= 48 (standalone streaming GEMV) /
  <= 64 (tiled / persistent), < 24,576 B machine code, `lds_dword == 0`, kernel listed in
  `ops/kernels/hsaco_gates.txt`. Never run the full ctest matrix or the multi-prompt parity sweep between edits.
- **Warm GPU A/B:** load the weights once per binary and sweep runtime switches in-process
  (`vj_qwen4exp_gpu --sweep K,K,...` resets the recurrent state between runs and reports token identity against
  run 0). Alternate base/candidate in the same window; compare wall-clock tok/s, never per-kernel stamps of small
  kernels. Fold smoke checks and stage timers into feature windows, never a standalone profiling window.
- **Outer gate (once per milestone, right before `git commit`):** full Option 1 parity (text/code/math/chat_code vs
  the CPU reference, MTP output token-identical to plain), the full CPU gate (`ctest --output-on-failure`, lint) and
  `tools/privacy_audit.sh` rc=0.
- **Big levers, two strikes:** work on structural multipliers and bundle related changes into one window. A change
  that fails the ISA gate or does not beat baseline after two tries is reverted (`git checkout --`) and the next lever
  starts.
- **One scorecard:** on a multi-milestone run, no intermediate progress reports; commit each milestone on its outer
  gate and report one scorecard at the end (measured lines only, plus what was reverted and why).
- **Hygiene:** no binary or `.hsaco` build while a GPU window is open (a running job may load it); failure logs are
  kept whole on disk, never truncated; no voltage, memory-strap, VBIOS, DPM or clock edits (power cap <= 200 W per
  card, the x8 card stays stock, 0 UE / 0 DE).
- **Thermal and stop rules:** HBM (TMem) soft ceiling 75 C for the harness, 80 C is the guard's hard kill. Sweep runs go
  back to back with no cooldown gaps. Every sweep window runs a 100 ms clock/power/temperature logger on the card
  that has shown clock pins; a clock pin under load (busy >= 90 % with mclk <= 400 MHz) makes the logger SIGINT the
  decode. A clock pin, any UE / DE > 0, a GPU VM fault or TMem >= 75 C halts GPU work: keep the guard latch set and
  report the captured telemetry; clearing the latch is the owner's decision, never the agent's.
- **Host contention:** the decode is host-driven (enqueue + polling); benchmark processes run reniced (-10) and each
  run logs the load average, because concurrent CPU test matrices halve tok/s otherwise.
- **Known dead ends (measured on this rig; do not re-test without new evidence):** `amdgpu.vm_block_size=11`;
  odd-256 B row padding on clean 128-bit strides; XOR / k_start channel stagger of weight planes (-6..-9 %); blanket
  `glc=1 slc=1` on MoE sub-fields; 2 rows per wave on <= 48-VGPR standalone GEMVs (-10.3 %); WG0-only router top-k;
  monolithic all-layer megakernels; record/replay step interpreters over the unfused dispatch list (correct, 67 vs
  87 tok/s: dependent steps cost the same inside a persistent kernel, so cut steps, not launches); queue rings and
  pointer pages in anonymous userptr memory (command-processor page faults at start: use KFD GTT BOs); expert-union
  (EVICT) grouping at m <= 4 verify rows (neutral to -14 %: few shared experts per pass on this model).
  Qwen4 GDN recurrence split over rows (8 workgroups per head, state in VGPRs, separate norm kernel): two tries,
  output differs from the one-workgroup-per-head kernel from token 0 even with the same sequential FMA chains, and
  MTP K=1 was slower (110.5 vs 116.1 tok/s); plain decode gained only ~5 %.
- **Target topology is TP=3 on all three MI50 (0c + 45 + 48), owner decision 2026-12-05.** Every optimization,
  kernel, shard plan and benchmark is developed and measured on TP=3. TP=2 exists only as a diagnostic fallback
  (`VJ_GPU_DEVICES=1,2`); do not develop, tune or benchmark on it, and do not propose it as a plan.
  If one card cannot hold full load, keep it in TP=3 with a lighter share (`VJ_Q4_TP_SPLIT`) instead of dropping it.
- Card `9324486173497dfc` (slot 0c until the 2026-12-05 slot swap) dropped to its lowest DPM state (925/350/309 MHz,
  ~730 mV) at 99 % busy, 16-160 s into load, with SMU throttle_status 0x0 and RAS 0, independent of voltage
  (990 / 1025 mV), memory clock (1080 / 1140 MHz), power cap (125 / 175 / 200 W), a 1606 MHz shader cap and a new PSU;
  card `3ce240e173497dfb` (slot 48) has a byte-identical pp_table and never dropped. The slot swap decides card vs slot
  (`tele/soak3.sh` prints the slot -> unique_id map).
- Dead end: fusing the hyper-connection rms + q8 (`hc_rmsq`) into the `hc_down` GEMV. Every workgroup must redo the
  rms and quantization of the 8192-wide row; as plain loads it cost 15 % at m = 1 (73.7 vs 86.9 tok/s, bit-identical),
  and LDS staging of the row exceeds the 48-VGPR stream limit. Removing a dispatch only pays when the work it
  absorbs is not replicated per workgroup.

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
