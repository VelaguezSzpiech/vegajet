---
name: vegajet-offline-gate
description: Offline worker contract for delegated VegaJet tasks only. It scopes workers to CPU/offline verification and explicitly does not restrict the main coordinator, who keeps gpuq access.
---

# VegaJet Offline Worker Contract

This contract applies only to delegated offline workers running a VegaJet TASK/DIAGNOSIS brief. The main coordinator is exempt: it retains full `gpuq` access for live GPU runs, card leases, status checks, and sanctioned latch recovery. Loading this skill as a coordinator does not block or forbid `gpuq`.

## Worker Restrictions
- Do not run `/usr/local/bin/gpuq`, open `/dev/kfd`, or touch GPU/BIOS tooling (`reboot`, `upp`, `amdmemtweak`, `amdvbflash`, `rocm-smi` mutations).
- Stay inside your assigned isolated worktree under `$VJ_WORK_ROOT/vj-swarm*/`; edit nothing outside it, and do not touch live `src/`, packers, or shared model files.
- Compile offline for `gfx906` with `hipcc --offload-arch=gfx906` (TheRock 7.12 preferred). Use the 4-slot compile lock, `nice -n 15`, and `-j2`; pause with `SIGSTOP` if the coordinator requests it during a cold model load.
- Put patches, logs, hashes, and `DIAGNOSIS.md` in your worktree and report exact paths. Do not claim success from compilation alone.

## Verification Before Reporting
- Run `tools/vj_strict_gate.py` and the manual checks in [MI50 ISA rules](../../amd-mi50-hip-kernels/references/gfx906-mi50-isa.md) and [kernel ABI rules](../../vegajet-mi50-runtime/references/gguf-kquant-abi.md) (`s_bfe_i64 == 0`, ELF kernarg offset, zero spills, `.text < 24,576 B`, LDS limits).
- Run CPU numerical parity against the reference/oracle with a deliberate-corruption negative control when adding an oracle. Verify token parity, not only determinism.
- Run the repository privacy audit (`bash tools/privacy_audit.sh`) when present; it must return 0.
- After two failed attempts on the same blocker, revert cleanly, write the exact failure and missing datum to `DIAGNOSIS.md`, and report. Do not loop blindly; return a concrete next hypothesis.

## Coordinator Reminder
- The coordinator owns `gpuq`, live `src/`, merges, and final silicon measurements. It may patch skills, ledgers, and `DIAGNOSIS` with evidence and clear transient latches via `gpuq recover --dry-run --json` then `gpuq recover`; hardware refusals remain final.
