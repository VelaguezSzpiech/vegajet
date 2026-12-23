# Playbook — extended templates for the MRI + Pi swarm loop

Templates for the coordinator’s [MRI swarm loop](../mri-swarm-loop.md).
`EXP="$VJ_REPO"` (holds `tools/vj_strict_gate.py`, `tools/vj_mri_diagnose.py`, `tools/vj_mri_kernel.py`).

## A. Wall decomposition worksheet

```
step_wall_us   =  measured per-token wall (VJ_XRAY_JSON, VJ_RANK_MRI=1)
sum_kernel_us  =  sum of kernel durations in the same window
dispatch_gap_us=  time between back-to-back kernel launches
host_gap_us    =  step_wall - sum_kernel_us - dispatch_gap_us
```

Fill one row per run before touching a kernel:

| field | value | share | action if dominant |
|---|---|---|---|
| `sum_kernel_us` | | % | GEMV / memory-path tuning (HBM2 or LDS/L2 bound per PMC) |
| `dispatch_gap_us` | | % | dispatch fusion, `AGENT` fence scope widening; **never** start with GEMV work here |
| `host_gap_us` | | % | host loop, sharding/launch plumbing, per-op Python |

Fallback audit (silent lowering, checked before micro-tuning):
- bytecode holdouts — ops still on a non-native/scalar path instead of the expected `V_*` form
- replicated mixers — mixers materialised per rank instead of once (extra HBM reads)
- fence scopes — per-op fences where an `AGENT`-scope fence would cover the batch

Any row where `dispatch_gap_us / step_wall_us > 0.25` sets the priority to dispatch, full stop.
Record the table in the run's `DIAGNOSIS` file so the next worker inherits the split.

## B. Interleaved gate template (`base -> cand -> base`)

- Grading entry point: `tools/vj_judge.py --tier 3` (it drives `tools/vj_judge_rig.py`).
- Arm spec: three arms, `[base, candidate, base]`, each `{name, hsaco}`; the rig passes them as
  `--warm-arms h0,h1,h0` so all arms share one weight load and device code is swapped per arm.
- Acceptance: candidate ms must be **lower than both flanking base arms by > 1 %**, and the timed
  token IDs must be identical across all arms (`--sweep-token-ids`, 4/4 determinism).
- Timing arm must be the **uninstrumented production** `.hsaco`. Instrumented builds are for counters only.
- Pre-flight checks:
  - `sha256sum` + `stat -c %y` of every arm `.hsaco` vs the build log — a stale binary or an
    unchanged hash invalidates the comparison
  - `amd-smi metric -g 0 -c -p` (repeat for 1,2) — current/max clocks and power must be at the
    expected operating point; a downclocked card fakes a win
  - `WARM_REFUSED` (exit 5) means the warm swap needs a cold reload: fall back to a cold per-arm
    run and mark the result as cold-loaded
- Reject reasons must be recorded verbatim; `ENV_BLOCKER` is not a code failure and must be
  retried after the environment is fixed, `PARITY_FAIL` and `NO_SPEEDUP` are the worker's problem.

## C. `DIAGNOSIS.md` template (memory-injected worker brief)

```md
# DIAGNOSIS vN — <bucket>
## Signal
step_wall/kernel/dispatch/host split; tok/s; ms/token; accept rate.
## Counter evidence
rocprofv3 PMC: HBM2 GB/s, L2 hit %, VMEM/VALU/LDS stalls, waves/CU, bottleneck class.
## DEAD_ENDS (max 5 lines; do not retry without a new physical hypothesis)
- <hypothesis> -> <measured result> -> <why it cannot win>
## Proven wins for this stall signature (top 2)
- <win> -> <measured delta> -> <why it transfers>
## Allowed files
<exact list>
## Acceptance
vj_strict_gate.py + CPU parity offline; coordinator applies the live gate in section B of this playbook.
## Offline commands
<exact commands the worker may run, CPU only>
```

## D. Deterministic knob sweep (< 90 s, before any LLM retry)

- Knobs: `subwave`, `split_k`, `unroll`, `WGs`, `slc`. One knob at a time, then pairwise only on
  single-knob winners. Fixed seed, fixed prompt, same card, same clocks.
- Budget: the whole sweep must finish under 90 s; if it cannot, shrink the token count, not the matrix.
- Append one row per point:

```
knob  value  arm_sha  ms  tok_ids_sha  temp_c  power_w  verdict(keep|drop|tie)
```

- Determinism gate: two repetitions must produce identical `tok_ids_sha`; a tuple that only wins
  once is a measurement artifact, not a constant.
- Only after the sweep may a worker spend a retry on a code change; fold winners in as constants
  with the sweep row cited in `DIAGNOSIS_vN.md`.

## E. Fork-and-flush of persistent `$VJ_WORK_ROOT/vj-swarm*/` lanes

Lanes are disposable clones under `$VJ_WORK_ROOT` (never `/tmp`, which is wiped by reboots); the staged patch in `$WORK` is the artefact.

```bash
# 1. every lane forks from the new HEAD after a winning merge
git -C "$WT" fetch -q origin
git -C "$WT" reset --hard <merge-commit>

# 2. a lane with a live patch re-applies it instead of rebasing history
git -C "$WT" apply --3way "$WORK/patches/<id>.patch"

# 3. a lane with no patch in flight is deleted and re-cloned
rm -rf "$WT"
```

Flush before judging, never after: a lane judged against a pre-merge HEAD manufactures phantom wins.
Keep at most one winning patch per merge cycle; re-rank the remaining buckets by Amdahl share
immediately after the merge, and drop buckets with `< 1 %` share or 3–5 reverts.

## F. Per-card leases (tier-1 kernel benches)

```bash
gpuq explain --cards 0                 # read-only preflight for the card you want
gpuq run --cards 0 --wait 30 --max-sec 120 --purpose tier1 -- ./build/vj_hip_bench ...
gpuq run --cards 1 --wait 30 --max-sec 120 --purpose tier1 -- ./build/vj_hip_bench ...
```

- Cards `0`, `1`, `2` are independent: three single-card windows may run concurrently.
- Use only same-card A/B for a tier-1 number; never compare card 0 against card 1.
- Dense local ids inside the job start at 0 (`ROCR_VISIBLE_DEVICES`); the physical id is in
  `GPUQ_CARDS` / `VJ_GPU_DEVICES`.
- Tier-1 numbers are screening only. Promotion always goes through the tier-3 interleaved gate.

## G. Self-stop and latch runbook

```bash
gpuq status                            # your job drained, no reservation of yours, mode managed
gpuq cancel <your-waiter-id>           # only your own waiter, never another agent's job
gpuq recover --dry-run --json          # verdict before touching anything
gpuq recover                           # transient latch only; restarts the monitor
```

Refusal table (all of these mean stop and report, never bypass):

| verdict | meaning |
|---|---|
| `refused-hardware` | thermal stop, power cap, RAS UE/DE, unexpected device, device permissions, worker group, missing admission, guard services, legacy lock |
| `refused-unsafe` | armed stop flag, maintenance marker, live job unit, populated cgroup, foreign KFD client, undrained VRAM, monitor already active |
| `refused-unknown` | reason not recognised — a human reads `/var/lib/gpuq/HOLD` |

A cleared latch is archived to `/var/lib/gpuq/HOLD.cleared-<epoch>` and logged in
`/var/lib/gpuq/recover.log`; cite the archive name in the ledger entry for the run that stopped.
