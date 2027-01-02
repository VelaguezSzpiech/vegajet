---
name: gpu-window-change-qualification
description: "Implement and qualify a local-engine optimization change mostly offline on a brokered 2-GPU box: preserve baseline, evidence-based lead triage, flag-gated candidate, launch-drift tests, gpuq window integration, SELFTEST gate, minimal burst window, honest reporting."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


Use when a local-engine optimization must be implemented and qualified on a shared GPU box that now runs a brokered queue (`gpuq`), and when most work must stay off-GPU.

## 1. Preserve the baseline before editing

- Record `git rev-parse HEAD`, `git status --porcelain`, `git diff` into a `baseline/` dir; copy the
  engine binaries + `.so` files with sha256, plus the launcher verbatim.
- Record build identity from `build-*/CMakeCache.txt` (compiler path, GGML_* options) **and** the
  runtime actually bound, via `ldd` under the launcher's own `LD_LIBRARY_PATH`, then
  `readlink -f` the resolved soname. A tree can be compiled against one ROCm and run against another
  (e.g. built against 6.4.1, binding an exported 6.4.4) — same ABI is fine, but say which it is.

## 2. Justify each change from local evidence, not from upstream PRs

Classify every candidate lead per lead as present / missing-and-justified / irrelevant / deferred,
citing local source lines or a local log line. Two cheap decisive checks that killed plausible PRs:

- Count `sched_reserve` occurrences in a real run log. If it fires ~once per request (19 in 20
  requests), then "graph result reuse across scheduler reserves" cannot be your cost, however
  attractive the PR.
- Check whether the measured workload even uses the path: tensor-parallel patches are irrelevant when
  peer access is unavailable (`stage=capability can_access=0`).

## 3. Implement behind a flag with the old behaviour one variable away

- Prefer an existing knob over new code: grep `common/arg.cpp` first (e.g. `--spec-draft-device`
  existed and was simply unset).
- Make the fallback exact: `VAR=` empty ⇒ old behaviour, `VAR` unset ⇒ new default. Beware `:-`
  (empty → default) vs `-` (only unset → default).
- **Check the knob's value domain, not just its name.** `--spec-draft-device` takes a backend device
  NAME (`ROCm0`); an index like `0` is rejected by `parse_device_list()` with
  `invalid device: 0`. A wrong domain costs a whole arm.

## 4. Guard launch drift with a test, not with care

Resolve both launchers with `DRY_RUN=1` (they exit before any lease/GPU preflight) and assert the argv
diff is **exactly** the intended flags, plus that the rollback invocation reproduces the baseline
flag-for-flag. This catches the classic "wrong binary / wrong flags" window loss.

## 5. Integrate with the broker, do not self-schedule

```
gpuq run --purpose "<what this measures>" --max-sec N --loads K -- ./batch/run.sh
gpuq status   # the authority; a peer message is not
```

In the driver: take `RELEASE_TOKEN=${RELEASE_TOKEN:-${GPUQ_TOKEN:-}}`, run
`gpuq verify --token "$GPUQ_TOKEN"` **before touching anything**, call `gpuq load` before each engine
start, and **skip your own legacy `flock`** when `GPUQ_TOKEN` is set (the broker already holds it —
taking it again is a false refusal). Without a token, refuse and print the `gpuq run` form.

## 6. Make gate tests unable to launch anything

Never test a fail-closed gate by satisfying it. A placeholder token plus idle cards will launch a real
engine. Add `SELFTEST=1`: run the gate and power decision, print the verdict, exit before any launch.
This was learned by accidentally loading a 12 GB model for ~80 s.

## 7. Bound the window and prove it statically

Burst mode for policy-limited cards (150 W allowed only as ≤3 min including load): require the caps to
already be at the target, write none, enforce a wall-clock deadline, and run the client under
`timeout <remaining>`. Prove the properties by parsing the script in a test
(`'set_caps' not in burst_branch`, ceiling present, `--fresh-only` used, selftest before launch).

**Two loads never fit a burst.** Loads measure 30–38 s each on this box, so a two-arm comparison needs
sustained power (100 W + cap handshake) and `--max-sec` sized from measured load + work, not a round
number. Let `gpuq check --loads N --max-sec S --caps W` validate the plan before queueing.

## 8. Make "cached" measurable, and minimal genuinely minimal

A cached-continuation row is only valid if `cache_n > 0`; otherwise emit
`cached_continuation_valid=false` plus a warning instead of a number. For a minimal window, add a
fresh-only mode and prove it issues exactly one request per arm (count requests in a stub server).

## 9. Report only what was measured

Keep implemented / built / tested / measured as separate words. A cap you enforce is not a duration
you measured. Hand back with read-back values (VRAM, caps, kfd users, lock state), not assertions.

## Lessons from the first real qualification (2026-11-15, Qwen3.8-27B on 2x MI50)

- **One launcher, one env var per comparison.** Comparing two launchers that differ in a *default*
  (split mode) as well as the flag under test bundles two factors and answers nothing. Both arms must
  use the same launcher and differ in exactly one variable.
- **`( cmd ) &` gives you the subshell's pid.** SIGTERM then kills the wrapper and orphans a multi-GB
  engine; the next arm's `/health` check passes against the *old* engine. Use
  `( ... && exec env VAR=... ./launcher ) &` so signals reach the engine, and add a stale-listener
  guard: refuse to start an arm while the port still answers, and wait for the port to close after
  stopping.
- **Restore power caps on every exit path.** A tail-only restore never runs when the broker SIGTERMs at
  `--max-sec`; use an EXIT trap with a `CAPS_WRITTEN` flag set only after read-back, and clear it after
  the normal restore so it cannot double-write.
- **Placement defaults can outweigh kernels.** On this box the same model measured 1.35 t/s (tensor)
  versus 35.47 t/s (layer) at one prompt — a 26× effect from a default nobody had questioned. Check
  the boring defaults before profiling kernels.
- **A negative result is a result.** Single-device drafter pinning moved decode 35.47 → 35.26 t/s
  (−0.6 %) with identical draft acceptance; record it as rejected and keep the engine default as the
  shipped behaviour rather than shipping an inert flag as "on".
