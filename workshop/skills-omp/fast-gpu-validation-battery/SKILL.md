---
name: fast-gpu-validation-battery
description: "Cut local llama.cpp/GGUF GPU validation from ~11 minutes per configuration to ~3, using cached artifact verification and three cheap probes (token equivalence, one real agent turn, one deep decode turn) that still measure real usage."
---

# Fast GPU validation battery

Use when validating or comparing local llama.cpp/GGUF engine configurations on a shared
GPU box and each window has a fixed cost. One 42 GB model load plus one full agent task
costs ~11 minutes, so the goal is to pay the load once per configuration and answer every
question from that one served process.

## Cost model (measure it before optimizing the wrong thing)

| Stage | Typical cost | Note |
|---|---|---|
| artifact verify + model load | 85 s total | a full 42 GB hash before the lease is a common defect |
| full-context agent task | hits its 400 s cap | caused by *repeated prefill*, not generation |
| decode at 23K depth | ~9 ms/token | the number that matters |

Repeated prefill is the trap: at ~28K context each agent turn re-reads a large prefix at
~850 t/s, so a few tool turns exhaust the cap and the task is killed **mid-edit**. That is
then misread as a model failure and leaves a half-written test file. Split functional from
performance work by depth: shallow (~9K, 150-200 s cap) for correctness, deep (23K) for the
one performance point.

## Protocol

1. **Cache artifact verification.** Key the verified digest on `size+mtime` of model (and
   drafter) and skip the hash when unchanged; keep an env switch for a forced full verify.
   This also removes the window where a peer sees a compliant, loading machine as free.
2. **One load per configuration**, then three probes from that process:

   | Probe | Question | Cost |
   |---|---|---|
   | P1 equivalence: greedy (temp 0, top_k 1), 64 tokens, compare token-for-token against the baseline config | do the kernels compute the same thing? | ~2 s |
   | P2 real usage: ONE real agent turn with real tools in a real repo, pristine tests must pass, capped ~150 s | does real work still succeed? | ~60 s |
   | P3 deep decode: ONE request with the full working packet prefilled, 512 generated | decode rate at working depth | ~60 s |

3. **Calibrate P3.** If the *reference* configuration does not reproduce the previously
   recorded rate within a few percent, treat results as a relative A/B only and never quote
   an absolute rate from the battery.
4. **Prove the knob is active** from `/proc/<pid>/cmdline` and `/proc/<pid>/environ`, never
   from the config file you wrote. Grep the served process for the expected flags/env.

## Pitfalls that produce wrong conclusions

- **A refused probe is not a measurement.** An empty response body compared against a
  non-empty baseline trivially "diverges". Save the raw HTTP body, retry, and report an
  explicit probe error instead of a disagreement.
- **Wrong binary.** A release directory copied from another build carries a config whose
  binary path still points at the old engine; every arm then measures the old engine.
  Confirm from the live process path.
- **Killed task artifacts.** If a task times out mid-edit, re-validate the produced code
  against pristine tests before judging the model.
- **Backgrounding from a tool call does not survive** (`nohup … &`). Use a supervised job
  and wait for one completion event; do not poll.
- **Do not build, hash, or download inside a window.** Also do not edit a script that a
  queued job is currently executing: shells read scripts incrementally and a mid-run edit
  can corrupt execution. Kill, fix, relaunch.

## Sequence

```bash
# offline: resolve launch flags without a GPU (fast once the digest is cached)
DRY_RUN=1 … kit launcher <profile>

# per configuration: load once, then P1/P2/P3 and collect from the server log
OUT=/tmp/battery OVERLAYS="ref candidate" T1_TIMEOUT=150 bash fast-battery.sh

# derived metrics: committed tokens per speculative round and round cost
round-stats.py <server.log>          # per-request committed/round, ms/round
round-compare.py <control> <cand>    # deltas plus marginal cost per extra verification row
```
