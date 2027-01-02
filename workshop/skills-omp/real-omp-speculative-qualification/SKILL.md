---
name: real-omp-speculative-qualification
description: "Qualify a speculative-decoding (MTP/draft) configuration of a locally served model with a real agent client: fix the serve path, make thinking-off and real sampling actually reach the engine, and gate every arm on activation evidence and matched configs"
---

# Qualify speculative decoding with a real agent client

Use when a served model's speculative/MTP config must be judged on real agent traffic rather than a harness.
A harness number is not agent throughput; never substitute one for the other.

## 1. Start the server from where its package lives

`python -m serve.server` at the engine-tree root raises `ModuleNotFoundError: No module named 'serve'`.
The package is at `<tree>/engine/source/serve`, so run it with that as the working directory. Prove the path before
measuring: `GET /v1/models` answers, `/proc/<engine-pid>/exe` is the expected binary, and ONE request completes with
a line in the engine's own log.

## 2. Make thinking-off actually reach the engine

A client asking for no thinking can still get reasoning. Trace all three layers:

1. template: thinking is ON when `enable_thinking` is undefined or true; only false emits the empty think block;
2. front end: does it map the client's level (`none|off|false`) to `enable_thinking: false`?
3. client: does it send an effort at all? A model declared non-reasoning sends **nothing**, so the template default
   (thinking on) applies.

Verify the server half without a GPU: `serve.server --engine mock`, then send the same request with and without the
effort. With no effort the reply stalls thinking-only; with `reasoning_effort: "none"` it answers. Then confirm the
client half from the engine log on a real run.

## 3. Make sampling intentional, and verify it at the engine

If no temperature is configured the client sends none and the engine logs `temperature=0` — greedy — which silently
disables the sampled speculative path (it needs logits). Set the sampling in the client's isolated settings (bare
registry ids such as `temperature`/`topP`/`topK`), and verify from the engine's own `SAMPLING request=… temperature=…`
line, never from the client config. Same profile for every arm; never shorten reasoning or sampling in one arm.

## 4. Gate every arm

- **Activation evidence per arm**: print the effective dispatch once at startup (split mode, kernel layout/rows, GQA
  geometry, MTP depth, whether the sampled path was requested, graph mode, path-changing env). An arm whose log does
  not show its candidate path is a failure, not a neutral result.
- **Matched configs**: assert the arm configs differ only in the one intended field; fail closed otherwise.
- **Power/host state per row**: read the cap from sysfs and record it; a wattage sample is not a cap check.
- **One lock for the whole run set**: per-session locking leaves gaps that a waiting peer takes, and the next arm
  dies on acquisition.

## 5. Compare work, not just rate

Pooled throughput = total generated tokens / total inclusive decode time across the arm. Report per request: occupied
context, fresh vs reused prompt tokens, generated tokens, decode ms, speculative counters, actual depth, tool success,
task wall time. If the arms diverge in context or task completion, say so and do not present an unmatched pooled rate
as a speedup. A faster arm that fails the coding task is not an improvement.

## 6. Correctness beyond one gate

One prompt, one seed, 128 tokens proves almost nothing. Cover: several seeds and lengths, greedy and sampled, and
the *transitions* — warmup then drafted request, greedy then sampled, diverging prefixes, tool-turn reuse,
cancellation mid-generation, and exact output limits. Compare against the no-speculation arm with the same seed.

## 7. Build and preservation traps

- `cmake --build … | grep …` hides the exit code; it can leave the OLD binary in place while the run looks fine.
  Capture output to a file, check `rc=`, then confirm the new sha256 **and** a new string in the binary.
- A preserved binary must be mode **555**; `444` cannot execute (`PermissionError` at engine spawn).
- A piped/compound command's exit code is not its last component's.
- The first run after a rebuild loads much slower (kernel-cache JIT) — never time it.
- `timeout N flock … BIN` signals the wrapper, not the engine: use `setsid` plus a process-group kill.
