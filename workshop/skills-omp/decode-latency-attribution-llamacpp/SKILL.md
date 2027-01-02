---
name: decode-latency-attribution-llamacpp
description: "Find where a llama.cpp/GGML decode's time goes on a multi-GPU box (latency vs bandwidth), using the fork's own counters and env instruments instead of an external profiler, then A/B one factor per arm inside a brokered GPU window."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Decode-latency attribution for llama.cpp/GGML

Use when a multi-GPU decode is slower than the published reference and you must find out why before
changing code. Do not start from kernels; start from arithmetic.

## 1. Prove the regime (no GPU window needed for the reasoning)

1. Get tokens per verification forward from the suite's own output: `srvbig.py`-style lines report
   `N tok ... draft accepted/drafted`. With MTP depth 2 and ~76 % acceptance, a forward yields ~2.9 tokens.
2. Per-forward time = tokens_per_forward / measured t/s. Compare it with per-rank weight bytes ÷ HBM peak.
   Example: 52 ms observed vs 8.8 GB / 1024 GB/s ≈ 9 ms ⇒ **18 % GPU utilisation ⇒ latency-bound**.
3. If utilisation is low, the levers are per-forward host costs (logits transfers, sampler, syncs,
   cross-device reductions, draft-token round trips). If it is high, it is a kernel/quant problem.

## 2. Instruments that need no profiler

| env | what it gives |
| --- | --- |
| `LLAMA_SPEC_TIMING=1` | per draft call: catch-up, decode submit, sample + sync, **GPU wait**, between calls |
| `GGML_CUDA_OP_PROFILE=3` | per-node GPU totals, async (event pairs per graph) = true GPU time with a full queue |
| `GGML_CUDA_OP_PROFILE=1` | shares only (syncs after every node) |
| `GGML_CUDA_OP_PROFILE_TRACE=<dev>` + `_SKIP` / `_N` | execution-order dump for one device |
| `GGML_CUDA_DISABLE_GRAPHS=1` | required companion for op profiling |

The op profile prints **only at exit**: stop the engine gracefully (`docker stop -t 60`), never `rm -f`,
or the table is lost.

## 3. Known structural facts to check before hypothesising

- **Sampling**: under `-sm tensor`, `llama_context::set_sampler` refuses backend sampling, so every row pays a
  full-vocab logits copy (vocab × 4 B, ~1 MB) plus a vocab-sized host array in `common/sampling.cpp`
  `set_logits()`. The drafter's `top_k` backend chain also fails to install. Verify-side GPU sampling is
  gated by `n_outputs_max_per_seq`, which `common_base_params_to_speculative()` leaves at 1 for
  `draft-mtp` — so a patch can only fix the drafter half unless you also raise that.
- **Cross-GPU all-reduce** runs once per *subgraph boundary* (`ggml-backend-meta.cpp`), host-staged when peer
  access is absent. Cheap decisive test: `-sm none -dev ROCm0` at the same context.
- **Prefill depth curve**: measure it — a cold deep prompt easily exceeds a 1800 s window.

## 4. Run one factor per arm, inside one window

- A sweep script with per-arm overrides (`LABEL:KEY=VALUE;KEY=VALUE`), each arm: fresh engine load → the
  author's suite → teardown → evidence (`kfd` users, container count). Cap: 4 declared loads per window.
- Give **every** arm the same fixed greedy prompt and save its text: a sampler or fusion change that alters
  the token sequence must be visible as a text diff, not hidden behind a t/s win.
- Compare arms with per-prompt deltas, not just aggregates; flag code-writing prompts that got slower.
- Validate the whole arm plan with a `DRY_RUN=1` that prints the resolved argv before spending a window.

## 5. Candidate isolation

Copy the reference tree (with its build dir) to `<project>/cand/src`, patch behind an **env-gated opt-in** so
one binary serves as both control and candidate, and rebuild only the target:

```sh
sudo docker run --rm -v $PWD/cand/src:/src -w /src <image> bash -lc 'cmake --build build --target llama-server -j 20'
```

No GPU device is needed to compile. Record hashes honestly: the `llama-server` executable hash may not change
because the patch lives in `libllama.so` — cite the library hash as the discriminator.

## 6. Broker hygiene (gpuq-style shared cards)

- Launch arms detached (`setsid nohup ... &`) plus a watchdog that removes a leftover engine container when the
  wrapper dies: an abnormal exit leaves the container holding ~16 GB while the broker reports the window FREE.
- `gpuq`'s state lock times out under contention and the client then **silently drops your queue slot**; wrap
  `gpuq run --wait -1` in a retry loop.
- After any abnormal window end, check `docker ps`, `kfd` users and VRAM before trusting `gpuq status`.

## 7. Stop rules

Write the acceptance rules **before** the data (<3 % reject, 3-5 % keep if simple, >5 % investigate), require the
real agent-turn harness to stay green, and abandon a direction after three consecutive failures.
