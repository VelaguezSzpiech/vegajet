---
name: moe-spec-decode-triage
description: "Decide whether speculative decoding (MTP/draft) can beat no-speculation on a MoE model on a given box: depth sweep first, then the efficiency rule, then the measurements that separate architecture from hardware."
---

# MoE speculative-decoding triage

Use when asked "[quote removed]" or "[quote removed]" on a MoE model.
Produces a verdict backed by measurement instead of flags.

## 0. Sweep depth before concluding anything

The sign of the effect flips with populated context. Measured on a 256-expert MoE (qwen35moe, IQ2_S
experts, 2x MI50, f16 KV, layer split), identical config: **+18.7% at 16391 tokens, -7.0% at 28882 tokens**.
A single-depth verdict is worthless. Read `prompt_n` from the result JSON and run at least two depths, ideally
four (8K/16K/24K/29K).

## 1. Prove the draft head is actually loaded
Run the server with and without the spec flag and diff the loader warnings:
- spec OFF: every draft-head tensor prints `unused tensor blk.N.nextn.* -- ignoring`
- spec ON: zero such warnings, plus `creating MTP draft context against the target model`
If both look the same, the head is not being used and nothing else matters.

## 2. Get the real depth, never the label
Harness payloads are routinely mislabelled (a "16K" payload measured 27666 and 28882 tokens on this box).
Verify with `llama-tokenize -m <model> -f <prompt> --ids | wc -w` before trusting any depth claim.

## 3. Compute pass efficiency, not throughput
From `predicted_per_second` and the log's `mean len`:
```
pass_ms   = 1000/tps * mean_len
ratio     = pass_ms / decode_step_ms          # decode_step_ms = 1000/no_spec_tps
pass_ratio = ratio
efficiency = mean_len / ratio                  # must be > 1.0 to win
```
Report the table. Efficiency varies with depth (see 0), so report it per depth.

## 4. Explain the ratio: distinct experts, and attention's share
The ratio has two drivers:
- **distinct experts**: with `n_used` of `n_experts` and R rows, expected unique =
  `n_experts*(1-(1-1/n_experts)^(n_used*R))`. MoE 8/256 with 4 rows is ~30 unique vs 8 for one token (~3.75x).
- **attention share**: a verify pass multiplies attention by ~R while expert work is depth-independent, so the
  ratio grows with context. This is why shallow depth can win where deep context loses.
Dense models share one weight matrix across rows (~1x) and win easily. Check the GGUF: no `ffn_gate_exps`
tensors means dense.

## 5. Rule out the cheap levers before blaming architecture
Check defaults with `--help` first; several are already optimal and passing them proves nothing:
- `--spec-draft-backend-sampling` (often enabled by default)
- `--spec-draft-sampling` (greedy for temp 0)
- `--spec-draft-type-k/v` (f16 is usually best)
- `-ub/--ubatch-size` (only matters if verify width exceeds it)
`--spec-draft-p-min` is a **variance trap, not a lever**: it truncates the draft loop, so a high value narrows
passes and inflates graph rebuilds. A run comparing p-min 0 vs 0.75 can show +25% purely from variance — check
`graphs reused` in the log (26 vs 52 was the whole difference) before believing it.

## 6. Establish the hardware regime
Pull telemetry during a live run and check:
- memory clock pinned at max + gfx activity ~100% + power pinned at cap => ALU/dequant-bound, so multi-row
  passes scale linearly in rows
- low memory-controller use with high bandwidth demand => dequant-bound (table-lookup quants like IQ2_S are
  expensive on gfx906; Q4_K/Q6_K dequantize far more cheaply)
- effective bandwidth = bytes_per_token / decode_ms against the card's theoretical peak; ~15% of peak with the
  memory clock at max means compute-bound, not bandwidth-bound
- multi-GPU: sample both cards' `gfx_act`. Layer split alternates cards (measured 35.7% of working samples
  one-card-only); tensor split engages both but PCIe allreduce can cancel the gain. Never assume 2 cards = 2x.
  Check `current_link_speed`/`current_link_width` per card before blaming the interconnect.

## 7. Verdict shape
Either a config that beats the matched no-spec baseline **at the same depth**, recorded with run ids; or a
statement of the blocker naming the dominant cost, the measured ratio at each depth, and what would have to
change (cheaper-dequant quant, higher power cap, better allreduce, denser model). Never conclude "it is
arithmetic" without the per-pass breakdown, the distinct-expert count, and at least two depths.
