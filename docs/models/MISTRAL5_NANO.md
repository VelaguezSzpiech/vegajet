# Mistral 5 Nano (NemoChonk-Nano-95B-A7B) on three MI50 cards

Own VegaJet engine (`tools/m5n`, kernels `ops/kernels/m5n`), no llama.cpp. Updated 2026-12-29 with 10×250K long-swarm support, row-scaled INT8 BAR0 exchange (`--turbo`), gated K2 MTP, and 16K reply limit.

    ./vegajet-run build spine
    ./vegajet-run download mistral-nano             # 55 GB, checked
    ./vegajet-run build mistral-nano --long-swarm   # 10x250K 20-bit kernel ABI
    ./vegajet-run serve mistral-nano --chats 10 --ctx 250880 [--turbo]
    python3 tools/m5n/nano.py chat                  # in a second terminal; or: nano.py ask "question"

Programs use `http://127.0.0.1:8137/v1` (OpenAI style, no key, this computer only, model name `mistral-5-nano`).
The weights have their own licence (Mistral 5 Ecosystem Open-Weight License); read `LICENSE.md` beside them.

## Speed, measured 2026-12-28–29 on 3× MI50 (175 W, 1140 MHz)

| Case | tokens/s | Quality / Notes |
|---|---|---|
| 10 active 250K sessions, Q8 (default) | **89.05** median / 87.61 slowest per chat | 638/640 top-1, mean KL 0.00080, 30/30 facts |
| 10 active 250K sessions, Turbo (`--turbo` INT8 BAR0) | **93.30** median / 92.25 slowest per chat | 634/640 top-1, mean KL 0.00175, 30/30 facts |
| One chat, plain / MTP drafts (earlier short-context) | 214 / **272** (1.27× plain) | Greedy, gated K2 MTP |
| Reading 249,984-token cached prefix (10 slots) | 91.55 ms median | 0 pauses, 0 UE/DE |

## Limits

- Greedy decoding only; 16,384 max output tokens per turn.
- Up to 250,880 tokens per chat across 10 private K8V4 slots (`--long-swarm`).
- Unified HBM/junction/VrMem1 thermal guard enforced by `vegajet-run` (`95/80/126 °C` hard stop). Do not raise prefill chunks past 32 rows.

## External agentic quality: OpenEvals v0.3

**Routing takeaway:** Mistral 5 Nano (NemoChonk-Nano-95B-A7B) is a strong candidate for
checked terminal and coding tasks. For a swarm, compare **verified tasks completed per
minute** on the same fixtures, effort, context and number of workers. This leaderboard
does not measure our native pack, the optional Nano LoRA, or MI50 throughput.

Hugging Face OpenEvals, v0.3 released **2026-12-31**, checked **2027-01-02**.
Each index is the equal-weight mean of DeepSWE, Terminal-Bench **2.1** and
AutomationBench. The Pi agent used a 262,144-token context with compaction.
The effort labels belong to each model; max, high and xhigh are not a common
reasoning-token budget. Scores are percentages, not tokens/s. Intervals below
are the leaderboard’s 95% run-to-run intervals on its fixed tasks, not intervals
for a measurement of VegaJet.

| Artifact and engine | Effort | Index (95% interval) | DeepSWE | Terminal-Bench 2.1 | AutomationBench | Attempts by suite, in table order |
|---|---|---:|---:|---:|---:|---:|
| Nano EXL3 3.12 bpw, TabbyAPI | max | 73.13 (70.1–76.1) | 67.6 | 89.8 | 62.0 | 1 / 1 / 1 |
| Nano EXL3 2.12 bpw, TabbyAPI | max | 69.80 (66.8–72.8) | 64.5 | 85.2 | 59.7 | 1 / 1 / 1 |
| Nano GSQ-RCO IQ2_XXS, llama.cpp | max | 68.83 (67.1–70.6) | 66.5 | 82.6 | 57.4 | 3 / 3 / 3 |
| HY4.1 Flash INT4, vLLM | high | 68.43 (65.5–71.4) | 64.2 | 78.4 | 62.7 | 3 / 3 / 3 |
| Qwen4-35B-A3B UD3.5 Q4_K_XL, llama.cpp | xhigh | 59.73 (58.0–61.5) | 58.2 | 68.2 | 52.8 | 3 / 3 / 3 |
| DeepSeek-V4.1-Flash UD-IQ1_S, llama.cpp | max | 75.20 (72.7–77.7) | 83.0 | 81.2 | 61.4 | 1 / 2 / 3 |

- The strongest Nano result was terminal work (89.8); business automation was
  weaker (62.0). Each EXL3 row has only one complete attempt per suite. The
  leaderboard’s paired comparison did not resolve 3.12 vs 2.12 bpw
  (difference +3.20; 95% interval −0.58 to +7.03).
- The EXL3 runs used ExLlamaV3/TabbyAPI on RTX PRO 6000. EXL3 is **not**
  a drop-in format for VegaJet’s native gfx906 path. Even the GGUF row is a
  different pack and engine. Neither a rank nor a small download demonstrates
  per-card fit, simultaneous context capacity, or speed on the MI50s.
- Keep the native rig results above separate. To qualify a routing change,
  replay the same held-out terminal edits, coding tasks and multi-step tool
  calls against the existing Nano and alternative workers. Record the pass
  count, retries and wall time as well as accepted tasks/minute. Direct
  nano-loop delegates cannot browse: the coordinator must supply the relevant
  evidence in their task context.

Pinned sources: [methodology](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/blob/203ff3c2286625f273e6a1f09932060ee33c265c/methodology.html),
[index and per-suite results](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/blob/203ff3c2286625f273e6a1f09932060ee33c265c/index.json),
[paired comparisons](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/blob/203ff3c2286625f273e6a1f09932060ee33c265c/ties.json),
[artifacts, hardware and memory assumptions](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/blob/203ff3c2286625f273e6a1f09932060ee33c265c/results.json).
