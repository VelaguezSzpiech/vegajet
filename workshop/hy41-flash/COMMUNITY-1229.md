# HY4.1 Flash on three MI50s • community review, 2026-12-29

Scope is the local bab54646-thermal90 launcher and release/engines HY41 adapter. No installation or new GPU measurements. Community figures are author reports. Different GPUs, quantizations, sampling, output lengths and batch metrics preclude projecting their rates onto MI50.

## 1. Reduce repeated reading first

The installed hy41_serve.py:49–68 and unified tools/hy41/hy41_serve.py:51–70 serialize entire requests. The installed launcher does not expose the internal --prefix-ram option. Normal live reuse works within one conversation. Session affinity can help even before true batching.

CPU experiment, run python3 -B community_prefix_1229.py here. First eight reconstructed assistant turns per lane A–D, round robin, current tokenizer, high, shared system and two tool definitions from session_client.py. Reasoning omitted in the replay source. Compare longest common token prefix with previous prompt vs best of previous and last same-session prompt, rounded down to 128, reserving final token. Assumes retained state fits, no eviction, no generated suffix reuse. This is potential input work only, not the live cache algorithm or a speed measurement.

|Sessions|Total input IDs|Remaining, previous only|Remaining, per session|Reduction|
|---:|---:|---:|---:|---:|
|1|162941|41597|41597|0%|
|2|268178|252946|68370|73.0%|
|4|555122|523506|142834|72.7%|

Largest prompt 52,021, beyond the legacy 32K RAM limit. Port the RAM part of c8cbdc23 first. [Device comparison](sprint-1227b/requests/G-sessions.result.md) on stock, 4096 allocation, eight output IDs per request, cold first, showed summed TTFT 44.01 → 31.29 s for seven turns. All 72 IDs across nine pairs matched but only 3/9 best-logit hashes matched, including differences on a warm miss. Compare repeated fresh/off vs live vs RAM in both orders at 2047/2048/2049 and partial four-token pools. Compare first divergent layer, partial index pools, sliding-window ring, Engram history and positions. Separate baseline nondeterminism from restore defects before promotion. Scope shared prefixes to trusted groups. Measure restore and capture separately. [SGLang HiCache](https://www.sglang.io/blog/hy4.1-flash-day0-support) is a useful state checklist.

## 2. Preserve greedy output during decode

[Local timings and patch IDs](sprint-1227b/DECODE-LONG.md). Existing DFly2.1 Q8, confidence 0.80, suffix copy and up to four target rows already cover much of the community work. On one 980K follow-up, draft 2.622 ms and verify 15.028 ms out of 18.491 ms/round, with 1.781 commits vs 1.777 needed. A 10% verify time reduction alone would mean about 8.8% higher throughput at fixed acceptance and other costs. This is sensitivity, not a forecast. Test F-copy first (same proposals, estimated 0.25 ms/round, about 1.4% there). Separately test F-screen at 655360+ using its matching module and exact refinement. No raw gain from copy. Avoid reopening the [failed threshold sweep](DEAD_ENDS.md).

[SGLang](https://www.sglang.io/blog/hy4.1-flash-day0-support) verifies eight positions. Explore wider verification only after measuring extra accepted tokens per extra millisecond on code. [Basalt fork notes](https://github.com/jesdga95/basalt/issues/4478) suggest width-specific replay. Profile remaining dispatch stalls first given our prebuilt lists. Exclude its lossy expert skipping. [Maya](https://github.com/mw00/project-maya/releases) targets Intel SYCL and mixed layer splits. [Tandem](https://github.com/TandemLLM/TandemEngine/blob/main/README.md) split-K is CUDA-specific and changing reductions needs parity tests. [Bloomery](https://github.com/midagedev/bloomery/releases) reports greedy divergence from changing final-prompt-row batching. Keep the final row semantics fixed.

## 3. Scale independent agents

[Warpgrid](https://forums.developer.nvidia.com/t/warpgrid-v0-12-1-runs-hy4-1-flash-220b-fitq-2-0-3-05-bpw-on-1x-dgx-spark-at-127-tok-s-c-4-and-1-447-tok-s-16k-prefill/393822) packs target verification across slots and batches the drafter. Prototype two independent two-row sequences within today's four-row budget. Separate each slot's positions, masks, KV ownership, index pools, Engram history, commit/rollback, stop and cancellation. Share weight reads, preserve per-row arithmetic. Keep TP3 and the single-stream fast path. Start with a bounded total KV budget, never four full 1M allocations. Then compare four raw rows and wider drafted batches. [Radiance](https://huggingface.co/wimmmm/Hy4.1-flash-Radiance) reports 124.6 → 335.2 aggregate completion tok/s at 1 → 4 on four R9700s including prefill, with divergent draft streams. Use its workload design only.

## 4. Quality and release criteria

[Tencent](https://github.com/Tencent-Hunyuan/Hy4.1-flash) supports high and no_think. Keep high for reasoning and test direct mode separately on extraction. Forward reasoning_content consistently on tool continuations. Test forced tool selection and schema validity explicitly because the adapter only specially handles none. Installed test_text.py passed local golden fixtures. Compare stock and overlay on identical coding tasks with tests, invalid calls, retries, truncations, output tokens and wall seconds per solved task. [ISTA GSQ-RCO](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) IQ2_S scored 67.26 vs BF16 63.72 on DeepSWE but 74.16 vs 78.65 on Terminal-Bench, one run each. No direct comparison with our IQ3_S. Requires pack and kernel compatibility work. Keep weight changes, approximate attention and quantized collectives outside the exact track.

For each exact candidate run paired A/B/A with identical weights, cache format, allocation and thermal conditions at short, 8K, 64K, 200K and 980K. Compare every generated ID including reasoning and tools, best-logit bits and retrieval against serial raw. Report cold and warm TTFT, p95 queue and inter-token latency, per-stream and aggregate decode, acceptance by width, memory and solved tasks/hour at 1/2/4 clients. Include mixed long prefill plus short decode and cancellation. Keep device work behind vj and project GPU gates.
