# HY4.1 campaign results • December 29, 2026

**Release decision — hold.** No production changes were installed. A real thermal trip stopped the second job after the long retrieval succeeded. Exactness also failed on repeated requests without caching. No new optimization is certified. The [implementation sequence](IMPLEMENTATION.md) puts telemetry and correctness ahead of throughput.

## What ran

[Experiment register](results/status.csv), [capacity checks](results/capacity-status.csv) and [other packs](results/packs-status.csv) account for all 55 IDs. Eight IDs have some device evidence, including controls and one failure. Sixteen have partial CPU tests or failure reproductions. Two have design review only. The other 29 require code, prerequisites or model/data assets. IDs overlap in their underlying workloads. These counts do not represent 55 completed A/B tests. The 60-case diagnostic was prepared and its answer controls checked. It has no model results. Real repository-level solved tasks/hour remains unknown.

The first installed run used three MI50s, bab54646-thermal90, default overlay, 1048576 allocation, Q5 and 69 requests. The second used the same installed runtime with stock weights, 262144 allocation, Q8 and the opt-in legacy RAM cache enabled at the server. No user-facing settings changed. Neither was a new kernel build. The unified adapter and installed server passed the text golden tests. The public build script staged the adapter, not an independent hardware engine. Hardware comparisons between these two configurations cannot isolate weight or cache effects. [Inventory](results/inventory.log) · [overlay results](results/summary.log) · [stock replay](results/stock-summary.log)

### Safety stop

The 1M-allocation job ended normally with reported peaks of 70°C HBM and 78°C junction. The 262K job reached those same maxima, yet the separate VrMem1 watcher recorded raw 128 at limit 128 at 13:07:32 CET. The queue job drained. The second chat probe returned HTTP 502 and the engine reported signal termination, exit 143. Both jobs reported no new GPU memory errors. No evidence that the hardware fault was a Python parser or HTTP failure.

The queue closed on a safety latch. The recovery dry run and recovery refused an armed thermal TRIPPED flag, and hold_diagnose.py --release refused too. No manual clearing, limit changes, card resets or reboot. [Recovery](results/recover.json) · [diagnosis](results/hold-diagnose.log) · [monitor](results/thermal.log)

The installed core/hy41_serve.hpp reads only HBM and junction in Serve::hot. The public core/spine/thermal_guard.cpp sysfs path looks for an optional VrMem1 label. The three cards exposed only edge, junction and mem. A [CPU test](results/thermal-test.log) confirmed soft pause at 122, continued pause through 117, resume at 116 and hard stop at 126 when that reading was supplied. With the optional value absent the evaluator returned continue at 78 junction and 64 memory. This explains a monitoring gap. It does not establish the physical cause of the temperature rise.

## Hardware observations

**Long read.** The stock 262144-token server processed 258048 input IDs from cold with zero reused tokens, reserving 4096 for output. It returned all seven generated reference codes in the requested order, placed near 1, 10, 25, 50, 75, 90 and 99 percent. Reading took 1137.754 s (18 min 58 s, 226.8 input tok/s). Output was 41 tokens at a reported 157.4 tok/s. This single synthetic test reached 258089 total IDs, not the last legal position. Both configurations rejected an input occupying the entire window or one more token with HTTP 400. The new 1M test only checked allocation, rejection and short workloads. The 1044480-prompt trial was blocked. [Long-read record](results/stock.log) · [overflow](results/limit.log)

**Decode.** Same short Python CSV request, no thinking, 160 tokens, five alternating raw/draft/raw and draft/raw/draft blocks. All 15 generated sequences and best-logit hashes matched. Median raw 94.2 tok/s, drafted 159.5. Median paired ratio 1.700× with exploratory block-bootstrap interval 1.513–1.854. This measures the existing drafter on one prompt, not a new improvement. A deliberately repetitive 8192-ID prompt produced 115.0 / 240.2 / 115.7 tok/s in raw/draft/raw order, with equal output and hashes. Do not extrapolate the copy-heavy case to code.

**Queue scaling.** One burst per size, distinct short list requests, 64 generated tokens per client. Includes prompt processing, waiting and transport. No p95 claim.

|Clients|Aggregate output tok/s|Median first token ms|Slowest first token ms|
|---:|---:|---:|---:|
|1|101.27|180|180|
|2|109.45|495|808|
|4|100.31|1220|2150|
|8|101.78|2454|4635|

Both Python adapters hold a single generation lock. Four clients have 0.99× the single-client aggregate rate. A registry entry of four chats cannot certify four active slots.

**Reasoning.** On six simple arithmetic requests per mode both were correct 6/6. High used 460 generated IDs and 4.216 s, direct used six IDs and 1.425 s. This supports a narrowly targeted routing experiment only. No intelligence or general coding improvement was demonstrated.

## Exactness and cache findings

* Overlay raw/off repeated twice at each length. At 128, 2047, 2048 and 2049 IDs hashes matched. At 2633 and 3497 they changed despite zero reuse and disabled drafting. The generated 12-token sequences remained identical across the four runs at each length. Both drafted repeats matched the second raw hash. The fourth request allowed live reuse but actually reused zero.
* Stock replay of the seven historical coding turns twice with cache off gave the same 56 generated IDs. First pass reproduced all seven historical G cold hashes. Second pass reproduced **all seven historical G warm hashes**, including the four changes. Equal per-case hash counts. The old mismatch therefore occurs independently of G. The cause of the state dependence remains open.
* With legacy RAM enabled, all 56 IDs matched again. Six hashes matched the second cache-off run. The rewind had 207 logged best values vs 21, so that comparison is inconclusive. The hash can include prompt positions as well as generated positions. Instrument committed positions individually before certifying restoration.
* Summed first-token times for seven turns were 60.15 s off, 75.58 s off again and 50.82 s with RAM/live reuse of 6524 input tokens. Order, heat and workload history confound speed comparisons. The separate 2113-ID prefix test passed fresh, live, branch, append, rewind, isolation, RAM and uncached ID checks. Fresh 10361 ms, live 48 ms and RAM 127 ms in a single sequence. The installed legacy RAM path has two entries and a 32768-token cut limit. The newer G branch was not installed or remeasured.
* Tests of the parser preserved four ordinary strings. A literal closing value special token corrupted a path and an embedded call special token dropped a call. A minimal offline schema validator passed 14 valid blocks and rejected 15 malformed ones. The fixed read schema is a regression fixture, not a production fix. [Reproduction](results/replay.log) · [fixture](results/tools.log)

## CPU and simulator results

**Highest-priority capacity experiment.** Packed far KV is replicated on every card. The source-derived [arena model](results/memory/REPORT.md) was re-anchored to actual logged bytes on all three cards. Rank 0's allocation was 32,010,937,344 bytes at 1M Q5 and 28,554,136,576 at 262K Q8. At 1M, 244.5 MiB planned free leaves only about 44 MiB beyond the 200 MiB reserve. The 262K launcher requests a smaller arena, so fitting two sessions requires resizing it.

|Independent workload|Replicated margin MiB|Sharded estimate MiB|
|---|---:|---:|
|2 × 262144 Q8|+1109|+3465|
|4 × 262144 Q8|−3354|+1358|
|8 × 262144 Q8|−12281|−2856|
|1 × 1048576 Q5|+44|+3253|
|2 × 1048576 Q5|−5726|+692|
|4 × 1048576 Q5|−17267|−4429|

[Calibrated projections](results/calibrated.log) assume the large arena, shared scratch, no shared prompt and original precision. The alternative stripes packed records by 128-token page across three ranks without replicating the far prefix. CPU tests reconstructed shuffled synthetic payloads byte for byte at 64/128/256-token page sizes for three depths. These are storage results only. Peer reads, synchronization, draft state, extra scratch, page metadata, fragmentation and simultaneous inference remain unmeasured. No four-agent or two-agent capacity certification. [Round trips](results/shards.log) · [placement scenarios](results/shards.csv)

**D01 indexed copy** passed 99,329 checks and identical simulated launch streams with indexing on/off. At 980144 synthetic prefix tokens the isolated host benchmark saved 570–761 µs/round for code and 567–804 µs/round for tools, depending on edits. Savings may overlap GPU work. Test it ahead of a new drafter. The map-backed suffix automaton tested here had identical acceptance counts on these cases but took about 1.2–1.3 seconds including construction at that length, compared with 2.2–2.8 ms for the index. Drop this implementation. [Independent CPU report](results/decode/REPORT.md) · [code](results/code-suffix.log) · [tools](results/tool-suffix.log)

**D02 sparse screening** passed 3,813,644 bound pairs, 22,995 refinement cells and CPU replay checks. The first 100-second simulator run timed out. A wrongly configured retry selected the small direct path at 980143 and failed. With the appropriate native comparison module, four-row screen/refine matched local and peer cells at 980143 on simulated rank 2 and 655359/655360/655361 on rank 1. The direct path matched at 8191. No GPU speed claim. During testing the bulk build tree disappeared. The rebuilt simulator and kernel hashes matched the independent pre-loss hashes. Logs in results/recheck-*.log and [deep simulation](results/sim-deep.log) supersede the earlier timeout. Some old build paths and scratch links are no longer available.

**Other screens.** The held-out width replay improved the modeled 1M profiles by about 1.6% and 1.2%, with smaller changes at 8K. Keep 0.80 and four rows until new hardware evidence. The offline Q5 scatter emulator passed 2/3/4 rows. Thirty-two reconstructed coding turns reproduced the 72.7% CPU reuse opportunity. In the separate 128-token-page study two-entry LRU had zero same-session hits in four-way round robin. Four entries reused 409344 IDs. Immutable common prefixes alone saved 192 of 4321 complete pages across the eight batches. Tokenizing a common 1059-ID template prefix once gave exact IDs across 555122 input IDs, 2.64 to 2.33 s in one ordered CPU run. [Width](results/width.log) · [cache](results/replay.log) · [offline suite](results/offline2.log) · [session and sanitizer](results/session.log)

## Remaining limits

* The initial 44 GiB of free AI staging grew to about 79 GiB during the run, but the separate full BF16 Engram table alone is approximately 127 GB. None of the four compatible alternative target packs was staged. The public generic planner rejected the split GGUF. TorchSpec preflight passed the configuration checks and failed on the missing HY41 English dataset. No weight, training or intelligence comparison ran.
* Other-pack screening was limited to launchers, registry and dry runs. Qwen4 caps at 122880. DeepSeek dry-run planned one 1M slot. The IQ1M registry entry lacks a chat server. Nano Fast documents four 262144 slots and one or two 1M slots. The ten-slot profile documents 250880 each. No other model was newly hardware-certified. [Pack inventory](results/packs.log)
* CPU tests are separate from device evidence. The 60-case pilot is synthetic and constrained to safe arithmetic expressions, two-file interface contracts, local tool schemas, arithmetic and text retrieval. It cannot replace a real repository benchmark. The host refused namespace creation for the isolated code runner. Generated code was not executed.
* The remaining prototype comparisons require actual engine changes. No hidden approximation, precision downgrade, truncation or serial replay counts as a successful concurrency test. The next steps and gates are in [IMPLEMENTATION.md](IMPLEMENTATION.md).
