# Rerouted expert replay — conservative pruning screen

## Verdict after the workshop release (2027-01-02)

**Research screen only; do not prune a fleet pack.** The new evidence changes the experiment. No production path, kept-expert list, card allocation, or kernel changes here. This is not a reason to run DeepSeek hard pruning again.

- **DeepSeek:** the [IQ1_S close-out](../../workshop/ds41-iq1m/noram/REPORT.md) measured one chat and one code text (1,024 tokens each; six-row steps, not six parallel chats). Hard cuts of 8% / 17% worsened chat KL to the original by **+0.064 ± 0.025 / +0.125 ± 0.041** relative to full IQ1_S; code deltas were −0.001 ± 0.001 / +0.002 ± 0.004. These are historical measurements for those masks, not measurements of PURGE or of the IQ1_M fallback. The owner closed that pruning lane. Do not copy a mask from this experiment into either fleet pack.
- **Nano:** an [actual top-10 ID capture](../../workshop/mri/all-engines-20261227/nano/mri_experts.csv) supports baseline batch-union and exposure analysis. It does **not** contain the expert output vectors, all candidate ranks or their gate weights that reconstruction requires. A real four-chat decode step at 8K touched **35.75 distinct experts on average per backbone MoE layer** (max 40). That is not C=8–10 or 250K evidence.
- **HY4.1 / Qwen4:** kernel-launch timings, packed-weight measurements and expert counts are not rerouted teacher outputs. No mask, draft-acceptance, long-context, per-chat speed, or quality claim for either engine.

### What the actual Nano routes establish

`tools/rerouted_route_coverage.py` accepts the ID-bearing MRI CSV, not a histogram or a kernel trace. It recomputes row/pick/distinct/busiest counters, checks all TP rank copies agree in order, counts one logical batch/layer, and excludes negative-layer draft records. It never writes a mask. Calibration captures are named before the comparison. At each requested cut it reports the minimum and maximum **original held-out picks** that any equally frequency-ranked cold cut can hit; it never learns a mask from held-out ranks. The bounds are exact for that frequency-based question, **not** predictions of the optimized teacher algorithm or quality.

```sh
python3 -B tools/rerouted_route_coverage.py workshop/mri/all-engines-20261227/nano/mri_experts.csv \
  --expert-count 512 --top-k 10 --tp 3 --calibration-trace nano-read-1-600 \
  --heldout-trace nano-decode-1-8000 --heldout-trace nano-decode-4-8000 \
  --heldout-trace nano-draft-4-8000
```

[Recording conditions](../../workshop/mri/all-engines-20261227/nano/SUMMARY.md): historical 200 W, one profiled step; no run on the reviewer's GPUs. These are held-out **trace IDs**, not independent prompts. The full CSV has 861 rank records (287 triplets; 280 backbone and 7 draft). The command uses 339 records (112 backbone groups and 1 excluded group). Its one 32-row calibration step observed only **72–196 of 512** experts per layer. At 10% (51/512 per layer), **all 28 layers have tied cutoffs**:

| 8K held-out trace | Original picks | Original union mean / max | Original picks a tied 10% cut could touch |
|---|---:|---:|---:|
| Plain, one chat | 280 | 10 / 10 | 0–213 |
| Plain, four chats | 1,120 | 35.75 / 40 | **0–669** |
| Draft verification, four chats (7 backbone rows) | 1,960 | 52.71 / 63 | 0–1,239 |

An expert absent in this short calibration is **unknown, not expendable**. The cut is underdetermined even at 10%; do not promote one using an arbitrary ID tiebreaker. Plain C=1 still makes ten picks per layer after a legal cut; fewer stored weights need not mean fewer decode bytes. Distinct original IDs alone cannot price post-prune HBM traffic, BAR0 synchronization, DDR4 spill, headroom or tok/s.

### Hardware evidence and simulator limits

- [DeepSeek q-ref1 layer records](../../workshop/ds41-iq1m/noram/work/out/q-ref1/layers.tsv): summed across eight recorded steps, 492,226,560 tier bytes and 20.639 ms in the tier-wait counter. This is baseline activity, not wall time saved by pruning; the rows do not contain replacement expert IDs or outputs.
- `tools/iron_rule/iron-rule ram --model ds41_iq1m_tp3` returned a **BOUND** for its *different* sealed one-row IQ1_M configuration: resident 29.805 / 29.356 / 29.805 GiB and 30.368 GiB host, 5.856 expected misses/step at an assumed 2.44% miss rate. It does not include 1M index-selection growth. Keep the 30.2 GiB/card limit and real slow-rank PCIe waits; do not extrapolate to concurrent sessions or subtract cut percentage from latency. `inspect --hw 3x_mi50_gfx906 --model nemochonk_nano_tp3 --workload all` correctly reported no sealed Nano measured baseline.
- Inspected the SHA256-checked public `workshop-logs.tar.zst` and `ds41-step-traces.tar.zst` release inventories. Step/launch timing, summary tables and selected-ID telemetry cannot be converted into frozen teacher expert vectors. No eligible real all-candidate teacher capture was available for the screened path.

## Teacher reconstruction method

Based on [PURGE](https://arxiv.org/abs/2612.50731), a joint reconstruction approach that accounts for routing changes and gate renormalization. This is an independently implemented replay screen, **not** an implementation of its convex surrogate or a reproduction of its reported benchmarks. The current [DeepSeek recipe](../DEEPSEEK-V41-MI50-RECIPE.md) already uses REAP/co-routing with pinned experts. This tool adds exact candidate reconstruction for a layer whose native routing can be represented as a fixed rank order of eligible experts; it does not replace the packer's masks.

### Prepare locally, off the cards where possible

The external calibration runner is not included in the repository. Extend its existing frozen teacher capture to export one JSONL file per layer. For each calibration or held-out token, provide:

- `split`: `calibration` or `heldout` (disjoint windows, selected before optimization).
- `batch`: stable identifier for the actual simultaneous token step, unique across the split (not a per-document counter); file order need not match step order.
- For a screened experiment include `cohort` (e.g. chat/code) and `source_id` (opaque ID of an independent source document, **not** a token or row). Documents cannot appear in both splits or multiple cohorts. Labels and source IDs must not contain prompts or personal data.
- `token_weight`: optional positive weight (e.g. predetermined response-role weighting), default 1.
- `candidates`: ordered **native eligible** expert ranks with integer `expert`, positive pre-renormalization `gate`, and the actual expert `output` vector before gate weighting at that layer input. Include the native selected top-k plus enough fallback experts. If available, capture all eligible expert outputs on a small sample. Do not truncate to the selected experts only. No prompts or raw activations should be committed or shared.

Example schema for a toy two-rank trace (illustrative, not measured):

```json
{"split":"calibration","batch":"step-1","token_weight":1,"candidates":[{"expert":0,"gate":0.8,"output":[1,2]},{"expert":1,"gate":0.2,"output":[3,4]}]}
```

The method is valid only when rerouting means taking the first k remaining candidates and renormalizing their positive gates. If deleting an expert changes grouping, score corrections, availability, capacity limits, or ranking itself, **do not** apply this replay as an exact native-model screen; capture/evaluate those counterfactuals using the native router instead. Frozen teacher layer inputs do not account for upstream errors from deeper pruning. Functional weights, if used, must be chosen without looking at held-out results.

```sh
python3 -B tools/rerouted_expert_replay.py layer.jsonl \
    --expert-count 384 --top-k 6 --drop-percent 10 20 30 \
    --pin 12 --pin 47 > replay.json
# Optionally restrict pruning to the currently retained layer experts with
# --initial-keep kept-layer.json (a JSON array of IDs).
python3 -B -m unittest discover -s tests -p test_tools_rerouted_expert_replay.py
```

The numbers in the command are examples; substitute actual pins and expert counts. The tool uses NumPy and streams the capture once per evaluation pass. Start with a small disjoint set of representative windows and one layer. Full-rank, full-width JSONL outputs are expensive: no capture happens in this command. Swap selection evaluates up to 64 fixed candidates per pass, at most three passes, and uses calibration only. For each pruning rate, it compares a REAP-like weighted saliency baseline to the refined mask and reports weighted reconstruction relative L2 plus the mean/max union size across actual recorded batches on **both** splits. Reference reconstruction remains that of the unpruned teacher. For existing masks the initial reconstruction is reported separately. An incomplete capture or zero reference norm produces `complete: false`, with no quality or candidate union estimate. No unsupported candidate is promoted. The tool logs only aggregate metrics, mask IDs and checksum; review summaries before publication.

## Quality gates and next step

Preregister a meaningful layer-output relative-L2 limit **before** replay and freeze the splits, cohorts, and source sampling. To enable the *layer* screen, append `--require-cohort chat --require-cohort code --max-heldout-relative-l2 "$LIMIT" --min-sources-per-cohort 3` to the teacher command. The source count defaults to three, not a statistical qualification. Missing required cohorts, missing counterfactuals, too few independent held-out sources, or a failing observed cohort reject the candidate even if pooled error passes. Invalid input: exit 2. One or more screened budgets rejected: JSON report plus exit 1. Without preregistration the result is `not_assessed`, never approval. A `pass_layer_only` neither proves downstream quality nor authorizes new weights.

If a future **non-fleet, explicitly scoped** experiment has an eligible teacher, keep that capture local. Do not treat coding success as a chat/agent or fact-retrieval proxy. Only after independent whole-model comparison (see [AutoCut's fixed-suite, KL and per-task gates](../specs/AUTOCUT.md)), representative concurrency and long-context tests, actual per-rank packed bytes and paired rig trials could a separate proposal assess deployment. This draft stops before that.

**Offline verification on the workshop revision `a0442d54`:** 15 focused tests pass, including the original seven; brute-force agreement on tie bounds, disjoint-source and per-domain vetoes, and a real MRI CLI regression. Registered CTest `test_tools`: 49 tests pass. Relevant Iron Rule RAM/offload/compiler-gate suites: 24 pass, 5 skip for absent optional measurement inputs/code objects. Bundled IronGate: the unchanged main self-test's two numerical probes fail on the hardcoded missing ROCm objdump, although 59 timed kernels pass. Paired with only [#15's tool lookup](https://github.com/VelaguezSzpiech/vegajet/pull/15) in a temporary copy and LLVM 21: **ALL PASS**, 45 value + 3 barrier checks; 59 whole-kernel forecasts, mean absolute error 6.6%, worst 27.9%. No kernel changed, so there is no candidate-vs-control kernel forecast. The simulator does not validate MoE quality, host-link stalls or a prune speedup. Full native engine build, end-to-end teacher evaluation, physical GPU and multi-session performance were not run.

```sh
python3 -B -m unittest discover -s tests -p 'test_tools_rerouted*.py'
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON
ctest --test-dir build-cpu -R '^test_tools$' --output-on-failure
python3 tools/irongate/selftest.py
```

## Other scout leads reviewed, not ported

- [Slow-link CPU experts in Strata #13154](https://github.com/Niko1221/Strata/pull/13154): NVIDIA V100 measurements do not measure gfx906 CPU/DDR4 behavior. Existing `tools/iron_rule/engine/offload_model.py` already compares CPU-expert execution/PCIe streaming and `tools/iron_rule/engine/ram_tier.py` replays actual routes/cache misses using per-rank cuts, per-link bandwidth and the slowest-rank wait. Do not duplicate those tools or assume a generic 9 GB/s cutoff. A useful next experiment needs local CPU-expert duration, activation transfer/sync and PCIe copy timings on the same captured C=1/C=2 workloads. Then extend the rank-aware replay with measured CPU alternative costs if competitive.
- [BP211 progressive MXFP4](https://arxiv.org/abs/2612.50342): Blackwell native FP4 hardware is unavailable here; the paper reports no C=1 cold prose win over the flat path. VegaJet's [measured lessons](MEASURED_LESSONS.md) already record failed 2-bit expert quality and compute-bound T3 unpacking. No new kernel without an independently designed INT4 arithmetic baseline, actual repack data, quality gates and measured savings.

Draft only. No human DCO sign-off, automatic merge, live GPU use, or fleet weight change.
