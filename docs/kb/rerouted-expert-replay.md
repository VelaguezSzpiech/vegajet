# Rerouted expert replay — conservative pruning screen

## Scope and evidence (2027-01-01)

Based on [PURGE](https://arxiv.org/abs/2612.50731), a joint reconstruction approach that accounts for routing changes and gate renormalization. This is an independently implemented replay screen, **not** an implementation of its convex surrogate or a reproduction of its reported benchmarks. The current [DeepSeek recipe](../DEEPSEEK-V41-MI50-RECIPE.md) already uses REAP/co-routing with pinned experts. This tool adds exact candidate reconstruction for a layer whose native routing can be represented as a fixed rank order of eligible experts; it does not replace the packer's masks.

### Prepare locally, off the cards where possible

The external calibration runner is not included in the repository. Extend its existing frozen teacher capture to export one JSONL file per layer. For each calibration or held-out token, provide:

- `split`: `calibration` or `heldout` (disjoint windows, selected before optimization).
- `batch`: stable ID for the actual simultaneous token step; file order need not match step order.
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

## Test outcome and next step

CPU: seven tests pass using synthetic capture streams, including one case where a rank swap removes all synthetic reconstruction error relative to saliency alone. Synthetic 10/20/30% cases retain 9/8/7 expert unions with zero reconstruction error by construction; **these are not model measurements**. Existing CTest Python tools discovery includes the new test file. No real teacher trace, MI50 lease, whole-model comparison, or full CI run here. On the local rig, produce disjoint teacher traces from the original calibration runner, replay the current masks and 10/20/30% conservative cuts, then qualify only complete candidates against the unpruned teacher with existing AutoCut KL/quality gates, long-context retrieval and real decode/pre-fill timings. Estimate resident bytes using the packer's actual tensor sizes; a narrower union is not a tok/s claim. Retain the previous pack for rollback.

## Other scout leads reviewed, not ported

- [Slow-link CPU experts in Strata #13154](https://github.com/Niko1221/Strata/pull/13154): NVIDIA V100 measurements do not measure gfx906 CPU/DDR4 behavior. Existing `tools/iron_rule/engine/offload_model.py` already compares CPU-expert execution/PCIe streaming and `tools/iron_rule/engine/ram_tier.py` replays actual routes/cache misses using per-rank cuts, per-link bandwidth and the slowest-rank wait. Do not duplicate those tools or assume a generic 9 GB/s cutoff. A useful next experiment needs local CPU-expert duration, activation transfer/sync and PCIe copy timings on the same captured C=1/C=2 workloads. Then extend the rank-aware replay with measured CPU alternative costs if competitive.
- [BP211 progressive MXFP4](https://arxiv.org/abs/2612.50342): Blackwell native FP4 hardware is unavailable here; the paper reports no C=1 cold prose win over the flat path. VegaJet's [measured lessons](MEASURED_LESSONS.md) already record failed 2-bit expert quality and compute-bound T3 unpacking. No new kernel without an independently designed INT4 arithmetic baseline, actual repack data, quality gates and measured savings.

Base `0114a275b559f37c546d11670994c1a9346c5ffc`. Draft requires human DCO sign-off and full CPU/rig qualification before any change to fleet weights.
