# Optimization knowledge base

- [Factory certification and starting queue](../STATE.md): `tools/vj_auto.py --model <gguf>` drives the model-level campaign.
- [Theory](THEORY.md): calibrated ceilings and measured hardware floors.
- [Dead-end seed](DEAD_ENDS_SEED.md): archived evidence, available without local runs.
- [IQ fixture and pair eligibility](../qualification/EXPERIMENT_LOG.md#native-15--iq-fixture-and-pair-eligibility): selector coverage and the bound-memory proof required before fusion.
- [Local optimization loop](LOOP.md): `tools/vj_loop.py`, the per-spec entry point for spec selection, workers, review, knob sweeps and judging.
- The judge writes `state/vj_opt.db` and regenerates the local `EXPERIMENT_LEDGER.tsv` (40 newest results) and `DEAD_ENDS.md` (seed plus 12 measured rejections). SQLite is the full history. These outputs and `runs/` are not tracked.

- [Cross-harness run handoffs](HANDOFFS.md): short public evidence and next actions for reports. `python3 tools/kb/search.py TOPIC --include-handoffs` searches these alongside the curated historical KB. Read `docs/kb/handoffs/*.jsonl` or run `python3 tools/vj_handoff.py report` in a fresh checkout.

## Grade a change

```sh
tools/vj_judge.py --tier 0   # --isa-build defaults to $VJ_ISA_BUILD, else $DEV_BULK/vj-universal/gpu-gate
tools/vj_judge.py --tier 0 --isa-build "$GPU_BUILD" --parent-sha "$BASE_SHA" \
  --baseline-repo "$BASE_REPO" --baseline-build "$BASE_BUILD"
tools/vj_judge.py --tier 1 --op gemv --isa-build "$GPU_BUILD"
tools/vj_judge.py --tier 2 --cpu-build build-cpu
tools/vj_judge.py --tier 3 --parent-sha "$BASE_SHA" --baseline-build "$BASE_BUILD" \
  --isa-build "$GPU_BUILD" --model "$MODEL" --prompt "$PROMPT" --tp 3 --tokens 64
```

Tier 0 builds incrementally and checks the manifest, strict spill/size/ISA rules and privacy. The strict check grades affected code objects (a model-independent reference object for host-only changes); the normal build still gates all objects it generates. A legacy lane-only spill waiver is not accepted on an affected object. Tier 1 is optional and an omitted operator is logged as unmeasured.

After a CMake or manifest edit, Tier 0 scans every code object unless given a separate clean parent checkout with matching build settings. With that baseline it compares the generated Ninja rules and inputs, applying the same strict limits to new or changed code objects and conservatively scanning rules with unknown generated inputs. A manifest edit still triggers a full scan unless the generated gate table matches byte-for-byte. Adding a host benchmark target that only consumes existing code objects does not modify their build rules.

Tier 1 GPU operators are `gemv`, `router_topk`, `hc_epilogue`, and `ar_bar0`. Each builds its standalone target and gated code objects, then runs under the rig queue with thermal and ECC monitoring. The CPU oracle checks poisoned-output writes, three identical trials, and an in-place input mutation before fenced timing. Effective weight bytes/s is not a hardware HBM counter. The physics check compares each shape to the matched card's `hw_profile.json` calibration (physical memory-clock estimate or reference ceiling when missing). BAR0 reports both collective latencies, not HBM throughput. The JSON in `runs/op-*/operator.stdout` includes timing, bandwidth, and efficiency for every shape. Top-level metrics and the SQLite row use the middle shape by latency (upper middle for an even count).

Tier 2 runs parallel CPU CTest and the installed optimization tool tests. Only exact names in `tools/vj_baseline_xfail.txt` are excluded; similarly named tests remain active. Add `--model`, `--prompt`, `--isa-build` and `--baseline-build` for optional tiny-model GPU token parity.

Tier 3 requires a clean baseline checkout at the parent SHA, matching production build settings, a local model and an active guarded GPU lease. Each arm drops the first sweep sample and takes the median of three production `decode_ms / emitted_tokens` samples. The native `--sweep-token-ids` report supplies exact IDs from those same samples; it does not select profiler kernels or perform output I/O inside the measured interval. All samples and arms must agree in token IDs. After thermal/ECC validation, the candidate must beat **both** flanking medians by strictly more than 1.0%. The guide's builds use Ninja; use `--configure` to initialize a missing build and set `VEGAJET_ROCM_PATH` for GPU configuration.

Exit codes: `0` pass/keep, `1` build/ISA fail, `2` parity/smoke fail, `3` no speedup, `4` environment blocker. A pass at one tier does not confer a pass at a different tier.
