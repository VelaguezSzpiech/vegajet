# Optimization knowledge base

- [Theory](THEORY.md): calibrated ceilings and measured hardware floors.
- [Dead-end seed](DEAD_ENDS_SEED.md): archived evidence, available without local runs.
- [Local optimization loop](LOOP.md): task specs, worktree execution, and the raw API worker.
- The judge writes `state/vj_opt.db` and regenerates the local `EXPERIMENT_LEDGER.tsv` (40 newest results) and `DEAD_ENDS.md` (seed plus 12 measured rejections). SQLite is the full history. These outputs and `runs/` are not tracked.

## Grade a change

```sh
tools/vj_judge.py --tier 0 --isa-build "$GPU_BUILD"
tools/vj_judge.py --tier 1 --op tests/bench_op_example.cpp
tools/vj_judge.py --tier 2 --cpu-build build-cpu
tools/vj_judge.py --tier 3 --parent-sha "$BASE_SHA" --baseline-build "$BASE_BUILD" \
  --isa-build "$GPU_BUILD" --model "$MODEL" --prompt "$PROMPT" --tp 3 --tokens 64
```

Tier 0 builds incrementally and checks the manifest, strict spill/size/ISA rules and privacy. The strict check grades affected code objects (a model-independent reference object for host-only changes); the normal build still gates all objects it generates. A legacy lane-only spill waiver is not accepted on an affected object. Tier 1 is optional and an omitted operator is logged as unmeasured. Use an existing `tests/bench_op_*.cpp` with a Ninja target named after its stem; for device operators add `--op-gpu`.

Tier 2 runs parallel CPU CTest and the installed optimization tool tests. Only exact names in `tools/vj_baseline_xfail.txt` are excluded; similarly named tests remain active. Add `--model`, `--prompt`, `--isa-build` and `--baseline-build` for optional tiny-model GPU token parity.

Tier 3 requires a clean baseline checkout at the parent SHA, matching production build settings, a local model and an active guarded GPU lease. Each arm drops the first sweep sample and takes the median of three production `decode_ms / emitted_tokens` samples. The native `--sweep-token-ids` report supplies exact IDs from those same samples; it does not select profiler kernels or perform output I/O inside the measured interval. All samples and arms must agree in token IDs. After thermal/ECC validation, the candidate must beat **both** flanking medians by strictly more than 1.0%. The guide's builds use Ninja; use `--configure` to initialize a missing build and set `VEGAJET_ROCM_PATH` for GPU configuration.

Exit codes: `0` pass/keep, `1` build/ISA fail, `2` parity/smoke fail, `3` no speedup, `4` environment blocker. A pass at one tier does not confer a pass at a different tier.
