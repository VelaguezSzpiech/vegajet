# Paired score v2 (CPU screening, not a measured gain)

Import `hy41_score_v2 as v2` with IronGate's simulator on `sys.path`.
Use identical arguments and fresh copies of the input buffers, `dry=False`, and
keep the caller's bit, span, ISA and simulator warning checks. Do not mix versions.

```python
a = v2.launch(base, name, args, grid, block, inputs_a, dry=False, threads=1)
b = v2.launch(candidate, alias, args, grid, block, inputs_b, dry=False, threads=1, reference=a)
# b['us'] is paired. Without reference= the time is the unmodified baseline.
print(a['us'], b['us'], b['v2']['times']['stock'])
```

Multiply the times by the actual counts within each rank, then take the maximum
rank separately per arm. `v2.aggregate` takes `(rank, weight, [a['v2']], [b['v2']])`
rows. For several changed launches compare their lists as a chain. A relocation
between identical kernels with both a donor and receiver uses
`v2.compare(before_records, after_records, transfer=True)`: charge both launches,
including the one that got longer. Caller must verify the transfer and coverage;
this path does not infer a transfer from a persistent grid that never shrinks.

For same-work candidates the score ignores changes in issue order. Compute the
max of DRAM, L2, L1, arithmetic, LDS and address-unit service cycles, using the
simulator's rates at dram=520. Ignore service differences under 3%. Cap timing
credit at the drop in that demand, plus one launch cost per removed launch and
at most one DRAM latency for newly outstanding reads across the first shared
publication barrier. The last check is static, not evidence that every branch
executes. Inspect the change and its disassembly before promoting. Gains not
explained by these counters (including some real critical-path savings) can be
missed. A measured whole-step comparison is still required.

`HY41_V2_LOG=.../raw.jsonl` enables diagnostic counterfactuals; place the log on
the build drive, as it also hosts temporary traces. Leave it unset for normal
scoring. `python3 -B tests/test_hy41_work_score.py` replays the calibration
without the simulator. No tuning to later candidates: the coordinator owns v2.

## Calibration (d6476e8ccf61, microseconds, negative is faster)

| change | stock | one DRAM and L2 queue | v2 | measured target |
|---|---:|---:|---:|---:|
| QK v2 | -20.75 | -21.52 | 0 | 0 ±5 |
| GU v53 | -30.48 (rank 0) | -16.68 (rank 0) | -12.19 (rank 0) | -13 ±5 |
| va3t2 | -47.42 | -43.67 | 0 | 0 ±5 |
| va3o | -15.35 | -18.07 | 0 | 0 ±5 |
| va3v | -19.23 | -17.89 | 0 | 0 ±5 |
| va3f | -68.23 | -67.04 | 0 | 0 ±5 |
| va3p | -18.56 | -18.08 | 0 | 0 ±5 |

Targets are calibration bands, **not** five independent va3 measurements:
climb31 measured the verifier bundle and draft change; climb22 measured QK
and GU. Holding memory latency uniform reduced va3f to -3.71, but va3t2
still scored -30.16 and va3p -12.55. Channel flattening alone cannot remove
order-dependent completion and wait timing. The ceiling uses work instead.
The fixture stores real launch counter pairs (rank, multiplicity, before,
after); the two arms store stock us, publication flag, then the listed resource
counters. Sources: eng24, astra2/work/profile5.py and collect5.py, astra3
hy41_climb_pairs.py v2b, row mix 16/14/31 per 75 rounds. QK and down use
rank 0; each other drafted family sums per fixed rank and then takes max.
