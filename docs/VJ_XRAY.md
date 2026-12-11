# VegaJet Decode X-Ray v4

X-Ray is a diagnostic, not a production performance grade. It captures the current engine's JSONL telemetry and inspects production and profiling `.hsaco`s offline. Use [`vj_judge.py`](kb/README.md) to decide whether to keep a patch.

```sh
tools/vj_xray.py run --model "$MODEL" --bin "$GPU_BUILD/vegajet" \
  --hsaco-dir "$GPU_BUILD/hsaco" --gate-bin "$GPU_BUILD/vj_hsaco_gate" \
  --out-dir runs/xray-base --tp 3 --mtp-k 1 --card-bw "$BW0" "$BW1" "$BW2"
tools/vj_xray.py analyze runs/xray-base/xray_raw.jsonl --out-json runs/xray-base/review.json
tools/vj_xray.py diff runs/xray-base/xray.json runs/xray-candidate/xray.json
```

Live capture uses `gpuq` and `tools/rig_queue.sh`. Use a fresh output directory and a GPU build with the separately instrumented verification objects. Omit `--card-bw` if calibrated rank bandwidths are unavailable; X-Ray will not substitute another rig's values. Historical calibrations are in [Theory](kb/THEORY.md).

- `xray_brief.md` is under 2 KiB. It ranks supported bottlenecks, gives source `file:line` targets and reports `.text` headroom below 24,576 bytes.
- `xray_deep.md` and `xray.json` retain per-rank phases, waits, ISA and loop counters. Bandwidth is **estimated weight bytes divided by that same rank's phase time**, not an HBM counter. The phase overview uses the slowest observed rank; compare ranks using the detailed rows.
- `inside_span_residual_ms` is the part of the timestamp span left after the profiled kernel-group times and measured AQL gaps. `outside_span_unassigned_ms` is host-observed GPU time outside the profiled span. Neither is attributed to bytecode without a corresponding measurement.
- Missing values are `null` (`N/A` in Markdown). Speculative verify emits step/subphase records. Raw `M=1` reports use a different ledger: host, VM-op buckets, and GPU time outside the VM. A capture without op profiling can report exact token IDs and throughput but no op breakdown. Re-analyze archived raw JSONL before diffing. Invalid traces and token drift produce nonzero status.

## Shape ledger and automatic task cards

At `d91f0ff`, pair `vegajet plan --audit-json` with `VJ_PLAN_AUDIT_JSON` during capture to compare static and live decisions. The [December 11 capture](STATE.md) yielded 86 rows in `xray_shapes.json` and 12 ranked cards via `vj_xray.py run --emit-specs`. `vj_judge.py --tier 1 --from-xray` found one exact fixture (`hc_post_ind_4x3072`). A task card describes a candidate optimization, not necessarily a matching benchmark fixture.

```sh
tools/vj_xray.py run --model "$MODEL" --bin "$GPU_BUILD/vegajet" \
  --hsaco-dir "$GPU_BUILD/hsaco" --tp 3 --out-dir runs/xray-shapes \
  --card-bw "$BW0" "$BW1" "$BW2" --emit-specs docs/specs

# Offline replay; use a writable output directory distinct from the archive.
tools/vj_xray.py analyze "$ARCHIVE/xray_raw.jsonl" --out-json runs/xray-replay/xray.json \
  --hsaco-dir "$GPU_BUILD/hsaco" --card-bw "$BW0" "$BW1" "$BW2" \
  --emit-specs runs/xray-replay/specs
```

`run --emit-specs` passes `--raw` and enables VM profiling. `xray_shapes.json` is written next to
`xray.json` (or next to `--out-json`, `--out-brief`, or the input JSONL, in that order for `analyze`).
Its `shapes` are sorted by descending `wasted_ms`. Each gives `op` (supported Tier 1 family or `null`),
`shape`, `wasted_ms`, `wall_share`, `hbm_fraction`, and `spec` (filename in the requested directory or
`null`). Use this manifest, not an `auto_*.json` glob: an earlier capture may have left unrelated cards
in the directory.

- The raw decode HBM floor is the slowest rank's modeled bytes divided by its own calibrated bandwidth.
  On the reference three-card rig this uses the rank rates in [Rig Policy](RIG_POLICY.md), approximately
  **2.52 TB/s aggregate**; do not use that aggregate to divide a single rank's bytes. Explicit `--card-bw`
  values are in rank order; otherwise raw decode tries the local hardware profile by rank identity. With
  missing bytes or calibration, `hbm_fraction` and `roofline_ms` are `null` and the row contributes zero
  *rankable* wasted milliseconds. This does not imply the shape is fast.
- `granularity: descriptor` comes from the actual submitted rank-local descriptor. Device timing uses
  a workgroup-0 profiling counter delta from an isolated launch when exactly one executed descriptor
  could have contributed to that bucket. It is not a GPU dispatch timestamp or a measurement of the
  slowest workgroup. Missing counters or shared buckets leave the descriptor untimed. For fully timed
  shapes, sum instances within a rank and average the maximum rank time over sampled steps, including
  zero for sampled steps where the shape did not run. `wall_share` uses warm, non-serialized, unfocused
  steps for its denominator. These ratios are estimates, not an additive wall-time partition.
  `wasted_ms` is the positive part of observed time minus the HBM floor, not a guaranteed savings;
  `hbm_fraction` is the modeled floor divided by observed time, capped at 1.
- `granularity: launch` records the dispatched symbol and geometry, including straight-line and
  standalone launches. `serialized_dispatch_us` is a host submit/wait interval across all ranks;
  it includes queue/host overhead and does not become an HBM-ranked descriptor time or auto card.
- Earlier `m1_bytes` + `m1` captures can yield `granularity: aggregate` evidence and coarse cards: they
  join measured bucket or focused-op timings to the bound byte ledger, not to executed dimensions.
  They cannot establish fusion chains or exact Tier 1 shape coverage. X-Ray will not assign the whole
  outside-VM residual to a standalone kernel.
- `fusion_chains` require observed producer/consumer edges; neighboring opcodes alone are not evidence
  that fusion is legal. `split_boundaries` flag kernels with less than 1 KiB of L1I headroom or within
  four VGPRs of the manifest limit, when matching built `.hsaco` metadata is available. These are leads,
  not changes to the ISA gate.
- Each emitted task has repo-relative editable files, concrete `file:line` pointers, ISA and workload
  ceilings, and a Tier 1 operator setting. A matching bench case gets a `tier1_filter` and matching
  `--op-arg=--shape=…`; unmatched or aggregate cases only get the operator-family regression screen.
  Exact Tier 1 requires benches that accept `--shape` and verify the selected case; unfiltered output
  is not evidence that the descriptor shape was tested.
  Tier 3 is the workload grade and needs the original model and prompt from the caller/controller.

### Engine producer contract

With `VJ_XRAY_JSON` and `VJ_VM_OP_PROFILE` active, `VJ_XRAY_SHAPES=1` requests one diagnostic step
out of every eight raw decode steps within the first 64 steps. The engine submits each diagnostic
launch on all peers before waiting; it skips this mode for mismatched final TP launch sequences and
does not replace parity tracing. The following unfocused non-serialized step provides a wall sample.
After successful submit/wait and status checks, it emits `m1_shape` for each reached bound descriptor
and each real launch on each participating rank. The surrounding `m1` is marked `sync: true` and
`shape_sample: true`; its inflated wall time is excluded from the regular decode summary.

Each row uses the same `step` as its `m1` record, a zero-based `rank` and `launch`, and the actual
dispatched `kernel`. `slot: 0`, `opcode: 0` identify a launch; descriptor slots start at one and use
the integer VM descriptor ABI opcode. Fused straight-line launches have no bytecode slots. `shape`
contains scalar bound fields such as rank-local heads, latent rank, window, and current token count.
`time_us` is nullable; `timing: "device_bucket"` means a nonzero, unambiguous counter delta at the
verified gfx906 clock rate. `bytes` is a modeled payload (or `null`), not measured HBM traffic.
`producers: [[launch, slot], …]` is emitted only for recognized matching producer/consumer operands
separated by a grid barrier; raw addresses are never exported. The existing per-rank `m1_bytes`
records provide rank identity for calibration.

Older binaries do not produce `m1_shape` records; their shape ledger only reports aggregate evidence.

Historical evidence from the original verify campaign remains in [the qualification log](qualification/EXPERIMENT_LOG.md).
