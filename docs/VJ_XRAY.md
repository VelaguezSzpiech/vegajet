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
- Missing values are `null` (`N/A` in Markdown). The current engine emits step/subphase records for speculative verify; a completed raw `M=1` capture can have exact token IDs and throughput but no phase breakdown. Re-analyze archived raw JSONL to get a v4 report before diffing. Invalid traces and token drift produce nonzero status.

Historical evidence from the original verify campaign remains in [the qualification log](qualification/EXPERIMENT_LOG.md).
