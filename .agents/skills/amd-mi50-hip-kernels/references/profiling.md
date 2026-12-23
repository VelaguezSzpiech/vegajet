# Profiling on gfx906

| Question | Tool |
|---|---|
| Which part of a decode step costs time? | MRI stamps or `tools/vj_xray.py` (whole engine) |
| Why does one kernel stall? | `tools/vj_mri_kernel.py`, or `rocprofv3` counters |
| Compute- or memory-bound? | `rocprof-compute` roofline |

Profiling needs a card, so run it inside a `gpuq` lease.

## Reading counters
- `SQ_WAVES`: below about 240 on a streaming kernel means too few loads in flight.
- `SQ_LDS_BANK_CONFLICT`: under about 6,000 is noise; above about 50,000 is worth a layout change.
- `TCC_HIT` / `TCC_MISS`: a kernel fast in a card test and slow in the engine often lost its cached data.
- Well below both the compute and bandwidth ceiling means latency, occupancy or synchronization, not compute.

Bandwidth reported by X-Ray and the judge is estimated weight bytes divided by time, not a memory counter.

## rocprof-compute
- Flags change between releases, so check `rocprof-compute profile --help`. Confirm that the installed version supports gfx906 and the counters you want.
- It replays the program once per counter pass. Use a short workload that behaves the same each time.
- Start with speed-of-light, then collect only the blocks that test your explanation. `--roofline` alone avoids a full profile.
- `--roofline-device` selects the card for the microbenchmarks; `HIP_VISIBLE_DEVICES` selects it for the application.
- Compare at the same precision and against peaks measured on this machine.
