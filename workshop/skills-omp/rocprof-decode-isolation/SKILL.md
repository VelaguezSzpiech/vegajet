---
name: rocprof-decode-isolation
description: "Isolate decode-phase kernel time from a rocprofv3 profile whose per-kernel totals are dominated by prefill, and attribute ms/token to attention vs the rest of the model"
---

# Isolate decode time from a rocprofv3 profile

`rocprofv3 --kernel-trace --stats` per-kernel totals are useless when a long prompt dominates the run: a 22K-token prefill took 118 s of a 125 s profile, so every "top kernel" was prefill work and attention showed as 0.4%.

## Procedure

1. Run the profile with a long prompt and a short generation, e.g. `rocprofv3 --kernel-trace --stats -d $OUT -o prof -- <engine> --tokens <22K> --max-new 64 --mtp 0`.
2. Use the **per-launch trace**, not the stats file: `$OUT/*kernel_trace.csv`.
3. That CSV has **no Duration column**. Compute it: `End_Timestamp - Start_Timestamp` (ns).
4. **Separate decode from prefill by kernel identity, not by time window.** Kernels that only run for small-row forwards (the decode attention kernel and its merge) cannot appear in prefill, which uses the GEMM path for `T > kGemmT`. Summing those gives decode attention directly.
5. Divide by the generated-token count to get ms/token, and compare against the decode wall from the engine's own `N generated in M ms` line.

## Gotchas

- `Grid_Size_X` in the trace is **work-items (blocks x threads)**, not blocks. Divide by `Workgroup_Size_X` to recover the block count.
- Launch count sanity check: `generated_tokens x attention_layers` (Ornith: 64 x 12 = 768).
- `--stats` totals still help for the *body* (experts, GDN, GEMMs) but only if you accept they are prefill-weighted; re-profile with a short prompt to attribute body cost to decode.

## Worked example (Ornith q36, 2x MI50, 22K, 64 tokens)

```
q36_ordered::part<16,16>   432.10 ms x 768 launches  -> 6.75 ms/token
k_attn_merge                31.00 ms x 768 launches  -> 0.48 ms/token
attention total             7.24 ms/token (23.8% of 30.43 ms/token decode wall)
body                       23.19 ms/token (76.2%)
```

Conclusion drawn from it: attention-only work is capped at 43 t/s at that depth, so a 50 t/s target requires attacking the body too.
