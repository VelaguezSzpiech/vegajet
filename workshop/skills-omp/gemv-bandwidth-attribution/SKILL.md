---
name: gemv-bandwidth-attribution
description: "Attribute per-projection GB/s for quantized GEMV/GEMV-batched decode kernels, recovering matrix shapes from a rocprof trace plus the GGUF tensor table, without assuming the quantization type"
---

# Per-projection GEMV bandwidth attribution

Use when a decode profile shows many small quantized matrix-vector launches and you need to know whether they
are memory-throughput-bound (repack / fewer bytes) or latency-bound (occupancy / batching) — and crucially, per
matrix rather than in aggregate.

## 1. Never assume the quantization type

This is the trap that inverts conclusions. Read the type from the GGUF tensor table. A file whose dense
matrices are Q4_K (4.5 bpw) has roughly **half** the bytes of one you assume is Q8_0 (8.5 bpw), so every GB/s
figure doubles and "already at the roofline" becomes "1.5x headroom".

ggml type id -> bits per weight (the ones that matter):

```
0 F32 32      1 F16 16      2 Q4_0 4.5    3 Q4_1 5     6 Q5_0 5.5   7 Q5_1 6
8 Q8_0 8.5    9 Q8_1 9      10 Q2_K 2.5   11 Q3_K 3.4375  12 Q4_K 4.5  13 Q5_K 5.5
14 Q6_K 6.5625  15 Q8_K 8.5  16 IQ2_XXS 2.0625  17 IQ2_XS 2.3125  18 IQ3_XXS 3.0625
19 IQ1_S 1.5625  20 IQ4_NL 4.5  21 IQ3_S 3.4375  22 IQ2_S 2.5  23 IQ4_XS 4.25
```

## 2. Read real shapes from the GGUF tensor-info table

The header is: magic `GGUF`, u32 version, u64 n_tensors, u64 n_kv, then the KV pairs, then for each tensor:
name (u64 len + bytes), u32 n_dims, n_dims x u64 dims, u32 type, u64 offset. Dims are `[n_in, n_out, ...]`
for a 2-D matrix. Skip KV values by type id (0/1/7 -> 1 byte, 2/3 -> 2, 4/5/6 -> 4, 8 -> string, 9 -> array of
(u32 item_type, u64 n, items), 10/11/12 -> 8).

Filter to `len(dims) == 2` and drop expert tensors (`exps`, `inp`) to get the dense per-layer matrices.

## 3. Recover n_out per launch from the trace

`Grid_Size_X` in a rocprof kernel trace is **work-items**, not blocks: `Grid_Size_X = blocks * Workgroup_Size_X`.
For a one-row-per-wavefront GEMV with 256 threads and R rows per wavefront:

```
blocks = Grid_Size_X / 256
n_out  = blocks * R          # R = 1 for the common layout
```

Group the decode-window launches by that n_out, and report count/token, mean duration and total ms/token.

## 4. Compute GB/s and classify

```
MB   = n_in * n_out * bpw / 8 / 1e6
GB/s = MB / mean_us * 1000      # MB per us -> GB/s
```

Against ~800 GB/s achievable on HBM2-class hardware (1024 theoretical):

- **> 700 GB/s** — at the roofline; only fewer bytes (lower-bit weights) help.
- **450-700 GB/s** — moderate headroom; occupancy/vectorisation work is worth trying.
- **< 350 GB/s** — latency-bound; batching, more rows per wavefront, register blocking.

## 5. Caveats to state with the numbers

- One `n_out` can mix several matrices of different `n_in` (e.g. 3072 is shared by an 8192-wide and two
  1024-wide projections). That group's GB/s is a **mix average**, not a per-launch measurement. Say so.
- `n_in` is not in the trace; it comes from the GGUF table, so the attribution is only as good as the match
  between the measured `n_out` group and the tensor you assign to it. Print the candidate tensors.
- The decode window must be sliced out of the trace first (see `skill://decode-kernel-attribution`); aggregated
  per-kernel totals from a run containing a long prefill describe prefill, not decode.

## 6. What the answer decides

If the large projections are at the roofline, kernel work cannot help them and the only lever is quantization.
If they are at 460-670 GB/s, kernel work is justified and should be ranked **ahead of** attention tuning.
Getting the quantization type wrong flips that decision, so verify it before recommending anything.
