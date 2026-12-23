# Proof: Parallel 3-GPU + Grouped `n_groups` TP3 Dense Q5_K Dispatch

All numbers are labeled **MEASURED**, **DERIVED**, or **ESTIMATE**.

## 1. Problem Identified
While `2c1b8fe` eliminated 3-rank serialization in the MoE FFN (`run_layer_ffn_m1`), all four TP3-sharded dense `Q5_K` stages in `Ds41Iq1mEngine` still executed sequentially rank-by-rank (and group-by-group for `attn_output_a`):
- `attn_q_b` (`3/2/3` groups × 40 layers): `120` serialized blocking calls.
- `attn_output_a` (`3/2/3` groups × 40 layers): `320` serialized single-group calls (ignoring the `n_groups` dimension already supported by `vj_ds41_iq1m_dense_q5k[_f32]`).
- `attn_output_b` (`3/2/3` groups × 40 layers): `120` serialized blocking calls.
- `output.weight` (`151.7 MB/rank`) + `engram_kv` (`36 MB/rank × 2` layers): `9` serialized calls.

## 2. Candidate Architecture
Add `ComputeBackend::run_dense_tp3_parallel(const Tp3DenseOp* ops, uint32_t n_ops)` (with a clean default loop fallback for CPU/mock backends) and implement it in `KfdTp3Backend` using a 1 MiB `alloc_userptr_pinned` staging buffer (`64 KB` x-stage + `256 KB` y-stage per rank):
1. Stage all ranks' inputs into `host_stage_`, enqueue async `kfd_memcpy_u32` + single grouped `vj_ds41_iq1m_dense_q5k[_f32]` (`grid_y = m_tokens * n_groups`) + async `y_f32` copy-back across all active ranks, and call `submit_batch(r)` on all active ranks before waiting.
2. Call `wait_idle(r)` once per rank and `memcpy` outputs from `host_stage_`.

## 3. Arithmetic (DERIVED)
- **HBM read time at `862 GB/s` (MEASURED, UPDATE 10)**:
  - `attn_q_b` (40L): `1,336 us` serialized -> `501 us` parallel (`-835 us`).
  - `attn_output_a` (40L): `1,069 us` serialized -> `401 us` parallel (`-668 us`).
  - `attn_output_b` (40L): `1,336 us` serialized -> `501 us` parallel (`-835 us`).
  - `output.weight` + `engram_kv` (2L): `780 us` serialized -> `260 us` parallel (`-520 us`).
  - Subtotal HBM savings: **`-2,858 us/token`**.
- **Host sync roundtrip savings**:
  - `569` serialized blocking calls -> `123` overlapped barriers (`-446` waits × `~5.03 us` **ESTIMATE** = **`-2,244 us/token`**).
- **Combined**: **`-5,102 us/token`** (`26,976 -> 21,874 us` **FORECAST** at 26.7% random miss, realizing the full parallel TP3 dense floor assumed by `neon/PLAN.md` without double-counting).

## 4. Refutation Criteria
Refuted if card-measured parallel 3-GPU grouped Q5_K dispatch saves `< 2.0 ms/tok` (or `< 2.0x` on grouped `attn_output_a`) vs serialized per-group dispatch on 3x MI50, or if grouped `n_groups=3/2/3` output diverges from exact CPU FP32 reference beyond `1e-4` relL2.
