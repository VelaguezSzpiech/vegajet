# W45C — zero-host DS41 verify inputs, async Engram chunk reuse, multi-M templates

**Opt-in only:** `VJ_DS41_VERIFY_ZERO_HOST=1` (default OFF; explicit `1/on/true/yes` enables). With the flag unset, the existing verify scheduling, upload paths and template keys are unchanged. No GPU access was used (offline CPU build/tests only).

## Changes

### 1. Async Engram: 3 independent prebaked chunks + earlier I/O
- `step_batch()` now arms `EngramHost::prefetch_batch()` immediately after the draft token IDs are known, before verify bookkeeping/snapshots. `prefetch_batch()` is idempotent for the same `(ids, M, pos)` so `prefill_chunk()` keeps the already-in-flight single T0 submission instead of draining/re-submitting it.
- `KfdDevice` now keeps independent verify prebaked cache entries (`verify_prebaked_chunks`) keyed by chunk key, each with a non-overlapping high kernarg-slot range packed downward. Reuse is per chunk; legacy writes invalidate only overlapping entries. New Backend `submit_batch_dispatches_verify_chunk[_profiled]` forwards the chunk key from `prefill_chunk`.
- Under zero-host, Engram async always splits at the active layer cuts when the cuts are valid (even if T0 has already landed), so chunk0 / chunk1 / chunk2 each retain their own prebaked cache entry (`reuse=1` each on warm steps). The CPU fixture checks three submit chunks per rank, all reused on the second step.

### 2. Minimal host uploads (raw Q8 embeddings + raw Engram rows)
Two kernels were added to the existing gated `vj_ds41_verify_seed.hsaco` object:
- `vj_ds41_verify_seed_q8` (`vjds41seed::Q8Args`, 48 B): decodes raw ggml Q8_0 rows (34 B / 32 cols) on-device exactly like `DecoderRegistry::decode_row_f32(Q8_0)` and expands them into `x/res/hc/premix`.
- `vj_ds41_verify_enraw` (`vjds41seed::EngramRawArgs`, 32 B): decodes assembled Engram rows (256 fp8 + 8 E8M0 scales = 264 B/row) into `$en<layer>` with the exact `decode_row_bf16` round-to-BF16 rule (including NaN -> `0xffff`).

`EngramHost::rows_batch_raw()` returns the already-assembled raw Engram rows from either T0 or the streamer path without host decoding. Verify decode packets are inserted at the layer cuts (with full-template patch indices shifted accordingly). The host uploads the replicated raw payload once through `Backend::upload_many_same()`; the KFD backend stages once in the pinned arena and broadcasts with `kfd_step_inputs` to all rank destinations.

Measured in the CPU TP=3 M=6 fixture (previously `input_upload_bytes=1,474,848`, `upload_bytes=2,359,584`):
- Q8 token rows: `6 x 5440 = 32,640 B` broadcast (`input_upload_bytes`; 45.2x reduction; raw bytes for 3 copies would be 97,920 B < 100 KB).
- Engram raw rows: `2 layers x 6 tokens x 24 cols x 264 B = 76,032 B`.
- Total `upload_bytes = 108,672 B` (21.7x reduction). This is the lossless raw floor for Q8 + assembled fp8/E8M0 Engram rows; the remaining 8,672 B above a literal 100 KB budget is all raw Engram bytes. `input_upload_bytes` alone is 32,640 B (< 100 KB).
- Per-rank scratch: `ds41_seed_src_va` (fp32 fallback max row) and `ds41_engram_raw_va` (`batch_M * sources * n_cols * 264`).

Non-Q8 embedding formats fall back to the existing compact FP32 seed path (one stream instead of 4 HC streams when `$x` is absent); missing new kernels/scratch fall back to the legacy host initialization.

### 3. Multi-M template cache
- Zero-host implies `verify_template_cache_on()`, includes `zero_host` in the template `Key`, and the full-template LRU limit is raised from 24 to 64. M=2..6 with both position regimes now replay with `template_builds=0`; the fixture warms M 2..6 then verifies pure replay hits.

## Verification

Offline CPU build in `build_w45c` (`VEGAJET_CPU_ONLY=ON`, Release, `MAKEFLAGS=-j2`):

- `test_ds41_verify_zero_host_cpu` (new): PASS. Covers:
  - (a) 3-chunk async Engram, three distinct chunk keys/sizes, all `reuse=1` on replay;
  - (b) upload minimality (32,640 B input / 108,672 B total, three shared broadcasts);
  - (c) bit-exact Q8 and Engram CPU kernel-reference decode parity vs `DecoderRegistry` / `rows_batch`, plus deliberate one-byte corruption negative controls;
  - (d) M=2..6 template warm/replay with `template_builds=0` on all replay lines.
- `test_ds41_fast_verify`: PASS.
- `test_ds41_verify_host_fast`: PASS.
- `test_ds41_verify_host_zero`: PASS.
- `test_ds41_verify_template_cache`: PASS.
- `test_ds41_verify_ar_post_split` (full existing suite) and `test_ds41_defaults`: PASS.
- `git diff --check` and `bash tools/privacy_audit.sh`: PASS.

Offline gfx906 code-object gate for the changed seed object (`hipcc 7.12`, `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none`, `vj_hsaco_gate`, `vj_isa_scan`, `tools/vj_strict_gate.py --max-vgpr 40 --max-lds 0 --no-atomics --kernarg-map ops/kernels/vj_ds41_verify_hc_idx.abi`):

| Kernel | VGPR | LDS | .text (B) | audit |
|---|---:|---:|---:|---|
| `vj_ds41_verify_seed` | 7 | 0 | 324 | PASS |
| `vj_ds41_verify_seed_q8` | 8 | 0 | 628 | PASS |
| `vj_ds41_verify_enraw` | 11 | 0 | 528 | PASS |

No spills, flat ops, `s_bfe_i64`, or LDS-direct dword loads.

## Coordinator next

Run an authorized Card-0 / TP=3 A/B with `VJ_DS41_VERIFY_ZERO_HOST=1` against the W44 flags: confirm token parity (especially the new Q8 seed and raw Engram decode kernels), per-step MRI `upload_bytes`/`upload_ms`, three `submit_verify_prebaked ... reuse=1` chunk lines, `gather_ms` overlap, and M=2/3 tail `expansion_ms` with `template_builds=0`. No live GPU parity or latency claims are made here.
