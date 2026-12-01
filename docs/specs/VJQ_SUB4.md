# Spec — VJQ3_DOT8 / VJQ2_DOT8 block layout (affine sub-4-bit, group 64)

**Target:** v0.3 (VJ-304, Phase C) · **Owner:** core/quant · **Status:** CPU formats implemented
(`core/quant_repacker.*`), gfx906 kernels exist behind `VEGAJET_SUB4_DOT8`, AutoPack fallback in
`core/autopack/placement.*`

Both formats are lossy requantizations of the *source* weights: they never claim to preserve the disk
encoding. `VJQ3_DOT8` is the default fallback, `VJQ2_DOT8` is capacity mode only.

## 1. Block geometry

```
one block  = 32 consecutive weights of one row, columns c = 32*b .. 32*b+31
code plane = `bits` uint32 words per block       Q3: 3 words (96 B / 256 weights)
                                                Q2: 2 words (64 B / 256 weights)
metadata   = 1 uint32 word per group of 64 weights (2 blocks), plain layout
packed size = rows*cols/32*bits*4 + 16 (guard) + rows*cols/group*4   bytes
```

`16` trailing zero bytes (four words) close the code plane so a 16-byte vector load of the last block is
in bounds; they belong to the packed tensor, not to a row, so a shard split duplicates them per rank.

### 1.1 Code packing (identical to `VJ_Q4_A8`'s nibble order)

For block-local index `k = i % 32`, with `p = k % 16` and `h = k / 16`:

| word | bit field |
|---|---|
| `qs[b*3 + 0]` | bits `0..1` of the code of weights `k = 0..15`, at `4*(p/2) + 2*(p%2)` |
| `qs[b*3 + 1]` | bits `0..1` of the code of weights `k = 16..31`, at `4*(p/2) + 2*(p%2)` |
| `qs[b*3 + 2]` (Q3 only) | bit `2` of every code, at `4*(p/2) + 2*h + (k%2)` |

So the two low planes are byte-interleaved pairs of weights and the third plane is a bit-per-weight
mask — exactly what `v_dot8_i32_i4` + a `0x04040404` SWAR mask consume on gfx906, and what
`tests/test_sub4.cpp` re-derives independently of the scalar decoder.

### 1.2 Metadata

`dm[g] = fp16(scale) | fp16(zero) << 16` for the group `g = i / group`, `group ∈ {64, 128}`.
The decoder accepts both; every planner path uses 64 (`sub4_group_for`), because 128 only halves the
metadata and doubles the quantization step.
Decode is affine: `w = scale * (code - zero)`.

* `scale` and `zero` are stored in FP16, so a group whose dynamic range or DC offset does not fit FP16
  metadata is **refused** (`std::invalid_argument`), never silently clipped. Concretely the encoder
  rejects a group whose `-lo/d` exceeds the FP16 range, which is what a large constant offset with a
  tiny range produces (measured on `1e7 ± 1e-3` in `tests/test_sub4_quality.cpp`).
* A degenerate group (all weights equal) gets `scale = 1` and `zero = -lo`, which decodes exactly.

### 1.3 XOR tile swizzle (`tcc_xor`)

`repack_tcc_xor(PackedVjSub4)` permutes the code blocks of each row, `phys_block = block ^ (row & 15)`,
and expands the metadata to one word **per block** (`cols/32` words per row) so the permutation can be
materialised per block. The permutation is involutive and only covers complete 16-block groups, so it
requires `cols % 512 == 0`. Bits per weight rise from 3.5/2.5 to 4.0/3.0 in this variant; values and dot
products are unchanged (`tests/test_sub4_quality.cpp` §5).

Why no odd-256B row padding here: the sub4 row stride for a 512-wide row is 192 B (Q3) / 128 B (Q2),
already coprime with the 256 B TCC tile, so consecutive rows land on different channels without padding.
Padding would also break the kernel's `Kernarg` stride contract (`ops/sub4_launch.hpp`), which both the
stream and the tiled body read.

## 2. Encoder

`pack_f32_to_vj_sub4(src, rows, cols, fmt, group)`:

1. per group: `lo = min`, `hi = max`, `d = (hi - lo) / (2^bits - 1)` (1.0 when `hi == lo`);
2. round `d` to FP16 and back, `zero = -lo / d` rounded to FP16 and back, refuse non-finite results;
3. per weight: `v = clamp(src/d + zero, 0, 2^bits-1)`, nearest-even rounding — **independent of the host
   rounding mode** (`std::floor` + explicit tie test), then the bits go into the fields above.

`pack_f16_to_vj_sub4` widens FP16 first; `repack_to_vj_sub4(disk, src, rows, cols, fmt, group)` decodes
each row with `DecoderRegistry::decode_row_f32` (bit-exact ggml decoders) and packs. Any type with a CPU
decoder can be a source — the same list `sub4_source_supported()` exposes to planners, cross-checked
against the registry by `tests/test_sub4_quality.cpp`.

## 3. Decoder and CPU comparison paths

| Symbol | What it is |
|---|---|
| `sub4_code(p, i)` | one code, honouring the XOR permutation |
| `dequantize_vj_sub4(p, out)` | full FP32 decode `scale*(code-zero)` |
| `dot_row_vj_sub4(p, row, x)` | FP32 reference dot of one row against FP32 activations, double accumulate |
| `gemv_vj_sub4(p, x_int4, scales, y, M)` | the integer path the kernels mirror: int dot + sum per block, affine epilogue |

Byte helpers planners use: `sub4_bits`, `sub4_bpw`, `sub4_group_for`, `sub4_row_bytes`,
`sub4_tensor_bytes` (equal to `PackedVjSub4::total_bytes()`), all inline so a metadata-only planner does
not link the repacker.

## 4. AutoPack fallback (per-tensor choice)

`pack::plan_sub4(placement, mode)` is a metadata-only overlay on an existing `Placement`:

* mode `Off` → refused ("disabled"); mode `Q3` → default; mode `Q2Capacity` → capacity mode.
* Only when the source-byte placement does **not** fit (`tight`); a placement that already fits reports
  "already fits" and changes nothing.
* Only on-card slices with role `experts` (routed MoE trunk). Host/cut experts keep the disk format;
  embedding, LM head, attention, norms, router and shared-expert tensors are never repacked here.
* Byte size per slice: `sub4_row_bytes(fmt, cols, group) * rows + 16`, i.e. the packed geometry, and each
  card total is recomputed as `weights + KV + activations + workspace + reserve`.
* Refusals (fail closed, empty `choices`): columns not a multiple of 64, a source type with no CPU
  decoder, a non-capacity error in the placement, and "Q3 does not close the gap" (caller may then ask
  for `Q2Capacity`, which prints `capacity mode` in `table()` and `to_json()`).
* `vegajet plan --sub4 q3|q2-capacity` exposes the same choice (`release/docs/CLI_REFERENCE.md`).
* `Q2` is never offered implicitly: the plan text and JSON both carry `capacity_mode`, matching
  `docs/specs/AUTOCUT.md` §"does not silently degrade".

## 5. Quality gate (CPU, `tests/test_sub4_quality.cpp`)

Bounds are derived from each group's packed metadata, so they are tight and distribution independent:
`max |e| ≤ d*(0.5 + |zero|/2048 + 1e-3)` and group `RMSE ≤ d*(0.3 + |zero|/1024)`. Observed at the
seed used in the test (24×256 weights, group 64):

| weights | Q2 rel. RMSE | Q3 rel. RMSE |
|---|---|---|
| uniform(-1,1) | 0.32 | 0.14 |
| gaussian σ=0.02 | 0.45 | 0.19 |
| student-t 2.5 | 0.28 | 0.16 |
| heavy + 1 % ×20 spikes | 0.75 | 0.30 |
| 1.0 + U(0,0.01) | 0.0009 | 0.0004 |

(The large relative error on spiked weights is inherent: the group range is set by the outliers. It is
still inside the declared per-group bound, which is what the gate asserts.)

## 6. CPU pack streaming and remaining work

* `--write-pack` applies a fitting sub4 fallback. Slice `bytes` / `source_offset` stay source-accounted;
  slice `planned_bytes` and card weights describe packed residency. Converted slices carry
  `{format, group:64, xor:false, bits:3|2}`; Q2 requires placement `capacity_mode:true`.
* `pack::materialize` emits bounded `qs`/`dm` chunks with row strides, group/bits/XOR, SHA-256 per buffer
  and FNV-1a per rank. Each chunk has a 16-byte code guard; whole-slice residency counts only one guard.
  Consumers assemble planes by row/stride, not by concatenating chunks. XOR emission is explicitly refused.
* `vj_pack_verify` checks geometry, SHA and guards, then first/middle/last rows of every chunk against
  the source reference decoder within §5 bounds. Its row scratch is bounded independently of tensor height.
  The v2 envelope remains metadata-only; streaming/verification does not imply GPU upload or serving support.
* The measured-bandwidth/KLD promotion law is implemented as pure `promote_sub4_q3`, default off; the CLI
  still only offers the fallback once VRAM is short. Measured shape/M-bucket selection, `UnpackerRegistry`
  serving hooks, fused dispatch and real-model KLD / `vj-eval` remain pending. Exact next step:
  `docs/plan/TECH_PHASE_C.md` §3.8; `ops/rig_jobs/MANUAL_RUN.sh` retains `skip VJ-304`.
