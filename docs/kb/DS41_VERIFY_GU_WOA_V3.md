# DS41 M-token verify: gate/up and W4 wo_a v3

`VJ_DS41_VERIFY_GU_WOA_V3=1` enables the two schedules below. It does not
change M=1 decode, fast prefill, weight layouts, or the choice of down kernel
(`VJ_DS41_VERIFY_MOE_V2` still controls down). With v3 off, the loader does not
probe the three new code objects. This is an offline candidate: the performance
hypotheses need a new silicon measurement.

## What the baseline was doing

The supplied M=4 zero-sync MRI reported 14.544 ms in GU and 5.286 ms in W4 WoA
across 40 layers. It measures the kernels, not individual stalls. Source
inspection shows two distinct forms of repeated work:

- **GU v2** launches 600 groups of 1,024 workitems at M=4, including the groups
  that retire when the union is smaller than the worst case. Every candidate
  group first builds the full routed union and owner masks; CoPrune, when
  armed, also repeats its selector in every group. Surviving groups each own
  32 output rows. Gate and up each walk five 1,024-element K chunks, staging
  the same owners' activations from scratch for each phase: at least 20
  workgroup barriers in the K loops alone, with LDS and (for fused input)
  quantization on that critical path. The current raw k7 reference in
  `vj_ds41_k7_moe.hip` uses a 512-workitem launch, stages its input once before
  both phases, and pipelines full half-wave stripes. Its routed Q3 load is
  **b96**, not b128: the packed row has 12 B per 32 weights, so a naïve b128
  would reread 4 B of the adjacent block. Its shared W4 and activation vectors
  use b128.
- **WoA verify** already hoists W4 weights outside the token loop. It is not
  rereading the weight M times. The divergence from the raw ultra kernel
  (the `vj_mla_olora_w4_ultra.hiph` include) is that the verify kernel stages
  all M inputs again for every 8 output rows, in 2,048-element chunks;
  the raw ultra packs one input per 16 rows and stages a 4,096-element chunk.
  At K=4,096, the old verify kernel has four staging/completion barriers per
  group and twice as many row groups as ultra. Its per-row weight reuse does
  not remove that repeated BF16-to-Q8 work.

## V3 schedule

- **GU:** One prep packet builds a canonical first-occurrence table and packs
  each input Q8 block once in both consumer codec orders. Only one prep
  workgroup runs CoPrune; sibling workgroups pack independent input blocks.
  The 256T weight grid skips non-canonical candidates and streams each
  surviving expert once over its token owners. It keeps the raw Q3/W4 dot,
  FMA and half-wave reduction order and fuses SwiGLU plus Q8_1 output, including
  exact zero fill for inactive/pruned slots. The only compute workgroup barrier
  is before the cross-row Q8_1 output pass.
- **WoA:** One prep packet packs each `(rank-local group, token, K block)`
  once. A barrier-free weight kernel streams a b128 W4 block and its scale
  once across all token accumulators for each row. Two rows are assigned to a
  wave and streamed separately to cap register pressure; the second row reads
  the same cacheable activation tile, without repacking it or staging to LDS.
  Rank-local all-codes-then-all-scales layout and padded token strides are
  unchanged.
- The prep packets share a rank-local scratch allocation sized from the
  largest launch extent; prep and consumption are ordered by verify packet
  barriers. The 192-byte GU and 56-byte WoA argument prefixes fit the existing
  prebaked inline slot. Cached schedules patch the GU prep selector and the
  down descriptor, not the GU weight packet.

For the next MRI, include **both** prep and weight-kernel labels when comparing
against v2. The CPU parity tests exercise the layout and numerical schedule;
strict ELF/ISA checks verify generated resource limits. Neither proves latency,
cache hit rate, nor GPU token parity.
