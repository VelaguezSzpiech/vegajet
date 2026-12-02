# Changelog

## Unreleased (sprint/v0.2-base)

## 0.1.3 (2026-12-02) - Phase A gate

Gate A (VJ-111) on the 3x MI50 rig with row A6 (TP=3 Hybrid tg128, -1.09 % vs v0.1.2) downgraded by the owner;
see `release/ALPHA_NOTES.md`. TP=3 pinned: raw 177.5, Hybrid 413.7 / 420.6 tok/s, 32/32 + 129/129. TP=2: 32/32,
MTP 129/129, Hybrid 129/129.

### Fixed (this cut)
- **Vulkan RoPE on AMD**: cos/sin are evaluated on the host; GLSL `sin`/`cos` lower to approximate `v_sin_f32` /
  `v_cos_f32` on RADV. `test_vk_dense` and the Vulkan suite (18/18) pass on an MI50 and on llvmpipe.
- **Regression gate honours DEC-010**: MTP-K4 parity informational at TP >= 3 in `regression_gate.py` too.
- **VJ-205 report** says `pass` when the job passes; J6 compares the CPU replay the way the kernels differ.
- **SDMA copy queue (opt-in, new)** in the KFD runtime, following the kernel's gfx9 encoder and doorbell protocol;
  VJ-208 `kfd-sdma` qualifies on an MI50: `return_engine sdma`, 7.1 GB/s bulk duplex, error 1.2e-7.

### Added (this cut)
- Gate A6/A7 baselines and `VJ_BASELINE_DIR` for J2; `tools/gate_evidence.py`; GATE_NIGHT B packages what the box
  can and SKIPs RPM without `rpmbuild`.
- `.vjpack` format 3 (one group per upload call, fused and gathered calls); lossless on the GPU, LM head only on
  the real model so far.

## Earlier on sprint/v0.2-base (before 0.1.3)

First contact with the 3× MI50 rig for the v0.2 branch (TheRock 7.12 toolchain, 42/42 code objects).

### Added
- **VJ-201 `.vjpack` (opt-in `--pack FILE` / `VEGAJET_PACK`)** - owner-approved hook in the frozen runner (freeze
  `38dbff36...`). On the rig at TP=2 the pack loads and every result line is identical with and without it; it
  serves only the LM head so far (833.6 MiB of 4.38 GB), so there is no load-time gain yet.
- **Wave 5**: 30-min A->D DAG scheduler, VJ-309 Vulkan model runner, VJ-215 advisor jobs, VJ-202 HTTP logprobs,
  metrics manifest, `doctor --fix` root consent.

### Known limitations
- **VJ-208 has no SDMA return path**: the KFD runtime has no SDMA queue, so the (now KFD-only) bench returns through
  a compute copy and `kfd-sdma` fails by rule. Ring, latency (p99 451 us) and parity (1.2e-7) pass on an MI50.
- **`test_vk_dense` fails on RADV (MI50)** by 1.3e-4 at one element; it passes on llvmpipe.
- **MTP-K4 speculative decoding is not exactly lossless at TP=3** (DEC-010; J2 passes under it on a7032d4: TP=2
  32/32 + 129/129 + 129/129, TP=3 pinned 32/32 + Hybrid 129/129, MTP 4/129 informational). The M>1 verify kernels are not
  batch-invariant with M=1 decode, and at TP=3 a near-tied token flips with the GDN/MoE split or kernel variant
  (measured 3-62/129 on the prose trace). TP=2 is exact on every metric; at TP=3 Hybrid is gated at 129/129 on a
  pinned split and raw decode is exact. A batch-invariant kernel lane is open.

### Fixed
- **J4 layer microtest (`max_err 1.029e+12`)**: J3 dumped at TP=3 while the test is the TP=2 rank-0 shard, and the
  tiled MoE Down kernel was launched without its `lff`/`is_sub32` arguments. Rig: J4 PASS 20/20, bit-exact.
- **VJ-221 serve smoke** loaded the 2-layer micro model into the 48-layer runner (`Missing F32 tensor
  blk.2.attn_norm.weight`); it now serves the full model on the whole rig. Rig 1a7841c: VJ-221 PASS (chat, stream,
  OpenAI and Anthropic SDK recipes).
- **VJ-208 bench** linked the HIP runtime (`hipSetDevice failed`); it is KFD-only, with in-place USERPTR
  registration and five verification bugs fixed.
- **`.vjpack` writer on the real model**: `attn_output` geometry and `n_ff_exp` from metadata.
- **TP=3 speculative decoding lost exactness on most rigs.** The GDN key-group split put the extra group on rank 0
  (6/5/5), and speculative verify was then lossless on only 15–29 of 129 code tokens. With the extra group on the last
  rank (5/5/6) it is 129/129. The sharder now always orders it that way. Measured: Hybrid tg128 **423.8 tok/s,
  129/129**, raw tg128 177.7 tok/s, Tier-1 parity 32/32.
- **TP=2 decoded garbage on unevenly matched card pairs** (Tier-1 parity 1/32): a 15/17 query-head split needs 4352
  output-projection columns and the persistent kernel stages 4096. Multi-rank 32Q/2KV attention is now split
  evenly. Measured on two different pairs: 32/32, Hybrid 342–352 tok/s, 129/129.
- `vegajet bench --tp N` now runs on N cards; before, the Ornith engine used every visible GPU and the JSON still said
  `"tp": N`.
- The zero-spill load preflight refused the whole code-object set because the frozen-oracle vocab argmax kernel spills
  SGPRs into VGPR lanes (0 B scratch). That one kernel is waived for lane-only SGPR spills.
- The planner reserves 256 MiB runtime headroom per GPU, so it no longer reports "fits" for plans the engine refuses
  (TP=2 at 8192 context needed 29.82 GiB of 29.79).
- `doctor --bench` says why calibration fell back to sysfs estimates.
- Vulkan: `VJ_VK_DEVICE` picks the device; the first discrete device was the display card on mixed-vendor hosts.
- Rig jobs: TP=2 steps select an even-split pair; J2 runs TP 2 and 3 separately; VJ-212 runs the audit with its
  manifest and a re-derived barrier rule; J3 keeps the plane J4 needs; VJ-217 generates `SHA256SUMS`; VJ-220 steps its
  context down until the engine accepts it; VJ-221 no longer mis-quotes its paths; `vegajet qualify --tp N`.

### Added
- `vegajet features`, `--backend kfd|cpu|vulkan|auto` and a shared feature registry.
- `vegajet bench --hw-profile FILE --cards SPEC`; bench JSON records `actual_tp`, `cards_selected`,
  `hw_profile_source`, `split_plan_hash` and `git_sha`.
- Tools: `env_check.py`, `state_ledger.py`, `campaign_preflight.py`, `gguf_slice.py` (2-layer micro models),
  `load_once_harness.py`, `rig_run.py`, `vj_fast_gate.sh`.

### Known issues
- The GDN layout dependence of speculative verify has a kernel-side cause that is not found yet; the sharder avoids it.
- One intermittent GPU page fault in 7 TP=2 loads (golden capture, `ornith_gpu.cpp:4817`); not reproduced in 2 reruns.
- `vegajet plan` cannot budget hybrid/MLA KV yet (VJ-201).

## v0.1.2 (2026-11-27)

A source release on 3× Instinct MI50 32 GB running Ornith-122B (TP=3, decode-only measurements, ECC 0/0).

### Changed
- **Faster speculative verify (on by default).** The dense M=9..12 verify GEMM now uses
  `ornith_gemm_q4a8_m12_x_kernel`. One 1024-thread workgroup per CU stages the whole activation in LDS once and
  walks 32-row chunks, instead of every 8-row workgroup re-staging it. The LDS layout is conflict-free. Per-lane
  arithmetic is identical, so output stays bit-exact. Hybrid code: **390 -> 418 tok/s** (tg128) and
  **384 -> 412 tok/s** (tg512), 129/129. `VEGAJET_VERIFY_GEMM_X=0` restores the previous kernel.
  `VEGAJET_VERIFY_GEMM_X=2` also routes M<=8; it is NOT bit-identical for MTP prose and is for investigation only.
- **Faster raw M=1 AllReduce (on by default).** The four M=1 super-kernels now come from `vj_ornith_super_l`,
  a lean build of the `_x` source with every experimental feature compiled out. In the TP=3 AllReduce both peers'
  fp16 packets are loaded together and the RMS weights are L2-touched during the flag spin; the post-AllReduce
  full-grid barrier is replaced by a workgroup-0 broadcast flag. Bit-exact. Raw tg128 **174.0 -> 175.6 tok/s**
  (mean of 3 vs 4 warm runs), 129/129. `VEGAJET_SUPER_X=0` restores the previous kernels.
- The speculative depth choice prices the proposal and the catch-up (`observe_catchup`).
- Version string: `vegajet 0.1.2`.

### Added
- Diagnostics:
  - `VEGAJET_BYTES_BREAKDOWN=1` prints per-stage HBM bytes per token.
  - `VEGAJET_PROFILE_DUMP=<path>` (with `VEGAJET_SUPER_PROFILE=2`) dumps per-workgroup stage ends and per-GPU AllReduce wait windows.
  - `--dump-tokens` writes token-id dumps, with a `token_compare` gate.
  - The warm engine accepts `--n-predict`.
- Experimental, off by default: `VEGAJET_MOE_PREFETCH` (L2 warm-up in the MoE super kernel). It is measured
  slower (174 -> 132–154 tok/s) and kept as a diagnostic.

### Fixed
- The hardware preflight parses the active DPM clock without `<regex>` (accepts `MHz` and `Mhz`); the CI
  `-Werror`/sanitizer build is clean.
- The MoE `_x` feature bits no longer collide (TOP8 moved to bit 24; the sense counter wraps at 2^24).

## v0.1.1 (2026-11-27)

A source release. Measurements were taken on 3× Instinct MI50 32 GB running Ornith-122B; see the README's
three-card scorecard for the conditions.

### Added
- Three-card GPU execution (`--tp 3`) with bandwidth-proportional shards: a TP=3 N-way BAR0 AllReduce, the
  speculative-verify epilogue prepush (`VEGAJET_TP3_EP`, on by default) and dispatch-thread pinning
  (`VEGAJET_DISPATCH_CPUS`) with hardware preflight checks.
- A persistent GQA KV-quant super kernel (`VEGAJET_KV_QUANT=q8_0|q4_0|turbo3`). `q8_0` runs at the speed of the
  unquantized cache at short context (173.7 tok/s).
- Independent batched decode rows (`VEGAJET_GPU_BATCH=2..8`, `--bench-mode batch`): rows agree, and row 0 matches
  raw decode 129/129. Aggregate throughput is 1.23× raw at B=4.
- Diagnostics: `VEGAJET_SUPER_PROFILE=2` (critical-path stage stamps over all workgroups), `VEGAJET_VERIFY_PROFILE`,
  `VEGAJET_MEGA_PROFILE`, per-verifier `spec_cycle_ms` breakdowns, `VEGAJET_RAW_TOKEN_REFERENCE` (token references
  that persist across engine restarts) and `VEGAJET_BENCH_CONTEXT`.
- Experimental, off by default: `VEGAJET_AR_FUSED`, `VEGAJET_TOP8_WG0`, `VEGAJET_GDN_VSHARD`, `VEGAJET_MEGA`,
  `VEGAJET_VERIFY_N3`, `VEGAJET_SUB4_DOT8` / MiLo / `VEGAJET_TCC_XOR`, `VEGAJET_SPEC_ACCEPTMOE`,
  `VEGAJET_SPEC_EVICT`, `VEGAJET_OFFLOAD_EXPERT_FRAC`, and an opt-in `_x` super-kernel module for experiments. The
  default super kernels are unchanged.

### Changed
- On by default: the zero-tax suffix cascade (Hybrid 338.9 -> ~368 tok/s), the LumoTree GDN verifier
  (-> ~382 tok/s) and `VERIFY_FAST` (-> 390.5 tok/s). All three match raw decode 129/129 on repeated code.
- Version string: `vegajet 0.1.1`.

### Fixed
- Warm-engine variants rebuild options from the post-environment load options. Before this fix,
  `VEGAJET_GDN_VERIFY=lumotree` page-faulted on unallocated ring states.
- AcceptMoE keeps exact routing for 2-8-row ring batches and for prompt prefill again.
- Batched decode rows: fixed row-logit indexing and GDN state ordering. Before the fix, rows could disagree.
- The super-kernel sense counter wraps below the flag bits.

### Measured and left off
The README lists results for `AR_FUSED`, `AR_TILE_PIPE`, `TOP8_WG0`, `MEGA`, `SUB4_DOT8=q3`, `SPEC_ACCEPTMOE`,
`VERIFY_N3` and the KV-quant formats.

## v0.1.0-alpha.1

First public alpha: two MI50 32 GB cards (`--tp 2`). See `release/ALPHA_NOTES.md`.
