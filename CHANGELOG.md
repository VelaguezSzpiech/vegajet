# Changelog

## 2026-12-29: Unified 3-Layer VegaJet Engine (Spine + 4 Production Packs)

- **Layer 1 — Shared C++20 Runtime Spine (`core/spine/`, `include/vegajet/spine/`, `cmake/lanes/spine.cmake`):** Added `libvegajet_spine.a` + `test_spine` + `test_spine_v2` unifying MI50 HBM/junction/VrMem1 thermal protection (`88/78 °C` junction, `71/64 °C` HBM, `122/116 °C` VrMem1 soft pause; `95/80/126 °C` fail-closed hard stop), TP=3 FP16 + row-scaled INT8 BAR0 AllReduce + `AcceptMoEBudget`, 0 ms `SuffixTrie` + `SpecFitPruner`, Two-Stage Coarse-to-Fine 1M Quest sparse indexer + `StrideKV (s=2)`, `EngineRegistry`, shared `sampler` (`temperature`/`top_p`/`top_k`/`min_p`/`repeat_penalty`/`seed`/stops), per-request `reasoning` effort + `max_thinking_tokens` force-close parser, `chat_format` tool-call normalizer, and `vram_planner`.
- **Day-0 Onboarding, Profiles, Router & Verification (`tools/vegajet_{onboard,verify,router}.py`, `engines/vegajet_profiles.json`):** Added `./vegajet-run plan`, `onboard`, `verify`, `router` (single-endpoint localhost auto-switching proxy with hot-reloadable profiles + SSE streaming), and `--profile` support on `serve`.
- **Layer 2 — Shared `gfx906` Primitives (`ops/kernels/spine/`):** Added `coarse_fine_indexer.hip` (compiled via `./vegajet-run build spine`, 14/11 VGPR, 0 spills, 0 LDS).
- **Layer 3 — Synced All 4 Production Tuned Engine Packs:**
  - **Qwen4-35B-A3B (`tools/q4`, `ops/kernels/q4`):** Updated to 30×118K swarm build (`--ctx 122880`, `--chats 30`, `--park-gb <= 12`, 293–419 tok/s single, 492 tok/s 4-at-once).
  - **Hy4.1 Flash (`tools/hy41`, `core/hy41_*.hpp`, `ops/kernels/hy41`):** Added 1M-context DFly2.1 engine (152–205 tok/s, `--stock` toggle, [docs/models/HY41.md](docs/models/HY41.md)).
  - **Mistral 5 Nano (`tools/m5n`, `ops/kernels/m5n`):** Updated to 10×250K long-swarm release (89.05 Q8 / 93.30 Turbo INT8 BAR0 tok/s per chat × 10 sessions @ 250K, gated K2 MTP, 16K reply limit, `--turbo` & `--long-swarm`).
  - **DeepSeek V4.1 Flash (`engines/deepseek`):** Preserved verified Recipe E / GIGA + IQ1_M packs behind the unified `vegajet-run` VrMem1 thermal guard.
- **Unified CLI:** `vegajet-run` now builds `spine` and manages all 5 targets (`qwen4`, `hy41`, `mistral-nano`, `deepseek`, `deepseek-iq1m`).

## Unreleased (2026-12-23): engines per model

- `vegajet-run` downloads, builds and serves the engines for Qwen4-35B-A3B, Mistral 5 Nano and DeepSeek V4.1 Flash 1214 on three MI50 cards.
- New engines: Qwen4 (`tools/q4`), Mistral 5 Nano (`tools/m5n`), DeepSeek GIGA FITQ live settings (`engines/deepseek`) and the experimental DeepSeek IQ1_M engine with experts in host RAM.
- The Iron Rule is now part of the repository (`tools/iron_rule`), with specs for all of these models. X-Ray and MRI updated.
- Checked on three MI50 cards on 2026-12-23 with this tree and `vegajet-run`: Qwen4 passes `tools/q4/live/live_test.py`, Mistral 5 Nano answers one and four chats, DeepSeek answers short prompts and one of about 3,000 tokens with 107 to 134 tokens/s. The IQ1_M engine was built, not run.

Known problems:

- About 40 of 685 CPU tests fail. All but a few test the DeepSeek development code (names `test_ds41_*`) and failed the same way on its development branch; most expect older schedules.
- `test_vm_layer_program`: the universal engine's planner may give `ResidualAddF32` and `ActMulF32` steps to the IQ feed-forward kernel, which refuses them. Models with IQ-packed feed-forward layers can stop with an error in the universal engine. The four engines above do not use this path.

## Unreleased (`feat/universal-engine` @ `2026-12-11`)

### Model-driven optimization factory (`d91f0ff`)

- Added static and live plan audits, executed-shape X-Ray cards, exact Tier 1 replay and `tools/vj_auto.py --model <gguf>`. See the [capture and starting queue](docs/STATE.md).
- Added resident-weight Tier 3 screening with cold confirmation, structured retry feedback and cross-worktree build reuse. Configured Tier 0 took 47.4 s; Tier 2 took 43.0 s on an existing build.
- Updated the [three-card calibration](docs/RIG_POLICY.md) to 2.52 TB/s warm HBM2. Earlier scorecards retain their original conditions.

### Added & Improved (`2026-12-08` Sub-10 ms Verify-Straight Sprint)
- **Fused-AR `tile_rows = 256u` fix (`core/vm_engine.cpp`):** Fixed `verify_batch` clamping `bar_host[ai].tile_rows` to `2048u` instead of `256u`, unlocking 16-WG fused 4-wave `AR + HcPost + 8-seg SS` across all 79 straight-line AllReduces (`-0.37 ms/step` GPU verify).
- **Straight-Line M-Token PLE Verify (`ops/kernels/vj_vm_verify_straight.hip`, `ops/kernels/vj_vm_straight_desc.hpp`, `core/vm_engine.{hpp,cpp}`, `ops/kernels/hsaco_gates.txt`):** Added `PleVerifyDesc` and `vj_vm_ple_verify_straight` (`6,684 B` `.text`, `0 B` spill, isolated barrier block, LumoTree snapshot + continuous-batch `slot_mode` support), bringing verify coverage to `81/81` straight-line launches (`82` dispatches) and eliminating the `~358 µs` bytecode fallback (`-0.25 ms/step`).
- **MoE Phase 4 `fo` alias & 240-WG barrier removal (`ops/kernels/vj_vm_verify_straight.hip`):** Quantized shared-expert activations once into `d->xq`/`d->xs` before Phase 3's existing barrier and deleted the redundant 240-WG `tile_flag_sync(..., 4u)` (`moe.p4_down` `-0.133 ms`, `-0.15 ms/step` GPU).
- **Bit-exact BF16 router auto-packing + 4-row shared-expert widening & WG-first scheduling (`core/vm_engine.cpp`, `ops/kernels/vj_vm_verify_straight.hip`):** Automatically verifies and packs zero-padded BF16 router weights to `uint16_t` (`-41.94 MB/step/rank`, 100% bit-exact, opt-out via `VEGAJET_NO_ROUTER_BF16=1`); widened shared-expert Gate+Up to 4 rows/WG (`64 threads/row`) with L1D-cached `fcur` and dispatched shared-expert WGs first (`wg 0..sh_tiles-1`), eliminating `moe.p1_rtr_sh` WG imbalance (`bar_wait` `1.47 -> 0.85 ms`, `moe.p1_rtr_sh` `0.823 -> 0.766 ms`).
- **Atomic-free `split_k = 4` MoE Phase 3 + 10–12 WG quant (`ops/kernels/vj_vm_verify_straight.hip`):** Eliminated `d->efs` zeroing, `__threadfence()`, and `__atomic_fetch_add` from Phase 3 by writing `split_k = 4` tiles directly to `d->efq` followed by a 10–12 WG `quant_sub4_32` pass (`moe.p23_topk_gu` `1.970 -> 1.841 ms`, `-0.129 ms/step`).
- **Back-to-back `mubuf_x4_nt` before `xor8_w4` in `gemv_q8_verify_lds` (`ops/kernels/vj_vm_verify_straight.hip`):** Raised inner-loop VMEM MLP `0.7 -> 1.0` (`-0.046 ms/step` across `gdn.qkvz_conv_ba`, `gdn.ssm_out`, `gqa.qkv`).
- **Verified Result (`3× MI50 32 GB`, `TP=3`, `Qwen4-35B-A3B-UD-Q4_K_XL`, `VEGAJET_DENSE_W4=1`):** GPU verify dropped `10.93 -> 9.96 ms/step` (`-0.97 ms/step`), step wall `12.11 -> 11.15 ms/step` (`167.04 tok/s` at `0.88` accept; `177.8 tok/s` at matched `0.97` accept; uninstrumented `--sweep 4 -n 128` `10.90 ms/step`, `4/4` token-identical); `vj_vm_verify_straight_w4.hsaco` gates PASS (`5` kernels, `max VGPR=63`, `0` SGPR spills, `0 B` private spill, `max .text=24,140 B`, `lds_dword=0`), `0 UE / 0 CE / 0 DE`.

### Earlier Unreleased (`feat/universal-engine` @ `ad1fda6`)
- **`95625cb` (`vj_vm_straight.hip`):** 8-warp parallel block-32 quantization in `hc_norm_q8_240wg`, producer-fused `hc_up_reduce_q8` / `HcPost` elimination, and L2-coherent (`glc=1, slc=0`) intra-GPU tile flags (`max VGPR=63`, `0` SGPR spills, `0 B` private spill, `.text=23,148 B`, `lds_dword=0`).
- **`3a85096` (`vj_vm_verify.hip`, `core/vm_engine.{hpp,cpp}`):** Unblocked `M=2..12` speculative verification super-kernels (`kMaxVerifySnap = 11`, `kMaxM = 12`, 4-token / 4-hit scalar tiling with `kMaxUnique = 128` MoE deduplication and fail-closed overflow status; `max VGPR=64`, `0` SGPR spills, `0 B` spill, `.text=22,656 B`, `lds_dword=0`).
- **`29dbddc` (`vj_vm_ar.hpp`, `vj_vm_spec_ops.hip`, `core/vm_engine.{hpp,cpp}`):** Fixed `M>1` `TP=3` verify and AllReduce defects: sized batch P2P RX buffers with fail-closed payload bounds checks (`T2b`), isolated BAR0 mailbox flag slots to 64-byte cache lines (`kPeerFlagU32Stride = 1024u`, `ar_tiles <= 64`, `T1`), removed `< (1u << 29)` epoch resets (`T3`), gated `kArFlagFp16Wire` consistently (`T4`), serialized `s.verify_dispatches` (`V2`), and added `__syncthreads()` after `sm_ell[m]` writes (`E1`).
- **`ad1fda6` (Sidecar 2 & 3 consolidation):** Wired `vj_moe_eq2.hsaco` (`max VGPR=63`, `.text=7,404 B`, `0 B` spill, `lds_dword=0`), `eq2_moe_dispatch` / `eq2_moe_union`, lossless `VJ_IQ_PACKED` ranking in `ops/universal_support.cpp`, and Sidecar 3 batched prefill (`vj_prefill_w4a8.hsaco` / `vj_prefill_seq.hsaco`, `max VGPR=63/54`, `.text=3,064/6,700 B`, `0 B` spill, `lds_dword=0`, `plan_prefill_dual_splitk`).

### Historical `TP=3` Scorecard (`3× MI50 32 GB`, earlier power cap, `0 UE / 0 CE / 0 DE`, `TMem = 44–48 °C`)
- **`Qwen4-35B-A3B-UD-Q4_K_XL` Raw `M=1` Decode (`VEGAJET_MTP_K=0`, default):** **`99.6–104.1 tok/s` warm** (`9.60–10.04 ms/tok` wall, `9.18–9.23 ms/tok` GPU), **`4/4` token-identical parity**, `81/81` straight-line launches.
- **`Qwen4-35B-A3B-UD-Q4_K_XL` Batched Prefill (`VEGAJET_SWEEP_PP=512`, `VEGAJET_PREFILL_W4A8=1`):** **`924.5 tok/s` (`553.8 ms`)**, `2/2` parity.
- **`Qwen4-35B-A3B-UD-Q4_K_XL` Opt-In Spec Verify (`M=2..12`, `2/2` parity, default-off):** `VEGAJET_MTP_K=1 + VEGAJET_EQ2_MOE_UNION=1` = `64.6 tok/s` warm (`15.47 ms/tok`, `0.55` mean accept); `VEGAJET_MTP_K=2 + VEGAJET_SPEC_CASCADE=1` = `52.0 tok/s` warm (`19.24 ms/tok`, `0.28` mean accept). Keep `VEGAJET_MTP_K=0` and `VEGAJET_EQ2_MOE_UNION=0` default-off until verify super-kernel fusion eliminates the `2.4×` verify step overhead.
- **`Flint Q8_0` Raw `M=1` Decode (cross-architecture):** **`73.1 tok/s` (`13.69 ms/tok`)** (~100% Rank 1 HBM2 saturation via double-buffered `vj_vm_gemm.hip`).
- **Offline Gates:** `EQ1/EQ3 GATE: PASS (13/13 kernels)`; CPU `-Werror` `ctest`: `332/336` passed (4 pre-existing unrelated failures: `test_cli_reference`, `test_interp_dense_qwen3`, `test_interp_qwen4exp_e2e`, `test_universal_e2e`); `tools/privacy_audit.sh`: `PASS (rc=0)`.

## Earlier Unreleased (sprint/v0.2-base)

### Fixed
- **SGPR spilling is now gated as hard as VGPR spilling.** The messagepack metadata reader in
  `core/kfd_runtime.cpp` never parsed `.sgpr_spill_count` / `.vgpr_spill_count`, so a spilling kernel loaded green:
  the default `vj_universal_vm.hsaco` build spilled 10-16 SGPRs into VGPR lanes in 7 of its 9 block kernels while
  reporting 0 B scratch. `gate::evaluate()` now fails on any nonzero SGPR spill, both counts are parsed into
  `LoadedKernel`, the build gate prints `max_sgpr_spills`, and `vj_universal_vm` builds with
  `-disable-machine-licm` so both VM twins are 0-spill. One named frozen parity oracle keeps a printed exemption
  (`gate::lane_sgpr_spill_waived`), shared by the loader and the build gate.
- **Deterministic barrier sense across sequence resets.** The kernels wait for an exact sense match
  (`vj_vm_straight.hip:99`), but `reset_sequence()` restored `bar_sense = 0`, so each run's first barrier expected
  the value the previous run leaves behind when it used the slot an odd number of times; a lost zero-upload race
  then released waiters before all workgroups arrived and consumed half-written scratch, silently. On the 3x MI50
  rig, Qwen4-35B-A3B TP=3, identical binary and command: 2/3 token-identical before, 3/3 after (raw M=1 and MTP).

### Added
- **Batched-prefill sidecar** (`vj_prefill_w4a8.hsaco`, `vj_prefill_seq.hsaco`, Dual Split-K planner, PLE
  pre-gather): a standalone double-buffered 64x128x64 W4A8 prefill GEMM (`v_dot4_i32_i8`, 68 B padded LDS rows,
  register-targeted `buffer_load_dwordx4` with `LDS=0`, 63 VGPR, 0 B private, `.text` 3064 B, `lds_dword 0`), a
  combined 16:1 head-packed FA2 + 128-WG WY/Neumann GDN sequence object (54 VGPR max, 0 B spill, `lds_dword 0`),
  `plan_prefill_dual_splitk()` (engages Split-K when `ceil(N_out / 64) < 240`, i.e. skinny `hc_*` / TP=3
  projections), and the one-shot OpenMP PLE pre-gather in the VM host step. All three levers are default-off
  behind `VEGAJET_PREFILL_W4A8` / `VEGAJET_PLE_PREGATHER` / `VEGAJET_DUAL_SPLITK`. CPU references:
  `tests/test_prefill_w4a8.cpp` (double-buffered pipeline == the documented sequential order bit for bit,
  max_rel_err < 1e-3 vs double), `tests/test_prefill_dual_splitk.cpp`, `tests/test_prefill_toggles.cpp`; the PLE
  gather benchmark covers M = 64 / 512 / 2048.
- **Minimax (water-filling) bandwidth partitioner** (`shard::minimax_tiles` / `minimax_rows`): minimises the
  slowest rank's share instead of largest-remainder apportionment, which minimises the sum of remainders and can
  hand the spare unit to a card that is not the bottleneck. Exact on the historical asymmetric test vectors
  (512/16 -> 176/160/176, 14336/32 -> 5024/4288/5024, 248320/64 -> 86976/74368/86976), wired into the TP planner
  at a per-tensor quantum. Existing Hamilton paths are bit-identical for every pre-existing caller.
- **Eq3 low-rank differential GDN tree** (`ops/kernels/vj_vm_spec_ops.hip`): conv pre-pass / frozen-root
  differential verify / deferred Mode A-B commit at 240x256 wave64, with the FP32 commit tape that must never be
  narrowed (Mode B replays it for 0 ULP rollback). Gated at VGPR 25/64/60, 0 B spill, 0 SGPR spills, `.text`
  2212/5640/5264 B, `lds_dword 0`. CPU reference twin plus `tests/test_gdn_tree_diff.cpp`: Mode B memcmp-identical
  on state and accepted-node output across 45 (M in 1/4/8/16 x topology x a) cases, Mode A worst 1.19e-07 against
  a 1e-6 bound, and an FP16 tape shown to break exact rollback. `VjVmTreeDesc` is additive (40 B, reached through
  `GdnDelta`'s unused `ptr1` behind `Flag::TreeBatch`), so existing descriptors and `M == 1` are unchanged.
- `tools/check_eq1_eq3_gates.sh`: offline ISA + privacy gate over `vj_universal_vm*.hsaco` and
  `vj_vm_spec_ops.hsaco` (0 B spill, 0 SGPR spills, VGPR <= 64, `.text` < 24576 B, `lds_dword == 0`).

### Fixed
- **Eq3 conv-ring layout and node frame.** The tree kernels indexed the frozen conv ring `[K-1][conv_dim]` while the
  engine packs it `[conv_dim][K-1]` (oldest first inside a channel, exactly as `vj_universal_vm.hip gdn_conv` and
  `vj_vm_batch_ops.hip` mode 4 walk it), so every tap after the first read a neighbouring channel's history. The
  kernels now use the engine's layout, and a plan `node_bias` frames node `m` onto the engine's token row `m-1`
  (`-1`) without biasing a pointer. Unknown plan flags and any other frame are refused by `tree_geom_ok`.

### Changed
- **Eq3 Mode B commit now replays in the sequential chain's own order.** `vj_gdn_tree_commit_kernel` used the verify
  kernels' 16-lane slice split; the chain (`vj_universal_vm.hip gdn_delta`) uses Split-V wave64 with lane *l* owning
  key rows *l* and *l+64* and a xor 32..1 reduction. The two orders disagree on 56 of 56 accepted paths (up to
  1.79e-07 in the state), so Mode B could not be a 0 ULP rollback of the chain whatever the tape held. The commit
  kernel is rewritten to the chain's mapping -- one value column per wave, two state registers per lane -- and drops
  from VGPR 60 / `.text` 5256 B to VGPR 47 / `.text` 3972 B, still 0 B spill and 0 SGPR spills.
- **`gdn_col_step` folds the state update with `fmaf`**, matching `gdn_delta`. The product-plus form alone moved the
  state by 1.19e-07 over an eight-node path -- a second, independent ULP source from the reduction order.
- **`gdn_decay_chain`**: the tape replay uses the chain's own `__expf` rather than the oracle's `expf`, which disagree
  in the last bit for a large fraction of inputs.

### Added
- **`vj_gdn_tree_norm_kernel`** (240 x 256): seeds the tree's own conv plane from the sequential path's conv rows,
  applying the chain's own `l2_inv` in the chain's own reduction order. Normalising inside the verify kernel cost
  32 B of VGPR spill at the 64-VGPR gate, which is why it is a separate pass; the chain's raw conv rows are never
  written. Gate: VGPR 28, 0 B spill, 0 SGPR spills, `.text` 1940 B, `lds_dword 0`.
- **`VjGdnTreePlan::conv_tree`** (88 B plan, additive): the tree's own normalised `[M+1][conv_dim]` plane.

### Notes
- The Eq3 arm (`VEGAJET_EQ3_GDN_TREE`) is wired and default-off, and is inert on today's builds: the launch is
  gated on plan producers (conv weights, raw rows, ring/rec outputs) that do not exist yet, and the GDN conv ring
  is still transposed between the engine (`[conv_dim][K-1]`) and the tree kernels (`[K-1][conv_dim]`).
- Measured neutral on Qwen4-35B-A3B TP=3 (raw M=1 and live MTP, 3/3 token identity both sides); the shard-policy
  and LM-head minimax changes were reverted in this pass because they broke `test_universal_e2e` (a 64-row test
  head cannot give 3 ranks a whole 64-row unit) and bought no measured speed.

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
