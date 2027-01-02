# VegaJet on workstation — status 2026-11-26

> **CURRENT RIG STATE — 2026-12-11:** 1200 W PSU; 200 W per MI50; 1140 MHz HBM on all cards; MaxVoltageGfx 4100 and stock HBM timings. Agent/harness HBM hard stop 75 °C; guard kill 80 °C HBM/edge/VR and 90 °C junction; 0 UE/DE. Warm HBM read 841.3–841.9 / 840.8–841.5 / 839.7–841.2 GB/s (0c/45/48), TP=3 33.38/33.33/33.29%. Older conflicting policy and rig-state statements below are historical and superseded; see `$HOME/local-ai/RIG-POLICY.md`.

Hardware/firmware/OS setup: see `workstation-mi50-system-setup.md`.
Changelog and findings (every change, in order, with rollback): `mi50-changelog-and-findings-2026-11-26.md`.

## 1. What VegaJet is

A bare-metal LLM engine for gfx906 (MI50/MI60). It talks to `/dev/kfd` directly (own AQL queues, own kernarg ring,
own P2P all-reduce over PCIe BARs) instead of using the HIP runtime. Main model: **Ornith-1.5-122B-AD-D4**
(`$MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf`, qwen3.5-MoE family, IQ2_S/IQ3 experts),
run as tensor-parallel TP=2 across two MI50s with "super" fused kernels per layer type (GDN, GQA, MoE).
Optional speculative decoding with a DFlash2 drafter (`ornith-dflash2/…Q4_K_M.gguf`) and MTP head.

## 2. Repositories and branches

Workspace: `$MNT/coding/projects/vegajet-v011-integration/` (bare repo in `git/`, many worktrees).

| Worktree | Branch / commit | Use |
|---|---|---|
| `tree/` | `combined` @ `8a612ec` | Main branch; working copy is **dirty** (46 files, snapshot in `wip/tree-overlays-20261127`). Do not build releases from it. |
| `headwt/` (+ `headwt-build/`) | detached @ `8a612ec`, clean | Clean commit worktree used through 2026-11-26. |
| **`tp-x16/`** (+ **`tp-x16-build/`**) | **`tp/x16-pair` @ `3e5cc94`** | **Current work: TP=2 on the x16 pair (0c + 48)**. Based on `8a612ec`. |
| others (`rawlane`, `speclane`, `prose-fix`, …) | `8ceeafc` / candidate branches | Older experiment lanes |

Note: `a4ab09d` (the "baseline150" commit) is 23 commits older than `8a612ec` and lacks the queue-drain safety
commits (`8146f44`, `634e03d`, `eb14b30`), kernarg retirement (`b4bc948`) and code-object retention (`9f15b76`).
Don't build live runs from it.

Commit identity used: `OMP Assistant <omp@localhost>` (`git -c user.name=… -c user.email=… commit`).

## 3. Build and test

```bash
cd $MNT/coding/projects/vegajet-v011-integration
cmake -S tp-x16 -B tp-x16-build -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=OFF \
  -DVEGAJET_GFX_ARCH=gfx906 -DVEGAJET_ROCM_PATH=/opt/rocm \
  -DVEGAJET_HIPCC=$MNT/coding/opt/therock-7.12/bin/hipcc \
  -DVEGAJET_LLVM_OBJDUMP=$MNT/coding/opt/therock-7.12/llvm/bin/llvm-objdump \
  -DVEGAJET_OFFLOAD_BUNDLER=$MNT/coding/opt/therock-7.12/llvm/bin/clang-offload-bundler \
  -DVEGAJET_HSACO_DIR=$PWD/tp-x16-build/hsaco
cmake --build tp-x16-build -j 20          # 32 code objects; every one must print "hsaco gate PASS … 0 B spill"
gpuq run --purpose "ctest" --max-sec 900 -- env VJ_GPU_DEVICES=0,2 bash -c 'cd tp-x16-build && ctest -j 8'
```
- **`VEGAJET_CPU_ONLY` defaults to ON** — forgetting `-DVEGAJET_CPU_ONLY=OFF` gives a build with no code objects.
- Some ctests open `/dev/kfd` (`test_universal_vm_gpu`, `test_kfd_arena_tiers`, …): run ctest inside a gpuq window.
- Current: ctest **116/116**, hsaco gate 32/32, 0 B spill.

## 4. Running it

- GPU selection: `--gpu` or **`VJ_GPU_DEVICES`** with KFD scan positions: `0 = <pci-0c>`, `1 = <pci-45>`, `2 = <pci-48>`
  (`vegajet doctor --gpu list` prints it). `HIP_VISIBLE_DEVICES` has no effect.
- Shard split: `~/.config/vegajet/hw_profile.json` (written by `vegajet doctor --bench`, which is a GPU load → gpuq).
  Matched by PCI BDF. **This file is global** for every VegaJet build on the machine. Without it the split falls back
  to 808/856 GB/s by rank position. Current file: 0c 837, 45 745, 48 836 GB/s (48 at 1140 MHz).
- Supervised runs: `tp-x16/bench/tp2-x16/arm.py` + `tp2x16-window.sh` (copies also in `results/tp2x16.dhRzWe/`).
  arm.py needs a `watermark.json` beside it with the current boot id and kernel-journal cursor. It enforces cap
  150 W, rolling 10 s ≤ 155/160 W, TMem < 65 °C, guard heartbeat, blower tach, any UE/DE → hard stop, any CE on
  either rank (`ARM_GPU0_CE_LIMIT=0`) → soft stop (SIGINT drain), and asserts that <pci-45> stays idle.
  ```bash
  cd $MNT/coding/projects/vegajet-v011-integration/results
  gpuq run --purpose "TP=2 raw" --max-sec 1500 --loads 1 -- bash tp2x16-window.sh NAME raw|prefill|profile
  ```
- Model drive must be mounted: `sudo mount -o ro $MNT/ai-active`.

## 5. Current performance (lossless default path: super kernels on, GU_Q3 off, HEAD_Q4 off)

### Current state (end of 2026-11-26)
0c: 1140 MHz, strapped (runtime only), 990 mV. 48: 1140 MHz, stock timings, 990 mV. 45: excluded, 1000 MHz, 1,025 mV.
TP=2 raw **152.15 / 148.18 tok/s**, prefill 1449.93 / 1528.75, 129/129, +0 CE. Straps/990 mV gave no meaningful speed-up.

### Phase 2 result: <pci-48> raised to 1140 MHz
tg128 / tg512 **151.84 / 148.28 tok/s**, 129/129 + 32/32, 0 UE/DE/+0 CE on 0c and 48 (48 soak at 1140: 16 s, TMem 58 °C).
Profile 837/836 GB/s. Details: `tp-x16/bench/tp2-x16/README.md`.

### TP=2 on the x16 pair <pci-0c> (1140 MHz) + <pci-48> (1000 MHz), 150 W/card, 2026-11-26 — checkpoint before Phase 2
| Metric | Value |
|---|---|
| tg128 / tg512 raw | **146.95 / 143.43 tok/s** (6.80 ms/tok) |
| Parity | **129/129 (first_diff = −1), 32/32** |
| pp512 / pp2048 (dot8 + FWHT prefill) | 1448.33 / 1528.51 tok/s (first tokens 314 / 9338, PASS) — measured with the default split |
| Shard | 837 / 747 GB/s → LM_head 131200 / 117120 rows (52.8 / 47.2 %), GQA_Q 17/15, KV 2/1 |
| RAS | 0 UE / 0 DE / +0 CE on both ranks |
| TMem | ≤ 48 °C; instantaneous power peaks 153–164 W (cap 150 W) |

Per-token profile (s_memrealtime, ms/tok, rank0 | rank1, default split): gdn_super 2.350 | 2.432, gqa_super 0.721 | 0.728,
moe_super 2.979 | 2.903, lm_head 0.479 | 0.571, total 6.59 | 6.68. All-reduce waits on rank 0 (GDN AR 0.314 vs 0.208,
MoE AR 0.502 vs 0.286) show rank 0 waiting for the slower <pci-48> at 1000 MHz.

### Earlier references (2-card era, old pair 45 + old-48, now at 0c)
| Config | Result |
|---|---|
| 175 W, lossless fast path (VA_CLUSTER + VOCAB_MUBUF) | raw 160.0 / 156.0; Hybrid spec 339 tok/s 129/129; DFlash2 code 244; prefill W4A4+FWHT 1482.7 / 1580.3 |
| 175 W, opt-in lossy HEAD_Q4 | raw 162.7 / 158.2; MTP prose 1.06× raw |
| 150 W (W75 control) | raw ≈ 153.8 |
| Targets set by the user | raw 180, prefill 1800 — **not reached** |

## 6. What was done on 2026-11-26 (3rd card bring-up)

1. Inventory of the new card; found 16 GiB BAR and asymmetric P2P; identified cards by unique_id.
2. Host sync for 3 cards: guard BDFs, power-cap script (150 W hard), autosetup ceiling (150 W for N ≥ 3), gpuq
   card count, P2P verifier (3 cards / 6 links / full BARs), vrmem1 watcher per-device reporting.
3. Flashed <pci-48> to 113-D1631700-111 → after reboot: 32 GiB BAR on all cards, 6/6 P2P, parity gate passes.
4. Boot settings pinned: 1,025 mV (not the 925 mV default for 3 cards), stock HBM2 timings, per-card MCLK.
5. HBM soak tool fixed (`mi50-clean/kfd-engine`): the "hang after fill" was a compiler hazard in inline-asm loads
   without `s_waitcnt` (load results read/reused before arrival). Fixed with `__builtin_nontemporal_load`; same fix
   applied to the `load_u32x4_glc_slc` / `load_f32_glc_slc` helpers used by the int8 GEMV. All kernels 0 spill.
   Added `--device`, `--help`, drain-on-timeout, `--fill-chunk-mib`, `--post-fill-probe`; runtime filter
   `MI50_KFD_DEVICE`. Soak monitor `scripts/char3_loop.py` never kills on power/temperature/CE.
6. Card qualification: 0c @1140 clean (16.5 s soak), 48 @1000 clean, 45 throws ~10 CE per run at 1000 and 1080 MHz.
7. TP=2 on 0c + 48 in a fresh worktree; planner hw_profile entries now matched by BDF (commit `3e5cc94`).

## 7. Known dead ends (do not retry without new inputs)

DEP pruning (fires on 0.29 % of rows); bf16-sr GDN state (KL 0.80); GU_Q3 as-is (KL 3.5 — needs a grouped Q3
prefill kernel); in-place DOT8 Gate+Up at M=1; INT8 all-reduce wire; naive double-buffered GEMV prefetch (spills at
the 64-VGPR cap); K128 W4A4, C1 SWAR, FR-Spec, asymmetric TP CU masking, undervolt below 990 mV, GPU1 tight straps
at 975 mV. Lossy levers must be gated with a teacher-forced multi-step decode KL trace, not single-step KL.
Details: `results/v011-live-scorecard.md`, `results/HANDOFF-2026-11-27.md`, `.omp/diagnoses/`.

## 8. Open items and next steps

Approved plan (user, 2026-11-26), not started:
- **Phase 2 (x16 pair, ≤ 150 W)**: ~~step <pci-48> MCLK 1000 → 1080 → 1140~~ **done, locked 1140**; straps + 990 mV **done** (changelog A31–A36): straps clean on 0c only; 990 mV clean, no speed change. Original plan text: apply 0c's verified Hynix straps (REF 32000, RFC 249, RC 36, RAS 23,
  RP 12, RCDRD 13 — never 12) and on 48 only if CE-clean; then MaxVoltageGfx 3960 (990 mV) on both with parity
  and prefill checks.
- **Phase 3 (TP=3 with 45)**: VegaJet is TP=2-hardwired (≈ 68 two-rank sites in `ornith_gpu.cpp`, single-peer
  fused kernels). Needs 3-rank plumbing, a 3-way push-only all-reduce over 6 links (mi50-clean has
  `allreduce_rtt_bench_tp3` / `decode_gemv_dp4a_persistent_tp3` as references), asymmetric sharding, Q4 DOT8 promotion.

Other open items:
- `mi50-clean` changes (soak tool, megakernel helpers, runtime filter, monitors) are **uncommitted**; originals in
  `build/*.bak-*` and `/tmp/*.orig*` (tmp is lost on reboot).
- `vrmem1_watch` covers no card on the current VBIOS.
- vifte blower coverage: fixed 2026-11-26 — curve mix, safety floor and startup wait cover all three MI50s; safety floor verified per card by soak; 48's curve input verified via vifted's mix value.
- `amdgpu.cwsr_enable=0` (KFD trap-handler fault mitigation) awaits a user decision.
- `$MNT/ai-active` does not auto-mount after reboot.
- <pci-45> CE behaviour under VegaJet load is unknown at 1000 MHz.
- **TODO — Power-cap upgrade & 1000 W dynamic wattage governor** (not yet implemented; 150 W/card cap remains active): cap RTX 3070 at 150 W, raise 3× MI50s to 200 W (or 175–180 W intermediate step on the 1000 W Gold PSU), and add continuous 4-GPU + system wattage monitoring that automatically down-watts all GPUs to 100–150 W max (instead of shutting down) whenever total draw approaches/exceeds 1000 W. Full spec in `workstation-mi50-system-setup.md` §2.2.
