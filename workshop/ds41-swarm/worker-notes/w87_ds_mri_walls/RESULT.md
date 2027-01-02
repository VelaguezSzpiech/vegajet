# W87 — Offline gfx906 Diagnosis & Drop-in Optimizations: Verify MRI Walls

Workdir: `/srv/dev-bulk/vj-ds41-swarm/w87_ds_mri_walls` (strictly offline; live repo `/srv/dev-bulk/vj-ds41-swarm/repo` only read for reference / `git apply --check`).
Baseline live evidence: `handoff_diag_mri_xray/server.err` (3× MI50 TP=3, M=4 pos=454 = 25.478 ms; M=6 pos=484 = 29.834 ms).
Toolchain: `/srv/dev/opt/therock-7.12/bin/hipcc` (clang 22, `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none`), strict gate `/srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py`.

## 1. Deliverables

| Artifact | Path |
|---|---|
| Diagnosis / gates / roofline / oracle proof | `RESULT.md` (this file) |
| Drop-in macro-router object (same ABI, same symbol set, same grid) | `hsaco/vj_ds41_verify_macro_router.hsaco` |
| Drop-in verify CSA split-KV partial object (same ABI, same symbol set, same grid) | `hsaco/vj_ds41_verify_csa_splitkv_m.hsaco` |
| 3-column checksums (`sha256 size name`) | `SHA256SUMS`, `hsaco/SHA256SUMS` |
| Exact strict-gate logs (no-audit + audit) | `logs/gate_macro_router.txt`, `logs/audit_macro_router.txt`, `logs/gate_csa_splitkv_m.txt`, `logs/audit_csa_splitkv_m.txt` |
| Offline CPU bit-exact oracles + logs | `oracle/test_macro_router.cpp` (`logs/oracle_macro_router.txt`), `oracle/test_csa_splitkv.cpp` (`logs/oracle_csa_splitkv.txt`) |
| Clean git patch (env/compile-flag gated; verified `git apply --check`) | `lane.patch` |

Hot-swap contract: both objects keep the exact existing kernarg size/layout, symbol names, launch grid contract and bit-identical numeric semantics.
- `vj_ds41_verify_macro_router.hsaco`: `vj_verify_macro_router` (112 B `Router`), plus unchanged `vj_verify_macro_router_v2` and `vj_verify_macro_hc_router6`.
- `vj_ds41_verify_csa_splitkv_m.hsaco`: `vj_ds41_verify_csa_splitkv_m` (176 B `CsaSplitKvMArgs`), plus unchanged `vj_ds41_verify_rope_ring_long_m` and `vj_ds41_verify_csa_splitkv_reduce_m`.
- No host/CMake change is required for hot-swap: filenames and symbols are the existing live object names. The grid passed by the host is unchanged (so the wave floor is not altered).
- `lane.patch` adds wrapper sources `ops/kernels/vj_ds41_verify_macro_router_w87.hip` / `ops/kernels/vj_ds41_verify_csa_splitkv_m_w87.hip` and gates the new code behind `VJ_W87_MACRO_STREAM` / `VJ_W87_CSA_OPT`; default repo builds are untouched unless the wrapper is compiled.

Reproduce:
```bash
HIP=/srv/dev/opt/therock-7.12/bin/hipcc; BUND=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
$HIP --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I <repo> -o mr.bundle \
  <repo>/ops/kernels/vj_ds41_verify_macro_router_w87.hip
$BUND --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=mr.bundle --output=vj_ds41_verify_macro_router.hsaco --unbundle
$HIP --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I <repo> -o csa.bundle \
  <repo>/ops/kernels/vj_ds41_verify_csa_splitkv_m_w87.hip
$BUND --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=csa.bundle --output=vj_ds41_verify_csa_splitkv_m.hsaco --unbundle
```

## 2. Before / After ISA Gate Table (hard gfx906 rails)

Both final objects pass `vj_strict_gate.py --max-vgpr 40 --max-lds 12288` (no-audit and audit modes, `rc=0`):
```bash
$R=/srv/dev-bulk/vj-ds41-swarm/repo
python3 $R/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --gate-bin-dir $R/build-gpu \
  --kernarg-map $R/ops/kernels/vj_ds41_verify_macro.abi --src $R/ops/kernels/vj_ds41_verify_macro_router.hip \
  --src $R/ops/kernels/vj_ds41_verify_macro.hpp --src $R/ops/kernels/vj_ds41_verify_router_onepass.hip \
  hsaco/vj_ds41_verify_macro_router.hsaco
python3 $R/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --gate-bin-dir $R/build-gpu \
  --abi-header $R/ops/kernels/vj_ds41_verify_attn_abi.hpp --no-atomics \
  --src $R/ops/kernels/vj_ds41_verify_csa_attn_m.hiph --src $R/ops/kernels/vj_ds41_csa.hip \
  hsaco/vj_ds41_verify_csa_splitkv_m.hsaco
# plus --audit for each (logs/audit_*.txt)
```
All three kernels in each object: **0 B private scratch / 0 spills / 0 FLAT / 0 `s_bfe_i64`**, `.wavefront_size=64`, valid gfx906 ISA, kernarg ABI unchanged.

| Kernel (object entry) | VGPR | SGPR | LDS (B) | .text (B) | FLAT | MUL32 | BFE64 | Audit `INS` / `X4` / `VMWAIT` / `x4/wait` / `LDavg` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`vj_verify_macro_router` BASELINE** | 40 | 72 | **8484** | 16240 | 0 | 2 | 0 | 3489 / 4 / 20 / **0.20** / 5.2 | PASS |
| **`vj_verify_macro_router` W87** | 40 | 72 | **2340** | 16140 | 0 | 2 | 0 | 3498 / 10 / 25 / **0.40** / 5.5 | PASS(<=40 6-wave) |
| `vj_verify_macro_router_v2` (unchanged) | 36 | 62 | 1472 | 7460 | 0 | 3 | 0 | 1620 / 3 / 15 / 0.20 / 10.8 | PASS |
| `vj_verify_macro_hc_router6` (unchanged) | 40 | 80 | 10368 | 12396 | 0 | 2 | 0 | 2537 / 18 / 33 / 0.55 / 8.9 | PASS |
| **`vj_ds41_verify_csa_splitkv_m` BASELINE** | 40 | 50 | 10288 | 3716 | 0 | 0 | 0 | 825 / 2 / 8 / 0.25 / 3.3 | PASS |
| **`vj_ds41_verify_csa_splitkv_m` W87** | **39** | 50 | 10288 | 4148 | 0 | 0 | 0 | 937 / 2 / 8 / 0.25 / 3.3 | PASS(<=40 6-wave) |
| `vj_ds41_verify_rope_ring_long_m` (unchanged) | 30 | 33 | 0 | 6596 | 0 | 0 | 0 | 1213 / 1 / 7 / 0.14 / 8.0 | PASS |
| `vj_ds41_verify_csa_splitkv_reduce_m` (unchanged) | 20 | 68 | 20 | 3756 | 0 | 0 | 0 | 724 / 0 / 7 / 0.00 / 11.1 | PASS |
| **`vj_woa_w4_verify_v3` live build-gpu object (baseline)** | 36 (fresh HEAD rebuild: 32) | 59 | 0 | 3176 | 0 | 0 | 0 | 617 / 13 / 7 / 1.86 / 11.2 | PASS |
| `vj_woa_w4_verify_prep_v3` (unchanged) | 12 | 20 | 0 | 836 | 0 | 3 | 0 | 210 / 0 / 2 / 0.00 / 3.0 | PASS |
| WOA row-pair x-share experiment (**rejected, not shipped**) | 40 cap, 31 spills | — | 0 | 6636 | 0 | 0 | 0 | 1235 / — / 33 / 0.42 / 6.1 | FAIL (88 B private scratch -> spills) |

Notes:
- Macro-router object total `.text` is 36460 B across 3 kernels (per-kernel 16140 B `<= 16 KB`, object unchanged baseline 36460 B); CSA object total `.text` 14764 B (`<= 16 KB` per object and per kernel 4148 B).
- "Waves" rails: launch grids are **unchanged** (macro-router M=4: 68 WGs = 272 waves, M=6: 102 WGs = 408 waves; M=2 was already 136 waves in baseline and is left untouched because host sets `macro_grid_wgs`; CSA split-KV M=4: 22×4×4 = 352 WGs = 1408 waves, M=6: 528 WGs = 2112 waves). No kernel is below baseline waves and none is at the 40-waves/CU (<=24 VGPR) cliff; both stay at <=40 VGPR (6 WGs/CU).
- The `low_x4_per_wait` audit flags are pre-existing diagnostics (threshold 2.5, not a hard gate); the macro-router ratio doubled 0.20→0.40 (X4 static 4→10) and CSA is unchanged 0.25 because its global row loads are 8 B / 4 B per lane.

## 3. ISA / Roofline Diagnosis (all 3 kernels)

### 3.1 `vj_verify_macro_router` (v1, live macro-fuse path)
Live shape: E=136, dim=5120, BF16, logits_stride>=2E, gate_temp=0.875, cache_sigma path; M=2..6 (object also supports M=12). Host grid = `ceil(E/4) * ceil(M/2) * 256` work-items = 4 waves/WG.
- Baseline: 40 VGPR / 8484 B LDS / 16240 B text; **10 `s_barrier`s per WG** (2 per iteration × 5 iterations `nb=5`), 2 cooperative LDS stores + 8 `ds_read_b128` per wave per iter, 2 global X4 loads per lane per iter + 2 x-staging loads per thread; x-slice is staged once per WG into `xs[2][1024]` (8 KiB) and all 4 waves synchronize twice each iteration. Audit shows `INS 3489, VLD 14, X4 4, VMWAIT 20, x4/wait 0.20, LDavg 5.2` — short load-use distance with barrier-serialized global round trips.
- Why flat in M: weights are only `136*5120*2 = 1,392,640 B` (1.33 MiB)/layer; even re-read per token pair the traffic is 2.79 MB (M=4) / 4.18 MB (M=6) = HBM2 floor 3.3/5.0 us at 841 GB/s (unique weight floor 1.66 us). Grid occupancy is only **68 WGs = 1.13 WG/CU @ M=4** and **102 WGs = 1.70 WG/CU @ M=6** (capacity 6 WGs/CU at 40 VGPR), so all work fits in one latency-exposed occupancy wave. The runtime (~53 us) is set by the per-WG serial chain: 5 dependent HBM/L2 rounds + 10 whole-WG barriers, not bandwidth or FP throughput (2.8M FMA @ M=4 ≈ 0.4 us). Baseline produces ~4–28× above the HBM floor.
- W87 optimization (behind `VJ_W87_MACRO_STREAM`): removes the 8 KiB LDS `xs` staging entirely (LDS 8484→2340 B, only the 2 KiB schedule workspace remains), eliminates all 10 in-loop `__syncthreads`, and streams x directly from global/L1/L2 per wave (`x0/x1` are 20 KiB/token, 8 KiB per 2-slice iteration, fitting L1/L2; all three ranks' weight layouts fit the 8 MB L2). Each wave still owns one row and a token pair, with the identical per-lane BF16 unpack/FMA order (`c = lane+64*i` ascending, `dot4` element order) and identical 64-lane xor32..1 reduction. The loop is grouped 2 chunks at a time with **two-chunk weight prefetch** (keeps the 40 VGPR budget, 0 spills, text 16140 B < 16 KiB), doubling X4 MLP (`X4` 4→10, `x4/wait` 0.20→0.40) and hiding the first weight HBM round behind x/unpack. The unchanged tail (`activations`, `top6_halfwave`/`top6_wave`, `schedule`) receives bit-identical logits/sigma.
- Predicted saving: removing 10 barriers + 5 LDS staging passes + barrier-drained global waits from a latency-bound 53.1/53.9 us/call kernel is expected to cut 25–45% of its GPU execution: **≈0.53–0.96 ms at M=4 (2.126 ms baseline)** and **≈0.54–0.97 ms at M=6 (2.157 ms baseline)** over the 40 layer calls. Measure with `swap_one`; no grid/occupancy drop is introduced.

### 3.2 `vj_ds41_verify_csa_splitkv_m` (live split-KV verify partial)
Live shape: hidden=5120, heads=64 sharded 22/21/21 (`VJ_DS41_SHARD_ATTN_TP3`, rank0 lh=22), window=128, E4M3 window rows 528 B, E2M1/E4M3 compressed rows 288 B, wph=4, grid=(lh, 4, M). For the 40 backbone layers `compress_ratios = [0,0,18×2,20×1]`: at pos=454, per (head,m) row counts are 128 (ratio 0), 355 (ratio 2), 583 (ratio 1), total 18,306 rows per head across 40 layers; compressed rows are 72% of all row iterations.
- Baseline: 40 VGPR / 10,288 B LDS / 3,716 B .text; 4 waves/WG, each wave owns every 4th KV row, 64 lanes × 8 dims/lane. Online-softmax `visit` executes per row: 2 global loads (window 8 B/lane+dscale byte, or compressed 4 B/lane+dscale byte) → **9 `ds_read_b32` LUT reads** (1 scale + 8 E4M3/E2M1 decode) → **8 shift/and + 8 nibble extract ops** → 8 scale `v_mul` → 8 dot FMAs → 6-step wave64 xor sum (`ds_swizzle`/DPP/`ds_bpermute`, each with `lgkmcnt` wait) → 8 acc FMAs. Audit: `INS 825, VLD 8, X4 2, VMWAIT 8, x4/wait 0.25, LDavg 3.3`; hot-loop disasm has 143 (window) / 146 (compressed) static instructions and 14 `s_waitcnt` in the compressed loop, with 16 instructions just to extract 8 E2M1 nibble indices.
- Roofline: KV data per layer is only ~200 KB (fits the 8 MB L2; window ring 67 KB + compressed 131 KB), so HBM is not the bottleneck (~14 MB replicated L2 reads/call at M=4 ≈ 17 us HBM floor, but L2-resident). The kernel is **instruction-issue + LDS-wait bound**: ~40k row-wave iterations per layer call × ~120 wave instructions ≈ 4.8M wave instructions at M=4; at 60 CU×1.14 GHz wave64 issue (~68G wave-ins/s) this is ~64 us, matching the measured 63.7 us. M=6 has 1.5× WGs and slightly more rows (ratio 1.31 measured due to occupancy rounds); 352 WGs @M=4 fit one 6 WGs/CU occupancy wave, 528 @M=6 need 1.47 rounds.
- W87 optimization (behind `VJ_W87_CSA_OPT`):
  1. **E2M1 pair LUT** (`e2pair[256]` float2 = 2 KiB placed in existing unused `split_lds` space, no LDS increase): one `ds_read_b64` decodes two nibbles; compressed row becomes **4 × `ds_read_b64` instead of 8 × `ds_read_b32`**, and byte index extraction becomes **4 `v_lshlrev_b32_sdwa` instead of 16 lshr/and/lshl ops**. Scale uses a **pre-scaled `cmp_sc[256]` E4M3*256 LUT** (computed once at WG init), removing the per-row `v_mul` on the scale. Per-row compressed static loop drops 146→127 instructions, `ds_read` count 9→5, `s_waitcnt` 14→11, nibble-extract 16→4.
  2. **Window-row address closed form**: `verify_csa_window_va`'s per-row owner test `(t+1+m)&127 > m && < M` reduces exactly to `t+1+m < M` for window `t < 128` (the wrapped owner is always `<=m`); the new loop carries `off`/`uoff` byte offsets with a single wrap compare, saving ~6 instructions per window row (and eliminating 64-bit selects/mask per row). All window/compressed row byte sequences are proven identical by exhaustive oracle.
  3. Arithmetic order is untouched: same per-lane 8 `fmaf(qr[k],kv[k],dot)` chain, same `csa_ultra_sum64` 16/8/4/2/1/32 reduction, same exp/online-softmax branches and wave-merge `fmaf` tree; only row decode/indexing and address generation change. VGPR drops 40→39 (same 6 WGs/CU occupancy), LDS unchanged 10,288 B, 0 spills, text 4148 B (<16 KiB).
- Predicted saving: weighted 12% fewer hot-loop instructions (72% compressed rows × ~15% + 28% window rows × ~5%) and 4 fewer LDS waits per compressed row => expected **8–12% GPU reduction: ≈0.20–0.28 ms at M=4 (2.547 ms baseline) and ≈0.25–0.38 ms at M=6 (3.316 ms baseline)**.

### 3.3 `vj_woa_w4_verify_v3` (diagnosed; no variant shipped because it cannot fit <=40 VGPR without spills)
- Live shape: grouped wo_a W4×Q8, dg=4096 (nb=128 blocks), rows=1024, groups=3 on rank0 sharded TP3, M=2..6, grid_x=`ceil(rows/8)*256`, grid_y=groups; 4 waves/WG, each wave owns rows `(bx*8+wave)` and `+4`. Live build-gpu object: 36 VGPR / 0 LDS / 3176 B text / 617 instructions / 0 spills; fresh HEAD rebuild of the same source with the same hipcc flags is 32 VGPR (0 spill, same text/hashes differ only VGPR; live server.err loaded sha `7ba2d5…` = 36 VGPR). Audit baseline: `INS 617, VLD 20, X4 13, VMWAIT 7, x4/wait 1.86, LDmin 5, LDavg 11.2, MUL32 0`.
- Roofline / diagnosis: per call weights are `3 groups × 1024 rows × (2048 B codes + 256 B fp16 scales) = 7.08 MB`; HBM2 floor @841 GB/s = 8.4 us vs measured 38.9 us (M=4) / 52.6 us (M=6) = 4.6–6.3× floor. The gap is **redundant Q8 activation global reads**: each wave processes its 2 rows serially, reloading the 2 × `ld_b128` + scale/sum `ld_b32` Q8 block for every (row, token, block) — 8 rows/WG × 128 blocks × M tokens × 48 B ≈ 295 KB at M=6 per WG × 384 WGs ≈ **113 MB of L1/L2 activation reads per call**, on top of 7.08 MB weights. The 48 B `Q8Block` stride also makes each lane's 16 B `ld_b128` non-contiguous across lanes (stride 48 B), so each load only uses 16 B of a 32 B sector. We attempted the obvious row-pair x-sharing rewrite (load x block once per (b,t), dot both rows of the wave with two weight fetches) to halve x loads; at the required <=40 VGPR cap it compiled to **31 VGPR spills / 88 B private scratch** (needs >40 VGPR for two weight vectors + two `acc[6]` sets), matching the known `woa_v4` 52-VGPR / 1-WG/CU occupancy cliff dead end. Therefore no WOA variant is shipped; keep v3 as-is. A future lossless win would need a different grid/LDS staging design outside the hot-swap ABI/grid constraint.

## 4. Offline CPU Bit-Exact Oracle Proof

Both oracles are standalone C++20 programs in `oracle/`, compiled with `-O2 -ffp-contract=off` (explicit `std::fmaf` for every device FMA; raw IEEE bitwise `memcmp`, plus a negative control that must be detected):
```bash
g++ -std=c++20 -O2 -ffp-contract=off oracle/test_macro_router.cpp -o oracle/test_macro_router
g++ -std=c++20 -O2 -ffp-contract=off oracle/test_csa_splitkv.cpp  -o oracle/test_csa_splitkv
./oracle/test_macro_router && ./oracle/test_csa_splitkv
```
Results (`logs/oracle_macro_router.txt`, `logs/oracle_csa_splitkv.txt`, both exit 0):
- **`test_macro_router`**: models the baseline cooperative 256-thread x-staging + `xs[2][1024]` layout and `macro_slice` lane reads vs the optimized direct-x two-chunk-prefetch loop lane-for-lane, same grid/WG mapping, hiding/caching-sigma logic, `dot4` and 64-lane xor reduction. Every FP32 logit and cached `sqrtsoftplus` value is bit-identical across **M=2,3,4,5,6,12**, **E=136** (cache-sigma half-wave path) and **E=384**, dim=5120 plus small dims 256/24 (covering `c<n8`), 2 random seeds + tie pattern; negative control (swapped prefetched weight chunks) is detected for every case. Since the tail (`activations`, Top-6, `schedule`) is unchanged source and receives bit-identical logits/sigma, full-kernel ids/weights/scratch are bit-identical.
- **`test_csa_splitkv`**: models baseline Split=true `verify_csa_body` (9 `ds_read_b32` / 16 nibble-extract / `e4*256` scale / `verify_csa_window_va`) vs optimized (pair-LUT 4×b64 / 4 sdwa extracts / pre-scaled `cmp_sc` / incremental window `off`/`uoff`) lane-for-lane per 64-lane wave, same split boundaries, per-wave online softmax and merge tree. Compares all 512 partial acc floats + max + sum by raw IEEE bits across **M=2,3,4,5,6,12**, pos0=127/160/454/484/60/128, pad(ratio)=0/1/2, wph=2/4, lh=1/2, 2 seeds, and 3 ascending/padded selection shapes (identity, strided, sparse -1); negative control (swapped E2M1 nibble pair order) is detected for every case. Additionally exhaustively verifies the simplified window-row address walk against `verify_csa_window_va` for all M=2..12, pos=0..600, m<M, t=0..127 (PASS). Since the reduce kernel is unchanged and receives bit-identical partials, the final merged BF16/rope output is bit-identical.

## 5. Completion / Verification Status
- Both `.hsaco`s rebuilt deterministically from `lane.patch` sources (hash match between working clone build and `hsaco/`).
- `tools/vj_strict_gate.py --max-vgpr 40 ...` passes without `--audit` and with `--audit` for both final objects (`logs/gate_*.txt`, `logs/audit_*.txt`): VGPR 40/39, LDS 2340/10288, `.text` 16140/4148 B, 0 spill, 0 FLAT, 0 `s_bfe_i64`, wave64, no banned inline asm.
- `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check /srv/dev-bulk/vj-ds41-swarm/w87_ds_mri_walls/lane.patch` → OK.
- No GPU device, `/dev/kfd`, or `gpuq` was touched; live repo was not modified.
- Live speedups are offline-predicted only (see per-kernel predicted ms ranges); coordinator can A/B each object in 1 s via `swap_one` with the filenames above.
