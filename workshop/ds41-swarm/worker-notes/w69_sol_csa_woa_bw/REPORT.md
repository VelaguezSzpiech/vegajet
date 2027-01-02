# W69 — SOL-CSA + WoA occupancy & HBM2 streaming optimization (offline gfx906)

**Status: all hard gates PASS; CPU parity bit-exact; zero repo edits; no GPU/device/gpuq access.**
Deliverables in this directory:

| File | Purpose |
|---|---|
| `vj_ds41_sol_csa.hsaco` | Drop-in gfx906 code object exporting `vj_ds41_sol_csa` + `vj_ds41_sol_csa_woa` |
| `vj_ds41_sol_csa.hip`, `vj_ds41_raw_strip.hip`, `vj_ds41_sol_csa_woa.hip` | Modified sources (copies of staged `work/kernels/`, repo untouched) |
| `parity_cpu.cpp` | CPU bit-exact parity model (SOL CSA baseline-vs-candidate + baseline 4-row WoA vs paired 8-row WoA) |
| `build.sh`, `verify_abi.py` | Reproducible build, strict-gate audit, ABI check |
| `gate.log`, `audit.log`, `abi_check.log`, `parity.log`, `raw_strip_standalone.log` | Fresh evidence from this directory |

## Before / after (repo baseline vs staged candidate)

| Kernel | VGPR | SGPR | LDS (B) | .text (B) | scratch/spills | FLAT / MUL32 / BFE64 | Resident WGs/CU (gfx906 64 KiB LDS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vj_ds41_sol_csa` | 38 → 38 | 56 → 55 | 10,360 → **10,360** | 5,568 → 5,624 | 0 / 0 → 0 / 0 | 0 / 0 / 0 | 6 → 6 |
| `vj_ds41_sol_csa_woa` | 38 → 38 | 73 → 72 | **15,484 → 10,360** | 9,452 → 10,080 | 0 / 0 → 0 / 0 | 0 / 0 / 0 | **4 → 6 (+50%)** |

`vj_ds41_sol_csa_woa` LDS is now **10,360 B ≤ 10,880 B** (union overlay), giving
`floor(65536 / 10360) = 6` WGs/CU = **24 waves/CU** at `≤40 VGPR`, up from 4 WGs/CU
(16 waves/CU). Wave64, both exported symbols, and the exact AMDHSA explicit/hidden
argument layouts (`128 B` / `176 B`, segments `384 B` / `432 B`) are unchanged
(`verify_abi.py` PASS).

### What changed

1. **LDS union / reuse (`vj_ds41_sol_csa.hip`, `vj_ds41_raw_strip.hip`, `vj_ds41_sol_csa_woa.hip`)**
   - Packed sol_head's arrays into `SolCsaShared` (`static_assert == 10,360 B`).
   - Packed stage8's images into `WoaTileShared` (`5,120 B`).
   - The fused entry uses `union CsaWoaShared { SolCsaShared sol; struct { WoaTileShared tile; unsigned ticket; } wo; }`
     (`static_assert == 10,360 B`): sol_head and the WoA phase never run simultaneously
     in one WG. The ticket word lives at offset 5,120 inside the sol-only tail of the
     union, so it remains disjoint from `q/scale/sum` during the loop.
   - Verified with a compiler-built 38-VGPR no-spill build (an initial paired-row
     variant spilled one 8 B scratch slot after LICM hoisted a tid-derived constant out
     of the loop; `woa_tile_sh<true, true>` now uses the same `asm("" : "+v"(tid))`
     rematerialization as the baseline `!Pair` path, eliminating the spill).

2. **WoA streaming path: paired 8-row tiles (`vj_ds41_raw_strip.hip`, `vj_ds41_sol_csa_woa.hip`)**
   - The fused entry now calls `woa_tile_sh<true, true>` (the optimized paired-row path
     replacing the 4-row `woa_tile<false>` call). Each wave owns **2 rows** and each lane
     issues **4 `buffer_load_dwordx4` weight loads + 4 `buffer_load_ushort` scale loads**
     before consuming them, sharing the staged Q8/scale/sum LDS image across the row pair.
   - Ticket accounting updated to paired 8-row tiles: **128 tickets per queue** instead
     of 256 (`tile = queue*128 + tk`, `row0 = tile*8`, `args.x += 8192*(tile>>7)`).
     Both non-alias (`queue=g, span=1`) and alias (`queue=0, span=groups`) maps cover
     every row of a 1024-row group exactly once (covered by `parity_cpu.cpp`).
   - Per 1024-row group: tiles 256 → 128, stage8 quantisation invocations 256 → 128
     (halved activation cached loads/quantisation work), ticket-loop atomic claims halved,
     per-tile loop barriers 3 → 2 (next ticket is written before the single end-of-iteration
     barrier, which both retires the previous tile's LDS reads before the next stage8 write
     and publishes the new ticket). Static `s_barrier` count 11 → 10.
   - Arithmetic order per output row is unchanged: block order `lane`, `lane+64`,
     `tb_w4_xor_dot_corr`, `fmaf(float(d), tb_f16(scale16)*scale[k], r)`, then
     `tb_half_sum(r + shfl_xor(r,32,64))` and the same lane-0 store.

3. **Required compatibility preserved**
   - 24/16/24 head sharding (groups 3/2/3) and general `lh in [16..24]` validation retained;
     `heads==64`, `grid = 4*lh + 512*groups`, head0 mod-8/tail-pad checks unchanged.
   - `sol_head` keeps the `cv <= a.n_sel` fix (`idx = (cv <= a.n_sel) ? int(t-128) : sel[t-128]`),
     `cv > 512` rejection, all four-plane online-softmax arithmetic, sink, inverse RoPE,
     BF16 rounding, and fused/standalone edge-clear schedules.

## x4 / wait metrics

| Metric | Baseline | Candidate | Note |
|---|---:|---:|---|
| `vj_ds41_sol_csa_woa` whole-kernel strict audit `X4 / vmcnt(0)` | 6 / 21 = **0.29** | 8 / 21 = **0.38** | Advisory diagnostic only; includes inlined `sol_head` global/atomic/fence waits. `--audit` reports `low_x4_per_wait` flag for both, with **DRAIN OK, HAZ 0**; strict gate (non-audit) PASS. |
| WoA weight-stream block (weight X4s per inner `vmcnt(0)`) | 2 / 1 = **2.00** | **4 / 1 = 4.00** | Candidate issues 4 weight b128 + 4 ushort scales before `sched_barrier`; meets **≥2.0** target with 2× batching. |
| stage8 cached b128 block | 2 / 1 = 2.00 | 2 / 1 = 2.00 | Same 2×128-bit cached load batching, now amortized over 8 rows instead of 4. |
| Whole-kernel load-use distance (`LDmin` / `LDavg`) | 4 / 17.5 | 4 / **35.4** | `--audit` shows ~2× average load-use distance. |
| `raw_strip` standalone `vj_ds41_raw_woa` whole-kernel `X4/vmcnt(0)` | 6 / 3 = 2.00 | 6 / 3 = 2.00 | Standalone object still builds/gates (Wrapper `woa_tile<true>`, `5120 B` LDS, 34 VGPR). |
| Integer MUL32 (`v_mul_lo_u32`) | 0 | 0 | Address math uses shifts/OR; no `v_mul_lo_u32` or `v_mul_u32_u24` needed/emitted. |
| Static `s_barrier` / `global_atomic_add` | 11 / 5 | 10 / 5 | Dynamic tile-loop barriers and ticket claims are reduced (128 vs 256 tiles, 2 vs 3 barriers/tile). |

## Hard gate evidence (fresh this turn)

```text
# Build + unbundle (exact requested toolchain/flags; staged source path so repo stays read-only)
/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none \
  -I /srv/dev-bulk/vj-ds41-swarm/repo -o work/final/vj_ds41_sol_csa.bundle \
  work/kernels/vj_ds41_sol_csa.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input=work/final/vj_ds41_sol_csa.bundle --output=vj_ds41_sol_csa.hsaco --unbundle

python3 repo/tools/vj_strict_gate.py --max-vgpr 40 \
  --gate-bin-dir repo/build-gpu vj_ds41_sol_csa.hsaco
# -> OK kernels=2, vj_ds41_sol_csa 38 VGPR/10360 LDS/5624 text  PASS(<=40 6-wave)
#              vj_ds41_sol_csa_woa 38 VGPR/10360 LDS/10080 text PASS(<=40 6-wave)
#    scratch=0, FLAT=0, MUL32=0, BFE64=0, spills=0, lds_dword=0, wave64
```

- `--audit`: both kernels `DRAIN OK`, `HAZ 0`, zero `v_mul_lo_u32`; only the advisory
  `low_x4_per_wait` flag remains (table above; `vj_ds41_sol_csa` unchanged 0.22).
- `verify_abi.py`: PASS — exact symbol set `{vj_ds41_sol_csa, vj_ds41_sol_csa_woa}`,
  exact kernarg segment sizes and every explicit/hidden arg offset/size/value_kind,
  wave64, zero scratch/spills, `VGPR<=40`, woa `LDS<=10880`.
- Modified `vj_ds41_raw_strip.hip` also compiles/bundles standalone
  (`vj_ds41_raw_woa` 34 VGPR/5120 LDS, `vj_ds41_raw_wob` 30 VGPR/2560 LDS) and PASSes.

## CPU parity proof

`parity_cpu.cpp` (compiled with `g++ -std=c++20 -O2 -ffp-contract=off -I work/kernels`) models
the source schedules and FP operation order and compares baseline vs candidate bitwise:

- **SOL CSA (`sol_head`):** 9 configs × all local heads = **192 local heads / 98,304 packed
  BF16 output words** bit-exact: 24/16/24 shards (`h0/lh` = 0/24, 24/16, 40/24 → groups 3/2/3),
  22/21/21 edge-clear schedules, fused and standalone paths, `pos` 25..512, window+compressed
  selections with invalid/negative holes, `cv <= n_sel` branch (with deliberately bogus `sel[]`
  ignored), sink/RoPE/BF16, and a one-bit corruption negative control detected. The candidate
  model stores through `SolShared` layout and re-reads after zeroing the union to exercise the
  shared-overlay boundary.
- **WoA:** groups=2 (**2,048 rows**) and groups=3 (**3,072 rows**) full 1024-row/group shapes,
  all lanes and all 128 blocks per row, FP32 outputs bit-exact (`memcmp` == 0) between baseline
  4-row/256-ticket `woa_tile<false>` and candidate paired 8-row/128-ticket `woa_tile_sh<true>`
  with exact stage8 max/xor1/xor2, Q8 pack/sum, W4 XOR dot, ordered FMA, and `xor32→16→8→4→2→1`
  reduction. Both alias and non-alias ticket-to-row maps are checked to cover every row exactly
  once; one-bit negative control detected.
- Fresh `parity.log` ends: `PASS parity_cpu: bit-exact SOL CSA ... and paired 8-row WoA vs
  baseline 4-row WoA; negative controls detected`.

Limitations: this is offline CPU schedule parity plus ELF/ISA gates; silicon timing, actual
HBM bandwidth, and GPU instruction execution (including hardware `__expf`) were not measured
here. The unchanged arithmetic sequences and identical exported ABI are the basis for drop-in
use; validate on GPU with `vj_ds41_sol_csa.hsaco` against the baseline before timing claims.
