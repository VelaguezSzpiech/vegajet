# W64 SOL dual — offline gfx906 handoff

Both candidates start from W59 `tile_pair.hip`, not the different older repository kernel. No GPU execution, timing, occupancy measurement, end-to-end token comparison or repo modifications. `VJ_ALLOW_GPU=0` throughout.

| artifact | launch (groups × threads) | mix / Q / KV | VGPR / SGPR | LDS B | scratch / MUL32 / BFE64 / flat | .text B |
|---|---:|---:|---:|---:|---:|---:|
| `vj_ds41_sol_dual.hsaco` | 104 × 512 | 48 / 40 / 16 | 38 / 88 | 20720 | 0 / 0 / 0 / 0 | 8656 |
| `vj_ds41_sol_dual_256.hsaco` | 136 × 256 | 24 / 80 / 32 | 40 / 86 | 20720 | 0 / 0 / 0 / 0 | 8100 |

## Why the apparent bandwidth is low

The quoted 6,553,600 B counts packed weights and HC FP32 but omits 1792 × 160 × 2 = 573,440 B of W4 scales. The resulting 7,127,040 B is ~225 GB/s at 31.7 µs, ~9.94 µs at 716.8 GB/s assuming all fetched from HBM at peak. This is a streaming estimate, not the kernel's measured bus traffic or a guaranteed runtime floor.

W59 requests another 4,587,520 B of H for private projection collapse, 1,146,880 B of gamma when present and 1,966,080 B of H for mix. These can hit cache but still consume issue slots. Projection cannot stream weights until its private activation is ready. Both sides have last-arrival RMS tails; mix has a last-arrival softmax plus 39 dependent normalizations. Thus 31.7 µs cannot be assigned solely to HBM or idle lanes without measurements. Reaching the proposed saving would require ~10.45–16.7 µs/call.

## Designs and risks

- **A: try first**, original symbol, object filename, 160-byte by-value ABI and launch. All 512 threads stream one scalar component each, coalesced, five stripes unrolled; 128 threads fold the original float4s after one LDS exchange. Mix reuses projection storage. W59 paired projection unchanged. Scalar loads and the extra mix barrier may offset increased active lanes.
- **B: separate host experiment only.** All 256 mix threads run the original vector chains, one row/WG. Projections own 16 rows (two per half-wave, stride 8); 256 lanes accumulate the five original squared terms while writing raw vectors. Each reads its own first two vectors before the partials barrier frees the overlapping packed storage. Two collapse barriers instead of three. An empty register constraint prevents low-bit address hoisting and spills. The compiler maximum `__launch_bounds__(512,6)` is intentional for scheduling; actual block size **must be 256**. LDS allows three groups per CU. 136/60 = 2.27 groups/CU on average, not proof of saturation. Projection wave count is unchanged (448); B doubles private collapse work and H requests to 9,175,040 B. It may lose despite better distribution.
- Both use immediate DS swizzles for ordered Sinkhorn sums, preserving the original division and addition order. The high 16 lanes duplicate the low matrix. No cross-WG spin barrier: a lone Q8 publisher with waiting consumers lacks a forward-progress guarantee here. A real single-collapse design needs separate dispatch ordering or another proven handoff. No claim of optimal grid or speedup.

## Host binding

`vm_engine.cpp.diff` changes exactly three lines at the standalone binder; `git apply --check` passed. For B stage the `_256.hsaco` **under the original loader filename** `vj_ds41_sol_dual.hsaco` in a separate patched deployment. Both export `vj_ds41_sol_dual`. Do not mix host/kernel versions. The existing dual-chain pattern requires 512 threads and will not select B. Ensure the standalone dispatch is actually used when comparing A. Workitem count for B is 34,816, not 136.

```diff
-                g.grid_a = g.rows_a / vjsol::kDualRows;
-                g.grid_b = g.rows_b / vjsol::kDualRows;
+                g.grid_a = g.rows_a / 16;
+                g.grid_b = g.rows_b / 16;
-                dsp->wg_x = vjsol::kDualThreads; dsp->grid_x = vjsol::kDualGrid * dsp->wg_x;
+                dsp->wg_x = 256; dsp->grid_x = (24 + g.grid_a + g.grid_b) * dsp->wg_x;
```

## Evidence and limits

`bash build.sh vj_ds41_sol_dual vj_ds41_sol_dual_256` runs the requested `fast_lab/compile_hsaco.sh ... --max-vgpr 40` per source. Both strict PASS, no spills, drain OK, zero hazards. Nonblocking audit flags low x4/wait (A 0.58, B 0.79). ELF offset 0, size/segment 160, alignment 16, wave64, no hidden block-count entry. See matching `.log`, `.isa`, `SHA256SUMS`, `privacy.log` (repo audit PASS). Rejected experiments are not deployment candidates; see `rejected*.log` and `DIAGNOSIS.md`.

`VJ_ALLOW_GPU=0 TMPDIR=$PWD python3 check.py` uses W59's offline checker template and repository CPU headers. Zero mismatches: each candidate's extracted paired projection loop vs `tb_row_lane` for 229,376 pre-reduction lanes (four patterns), packed activation and compensation checks. `oracle.cpp` models the schedules on eight full-shape inputs including zero, constant, random and absorbed/nonabsorbed gamma; compares mix partials, raw collapse, inverse, pre/post, 20-sweep comb, Q8 and scales bitwise, cross-checking outputs with `vjhcv2::cpu::run`. One-bit corruption controls detected. Final RMS block ownership checked for 1280 and 512; unchanged final RMS device arithmetic not executed. This is 100% parity on the tested CPU cases, not a proof of GPU FP contraction, synchronization or full-model token parity. Verify those and benchmark before promotion.
