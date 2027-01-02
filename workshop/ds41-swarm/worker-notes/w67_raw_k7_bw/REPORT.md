# Raw K7 — offline gfx906 candidate

`vj_ds41_raw_k7.hsaco` matches the repo ELF exports and AMDHSA argument layouts, including offset 0. The fused symbol is `vj_ds41_raw_down`, **not** `vj_ds41_k7_down`. Baseline SHA-256 `09ec061fe706d69711470915a2a042f691133eca61638e43924608fbe0e4cdce` differs from all three W59 objects; live promotion not verified.

| Entry | Args B | VGPR | LDS B | Code B | X4 / vmcnt(0) |
|---|---:|---:|---:|---:|---:|
| vj_ds41_raw_gu |112|40|7808|7720|23/5 = 4.60|
| vj_ds41_raw_down |256|39|13304|9608|54/32 = 1.69|
| vj_ds41_raw_down_compute |256|39|13296|6228|24/13 = 1.85|

Built on W59 lean. GU double-buffers five K stripes, with four `vmcnt(4)` waits per Q3/W4 path. At inter=768 down issues four weight X4s before the first full wait and two more for the third stripe, reusing Q8 halves across rows. Static ratios include activation staging (28 down X4 sites); both down entries still trigger the advisory 2.5 threshold. Total ELF `.text` 23,944 B, each function below 16 KiB. No measured speedup or bandwidth claim.

**Launch geometry:** `repo/core/vm_ds41_dispatch.cpp:2131` currently enforces V2 60×86 at 5120 rows. The kernel also accepts 59×88 using CTA-relative LDS indices. Launch 3 CTAs/tile, 512 threads each; do not change the descriptor independently of the grid. Last-arrival publication, FP16 wire reduction and HC post source retained.

`VJ_ALLOW_GPU=0 bash build.sh && VJ_ALLOW_GPU=0 python3 -B check.py` passed fast and strict gates, ABI comparison, zero scratch/spills/MUL32/BFE64/hazards. Privacy audit passed. `oracle.cpp` uses extracted baseline and candidate lane functions, emulated loads/SDOT4 and synthetic GU→down data: 634,624 bitwise FP32 checks, both tile mappings, FP16/HC model and corruption control passed. Not device execution, synchronization validation or model-token parity. Require live parity and timing before adoption. See `gate.json`, `check.log`, `SHA256SUMS` (hash bytes filename).
