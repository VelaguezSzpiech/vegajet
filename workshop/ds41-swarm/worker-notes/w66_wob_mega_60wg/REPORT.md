# WO-B Mega 59 — offline gfx906

**Integration:** Copy `vj_ds41_raw_wob_mega_59.hip` into `ops/kernels/` and apply `kernel.diff`, `vm_engine.cpp.diff`, and `registration.diff` at the target checkout root. All three passed `git apply --check`. The five sibling kernel sources here are the patched include files for the offline build, not additional patches. `VJ_DS41_RAW_WOB_MEGA_59=1` opts into fused scalar TP3, including overlap, ahead of T64/160. Default off. The host diff includes lowering and dispatch validation: `tile_rows=88` drives preflight `bar0_tiles=ceil(5120/88)=59`, grid 59×512, unchanged 368-byte explicit ABI.

**Wire:** K7 clamps `r_end` and sends valid pairs only. WO-B sends 11 contiguous 16-byte vectors per peer even for tile 58. Tiles 0–57 keep the 5,120-half pitch. Tile 58 uses byte `61440 + 176*(3*(epoch&1)+rank)` so its 16 values and 72 zeros cannot overwrite another rank/bank. Host checks each RX for ≥62,496 B. Flags remain `rank*1024 + (tile&63)*16` in u32s. Existing drain/barrier, leader system fence and publish, bounded coherent acquire, and H barrier remain. No projection counters. After H, WGs 0–23 mix, 24–57 route, 58 exits.

**Evidence:** `gate.json` and `strict.log`: PASS, 35 VGPR, 56 SGPR, 8,360 B LDS, 15,536 B text; zero scratch, spills, MUL32, BFE64 and hazards. Hidden args start at 368. Nonblocking advisory: x4/wait 0.387. `host_test.cpp` passed default/opt-in, prefill exclusion, pack/epoch and tile count; engine syntax check and source-repo privacy audit passed.

`oracle.cpp` replays baseline 40×128 and 59×88 with shared CPU math, randomized inputs and both banks (3072/4096/3072 and 3072/2048/3072). Bit-exact projection, FP16, H/collapse, mix/Sinkhorn-20, RMS, 136 logits and Top-6 IDs/weights including ties. Row 5119 corruption rejected on both banks. Rebuild here:

```sh
export VJ_ALLOW_GPU=0
g++ -O2 -std=c++20 -ffp-contract=off -I../repo -I../repo/ops/kernels -I../repo/include oracle.cpp -o oracle && ./oracle
```

No GPU run. CPU replay does not establish PCIe ordering, actual CU occupancy, token parity or speedup.
