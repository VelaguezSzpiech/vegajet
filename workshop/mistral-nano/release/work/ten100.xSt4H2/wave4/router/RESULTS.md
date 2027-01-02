# Route lane 3 results

## Files delivered
- `route.hip` — compact router: exact top-10 pick + group, same `vj_m5n_pick`/`vj_m5n_group` signatures plus single-dispatch `vj_m5n_route`.
- `route_abi.hpp` — 64-byte `RouteArgs` host/device ABI.
- `route_abi.txt` — strict-gate kernarg map (`pick=64`, `group=40`, `route=64`).
- `INTEGRATION.md` — `ninth.cpp`/build integration and ordering notes.
- `test_route.cpp`, `test_inc/hip/hip_runtime.h` — offline CPU emulation harness for M=1/raw and active M=8..30/64, tie cases, and old two-launch path.
- `route4.gate`, `route8.gate`, `test4.log`, `test8.log` — captured gate and CPU proof outputs.

## Offline ISA gate (gfx906, max 48 VGPR)
Both `-DM5N_GROUP=4` and `-DM5N_GROUP=8` builds pass `vj_strict_gate.py --max-vgpr 48`:

| GROUP | kernel | VGPR | SGPR | LDS | Spill | Text | MUL32 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 4/8 | `vj_m5n_pick` | 29 | 34 | 0 | 0 | 2252 | 0 | PASS |
| 4/8 | `vj_m5n_group` | 16 | 20 | 4112 | 0 | 1264 | 0 | PASS |
| 4/8 | `vj_m5n_route` | 38 | 50 | 9248 | 0 | 3444 | 0 | PASS |

All kernel text < 24576, 0 `v_mul_lo_u32`, 0 flat ops, 0 scratch, wavefront 64, kernarg ABI exact (64/40/64). No GPU/KFD/gpuq/network/subagent was used; compilation was `hipcc --offload-arch=gfx906 --genco` from local files only.

## CPU proof
`test_route.cpp` runs the actual `route.hip` source through the SIMT fiber/emulation harness and compares against a host reference:

```
clang++ -O2 -std=c++17 -Itest_inc -DM5N_GROUP=8 test_route.cpp -o test_route8 && ./test_route8
clang++ -O2 -std=c++17 -Itest_inc -DM5N_GROUP=4 test_route.cpp -o test_route4 && ./test_route4
```
Outputs:
- `G=8: 107 checks, 0 failures`
- `G=4: 107 checks, 0 failures`

Coverage per GROUP:
- `vj_m5n_route` M = 1, 2, 8, 16, 17, 30, 64, plus every active M=8..30 on random logits/bias.
- Tie modes: all 512 keys exactly tied; 16-way top ties across/inside lanes and at the top-10 cutoff (ids 0..7, lane boundaries, 511); negative keys with exact duplicates; random logits with forced duplicate `(logit,bias)` pairs.
- `ids` and `w` compared bit-for-bit; `nitems` exact; `Item.expert/ntok/pad[0]` exact; `tokref` and token bytes validated as a bijection/permutation per expert (token slot order is scheduler-dependent in the original compact group too, because it used shared-memory `atomicAdd`).
- Standalone `vj_m5n_pick` and `vj_m5n_group` verified on M = 1, 8, 17, 30 (two-dispatch fallback path).

## Expected step effect
The hot path changes from two serial launches per layer (pick grid M + group grid 1) to one 1024-thread workgroup launch (grid 1), removing 28 kernel launches and the inter-kernel dependency wait over 28 layers. Pick keeps coalesced vector loads, replaces 10×(8 ballots + 4 shuffles/readlanes) with 10×(DPP max + 1 ballot + 2 readlane), and group runs from shared memory. GPU timing/gates remain to be run by the owner.
