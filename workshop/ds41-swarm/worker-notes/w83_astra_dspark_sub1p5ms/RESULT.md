# W83 Astra #1 — offline TP3 DSpark handoff

**Partial optimization; not a measured 1.5 ms result.** The 2.78 ms/sub baseline and component times are supplied live data. The four named components sum to 0.906 ms; retaining them leaves only 0.594 ms for everything else at the target. Removing one launch and optimizing Markov alone is unlikely to recover the required 1.28 ms. No GPU timing, zero-regression guarantee, warm AQL hit rate or live greedy hash was obtained offline.

## Patch and activation

`dspark_sub1p5ms.patch` is relative to the dirty df41fc7 snapshot, not HEAD. `git apply --check` passes against the source checkout. Build the patched host and gate tools; add `hsaco/vj_dspark_markov_conf.hsaco` to the complete green object set and regenerate its manifest (do not replace the full manifest with this single-entry SHA256SUMS). This changes the plan and kernel arguments, so start a fresh resident process, not a symbol-only hot swap. Opt in with `VJ_DS41_DSPARK_MARKOV_CONF=1` alongside DSpark Ultra V3. Unset it for control. DLoop and incompatible dimensions keep the old path.

Each rank-256 Markov step now runs one independent confidence WG before the numbered producer WGs in the grid. It reads the same token/table directly, emits the embedding, and computes the original FP32 strided FMA + 128..1 LDS tree. No cross-WG dependency or spin. Each bias wave loads two float pairs per lane into registers for reuse over its strided rows. The side WG is excluded from arrival accounting. The original BAR0 mailbox, timeout and epoch offset are shared; no new system fence. Binding constructs static 224-byte arguments once, retaining the existing proposal replay path. The coordinator must still check warm `reuse=1`, `template_builds=0`, packet scopes, TP status and output parity on silicon.

## Exact proposal breakdown (mock, per rank)

`VJ_DSPARK_AUDIT_SCHEDULE=1 test_ds41_dspark_e2e --ultra-v3` and `--shard-v3` with `tests/data/dspark_shortlist_32k.bin`, toggle 0/1. `ultra{0,1}.audit` and `shard{0,1}.audit` are the actual schedules. Prefixes of 49 and 52 packets respectively match; zero draft VM packets. These are different fixture shapes, not interchangeable timings.

| Packet family | M4 V3 before → after | M6 sharded before → after |
|---|---:|---:|
| lookup, head collapse, head norm, head Q8 | 4 → 4 | 4 → 4 |
| HC pre fused | 6 → 6 | 6 → 6 |
| QKV dense, QKV norm, QB+store, attention | 12 → 12 | 12 → 12 |
| WoA prep, WoA W4, OB quant | 9 → 9 | 9 → 9 |
| OB+HC post / separate OB tile | 3 → 3 | 3 → 3 |
| F32 prep, router, GU, down | 12 → 12 | 12 → 12 |
| HC post AR | 3 → 3 | 6 → 6 |
| Markov → Markov+confidence | 3 → 3 | 5 → 5 |
| standalone confidence batch | 1 → 0 | 1 → 0 |
| **Total** | **53 → 52** | **58 → 57** |

## ISA and parity

TheRock 7.12 `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none`. New object SHA-256 `09b30e4d1f1b8d10a370df17761f9d6bee9a79928c6a854604688cdd23daefb4`. `vj_strict_gate.py --max-vgpr 40 --max-lds 9600` with patched manifest tools, source scans and kernarg map: PASS. 23 VGPR, 57 SGPR, 5,168 B LDS, 7,572 B text, private/scratch and both spill counts 0, FLAT 0, BFE64 0, hidden block offset 224, audit DRAIN OK / HAZ 0. See `hsaco/gate.log`.

The existing V3 object rebuild compares byte-identical to `8f495c80…` (legacy aggregate text 47,420 B; not a new or changed binary). V2 source and object untouched, SHA `4784bce9b9d15747d5605d8e413b3d1431fd3dae28aa8e4c05034f37791f89fe`. The previous W81 WoA experiment expanded code 2,552→6,460 B, increased registers 36→37 and reduced occupancy 7→6, while retaining the activation-plane rereads. These are regression risks, not a proven explanation for the reported 0.256→0.617 ms.

`fresh_tests.log` contains CTest output. The V3 CPU emulator compares the fused token, bias, embedding and confidence bits to reference results across BF16, exact Q8 and FP32 with a strided partial group and a corrupted reference control. E2E is a host/mock test, not a live token oracle. Privacy audit passed working-tree scan only (history baseline unavailable in private snapshot).

## Resident sweep

Use the patched `vegajet bench` with your normal TP3 pack recipe, cascade enabled, dynamic depth enabled, MRI disabled, `--arena-gib 30.2 --serve-socket /path/to/bench.sock`. Stop offline builds before loading. The server requires 4–30.2 GiB for these evaluations. With the coordinator's exact prompt exported as `P_RAW`:

```sh
./run_pmin_sweep.py --serve-socket /path/to/bench.sock -n 64
```

The original socket did not accept thresholds or expose these metrics. The patch scopes `VEGAJET_DSPARK_P_MIN` and profiling to one serial eval, including confidence sampling at zero without enabling truncation. The client checks capability, threshold echo and effective schedule, reports total verify and DSpark ms plus ms/sub, and exits nonzero for different output hashes. It never loads or swaps objects. Tested against a synthetic Unix socket for all four values and the C++ protocol mock. No canonical P_RAW text was embedded or fabricated. Compare the hashes against an independent greedy control too.
