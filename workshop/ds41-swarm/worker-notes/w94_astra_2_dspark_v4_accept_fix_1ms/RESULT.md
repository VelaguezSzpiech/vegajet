# DSpark V4 — partial offline result against e87223d

**Not an acceptance fix claim.** I did not reproduce the 0.91 → 0.57 mean_accept regression offline or identify its exact numerical cause. Full 40L token parity, ≤1.2 ms and ≤28 packets are **not established**. Keep V4 opt-in. No GPU execution, no full CMake build.

## Candidate patch

`lane.patch` applies cleanly with `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/lane.patch"`. Apply the host and kernels together: the grid contract for the two optimized cases changes; do **not** pair the new host with old HSACOs. Nine unbundled gfx906 objects in `hsaco/`, hashes in `SHA256SUMS`. No new kernel symbol; all nine are already in `ops/kernels/hsaco_gates.txt`.

The exact *scheduling* difference found was that V4 broke V3's shared projections into one weight walk per token. This is redundant work, not evidence that the scores changed. The patch restores the V3 five-row `dense_staged_w32<5>` producer for paired Q8Halfwave and the actual `vj_dspark_f32_v3_batch` producer and its grid for routing, keeping the final-arrival fusion. Legacy non-V3 F32 stays separate. It also requires a private staged WO-A input before fusing quant: the mock shows V3 `opack_0` and `oaq_0` reuse the same address. Normal V4 already stages privately; skipping attention now skips that dependent fusion too.

`mock.log` vs `mock-opt.log`, rank 0, five queries, each of layers 40–42:

| Stage | Original V4 WG grid | Patched WG grid |
|---|---:|---:|
| QKV | 224 × 5 | 224 × 1 |
| Router incl. quant | 148 × 5 | 228 × 1 |

These six dispatches go from 5,580 to 1,356 WGs (4,224 fewer); the GEMV arithmetic is still required. This is not a timing prediction. `v3.log` and `e2e.log` show **54 → 40 dispatches/rank** and the same five synthetic head IDs/confidence bits. The mock injects scores, not checkpoint inference.

## Numerical scope and evidence

* `cpu.log` (exit 0): existing `test_ds41_dspark_ultra_v3_cpu` on e87223d. Includes V3/V4 packed attention, WO-A codes/metadata, in-place OB and GU/down comparisons, plus V3 block store and Markov reference checks.
* `tests/test_ds41_dspark_v4_replay.cpp`: new differential CPU slice. `replay.log` (exit 0): 16/16 positions 64–79 identical packed bytes, A4 codes/scale/sum, Markov bias and token IDs. Real emulated V3 attention + V2 prep vs fused V4, V2 WO-A + V3 quant vs V4 WO-A, then a small synthetic readout into the shared V3 Markov kernel, with independent previous winners. Prose byte anchors, seeded synthetic tensors, one local head/query, five block rows. `negative.log` (exit 1): perturb V4 position by one, fail on packed bytes at step 0. This test passes on the original code too. It is not a full model, QKV/router/lookup/head device test or a test of cross-CU memory visibility.
* Source comparison: both attention paths use `pos+1+t`, tail dimensions 448–511, identical signs, window slots 0 through min(pos,127), then 528-byte block rows. Both use the 128/64/32/.../1 dot tree. V4 does not replace the QB block store or the Markov bias/argmax kernel. No evidence to change RoPE, KV addressing or tie handling.
* CPU replay from patched checkout: `clang++ -std=c++17 -O2 -ffp-contract=off -pthread -I. tests/test_ds41_dspark_v4_replay.cpp -o replay && ./replay`; `./replay corrupt` should fail. Host mock used a fresh clang++ build of `core/vm_engine.cpp` and the test, linked with local copies of existing support archives, `VEGAJET_PREFIX_CACHE=0 VJ_DS41_DSPARK_MARKOV_CONF=1 VJ_DS41_DSPARK_V4=1 VJ_DSPARK_AUDIT_SCHEDULE=1 ./e2e --full-v3 src/tests/data/dspark_shortlist_32k.bin` and V4=0. `privacy.log`: working-tree audit passed, history unavailable in the isolated export.
* `build.sh` uses TheRock 7.12 `hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm`, compile lock and unbundler. `gate.log`: all 9 passed repository `vj_strict_gate.py --max-vgpr 40` with kernarg maps, ISA scanner and manifest gate. Max 39 VGPR, 8,960 B LDS, 11,548 B whole ELF .text including local helper, zero spills/scratch/FLAT/BFE64. Independent readelf/objdump checks passed.

## How to isolate the live failure

With V4 enabled, `VJ_DS41_DSPARK_V4_SKIP` is a comma-separated bind-time skip list; use a fresh bind for each trial. `probe.log` verified these mock counts:

| Skip | Packets | Purpose |
|---|---:|---|
| `gu,down,ob` | 40 | revert three schedule-only replacements at unchanged packet count |
| `lookup,head` | 42 | isolate residual/normalization boundaries |
| `qkv,router` | 46 | restore separate producers and remove both final-arrival joins |
| `attention` | 46 | restore V3 attention, prep, WO-A and quant |
| `woa` | 43 | keep packed V4 attention, separate WO-A and quant |
| `lookup,qkv,attention,woa,ob,router,gu,down,head` | 54 | same 54 kernel symbols in order as V3 |

See `DIAGNOSIS.md` for the first differing activation trace needed. For further fusion, the 40 packets are 3 × 11 layer packets plus head collapse/norm, base and five dependent Markov steps. Getting to 28 with this tail requires four more joins per layer. QB/store→attention, attention→WO-A, WO-A→OB and GU→down all require outputs from multiple producer WGs. A naive same-grid wait can deadlock; moving all consumers to the last WG discards parallelism. HC-post/AR also has a TP epoch boundary. No additional join demonstrated both parity and resource safety, so none was shipped.
