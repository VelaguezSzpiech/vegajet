# W44D — DSpark Ultra V3 offline handoff

`VJ_DS41_DSPARK_ULTRA_V3=1` is opt-in. No GPU was accessed. The supplied 3.81 ms baseline and <1.5 ms goal were not measured here; live TP3 token parity, mailbox progress, and latency are still unverified.

## Implementation

- V3 batches the router F32 projection and routed/shared MoE gate-up and down. Draft attention shares KV decode across query pairs and folds in both RoPE tails. Q-B shares a packet with the independent KV stores; O-B folds in the attention HC-post epilogue. HC-pre keeps the existing batched implementation.
- A fused Markov step computes the embedding, bias and local winner, then uses the existing epoch-striped TP mailbox protocol. The last arriving workgroup reduces the partials; no local workgroup spins waiting for unscheduled work. An unsuccessful peer fold writes an invalid ID rather than leaving a stale proposal.
- The inherited single-launch WoA spun on producer workgroups without a scheduling guarantee. It was removed in favor of the existing two-packet V2 prep/GEMV path. DLoop keeps its existing attention/store ABI.
- V3 generation reads packed IDs/confidence in the same backend copy batch as all rank status blocks. The TP3 M4 mock binds **53 V3 proposal packets per rank vs 74 for V2**, with no draft VM packets. It checks full and 32K-striped heads, token/epoch wiring, and one batched proposal/status readback. The mock does not produce device logits.

## Offline evidence

- `MAKEFLAGS=-j2 cmake --build build_w44d -j2` built `vegajet`, `vj_bench_dspark_hotspots`, both Ultra CPU test executables, the host binding test executable and the gfx906 code objects. The hotspot benchmark was built, not executed or extended to benchmark V3.
- Seven targeted CTest cases passed: V2/V3 CPU and binding tests, DSpark E2E, DLoop and MRI mock. V3 CPU checks F32/BF16, MoE, dense W4A4, Q-B/KV bytes, attention/RoPE, O-B/HC-post and Markov across FP32/BF16/exact Q8, with deliberate Markov and KV corruption checks.
- The one new source-built object, `build_w44d/hsaco/vj_dspark_ultra_v3.hsaco`, passed strict gating with its kernarg map: **8 kernels, max 38 VGPR, max 9,192 B code per kernel**, max 9,600 B LDS, zero SGPR/VGPR spills, private scratch, LDS-direct dword loads or `s_bfe_i64`. The object contains 48,528 B total code across the eight entries. SHA-256: `1f52ce31913520ff217f76b3a9e65acb9d6f37a0f1785b2b730396ecd8985359`.
- Diagnostic `--audit` ran with zero load-use hazards; low x4/wait advisories remain. It flags one F32 terminal path at `0x4890`. The disassembly shows that its `s_cbranch_execz` skips the wait only with empty EXEC; the active store path goes through `s_waitcnt vmcnt(0) lgkmcnt(0)` before exit. The diagnostic report is not all green.
- Offline Tier 0 passed on 208 objects with zero ISA findings. `tools/privacy_audit.sh` and `git diff --cached --check` passed.

Evidence under `build_w44d/`: `w44d-build-final.log`, `w44d-ctest.log`, `w44d-strict.log`, `w44d-audit.log`, `w44d-f32-drain.isa`, `w44d-hsaco.sha256`, and `w44d-judge.log`.

## Coordinator check

Keep V3 off until a queued same-recipe TP3 comparison against V2 matches proposal IDs, accepted prefixes and final greedy IDs with zero kernel status or timeouts. Use MRI separately to attribute packets, then disable it and use the normal proposal wall interval to judge the <1.5 ms goal. The packet-count reduction alone does not establish a speedup.
