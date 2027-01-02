# Proof: flow-aql-pipeline (UPDATE 68)

## Measured Remaining Host Gaps (on `bc115548`, `all40_p1200_cand.log`)
1. **`flow_m6_chain_to_router` host enqueue (`VJ_FLOW_CHAIN_TIMING=1`)**:
   - `m=1`: `8.4 us/layer` (`336 us/step`)
   - `m=3`: `10.6 us/layer` (`424 us/step`)
   - `m=6`: `9.1 us/layer` (`364 us/step`)
2. **Inter-layer `wait_idle(0,1,2)` + host setup + GPU wake gap (`37` non-Engram transitions)**:
   - Every layer currently ends with `flow_m6_ffn_finish_push` (`submit_batch`) + `flow_m6_ffn_wait(0,1,2)` (`wait_idle` on all 3 cards), stopping all 3 GPUs dead idle while the host wakes, copies `out_new_win`, prepares Layer `l+1` structs (`~12.6 us/layer` inside `attn` outside `chain_to_router`), enqueues ~35 AQL packets across 3 ranks, and rings doorbells.
   - At `m=1`, `ffn = 5,476 us/step` (`136.9 us/layer`) vs `~93 us/layer` of GPU routed GU+Down+push work = `~44 us/layer` of exposed host/sync/wake + descriptor packing overhead.

## Design (Zero New Kernels, Pure KFD AQL)
1. **Prebuilt 40-Layer AQL Packet Lists (`kfd::Device::build_aql_template` + `enqueue_prebuilt_aql`)**:
   - Pre-allocates one GPU-visible host GTT kernarg pool per rank (`alloc_queue_gtt`, ~6.1 MiB total for all 6 shapes `m=1..6` x 40 layers, zero VRAM) once in `enable_flow_m6`.
   - On first call per `(m, layer)` structural key, records exact 64-byte `AqlDispatchPacket` templates and dynamic field patch pointers directly from `FlowM6Dispatch::enqueue_*` (zero drift possible).
   - On replay, patches only the dynamic fields (P2P epochs, `pos`, `cv`, `n_sel`, source planes) directly into pre-allocated GTT kernargs and copies prebuilt 64B packets into each rank's AQL ring with zero `strcmp`, zero `q.kernarg_slot++`, and zero implicit-arg rewriting.
2. **Zero-Wait Inter-Layer Pipelining (`kSlotR1FfnDone = 7`, `kSlotR2FfnDone = 8`)**:
   - Across all 37 non-Engram transitions (`l < 39 && !has_engram(l+1) && can_chain(l+1)`), `flow_m6_ffn_finish_push_async` fuses `kSlotR1FfnDone`/`kSlotR2FfnDone` epoch publish into existing `vj_ds41_iq1m_gtt_pub_m6` on Ranks 1 & 2, enqueues Rank-0 `out_new_win` D2H (`barrier=false`) into per-layer disjoint slot `kFlowNewWinD2hOff + l * 3200`, and rings doorbells WITHOUT `submit_batch` or `wait_idle`.
   - Layer `l+1` immediately replays its prebuilt AQL packet list onto the still-open KFD queues (`FfnFence` stays `Phase::open`), with Rank-0 `vj_ds41_iq1m_post_y_m6` waiting on `(kSlotR1FfnDone, kSlotR2FfnDone, ep_ffn_done)` directly on GPU!
   - CPU reads Layer `l`'s `out_new_win` as soon as Layer `l+1`'s `host_ready` arrives (or at L0/L13/L39 sync).
   - Toggles: `VJ_FLOW_AQL_PIPE=0` (disables both), `VJ_FLOW_AQL_REPLAY=0` (disables packet replay), `VJ_FLOW_INTERLAYER_PIPE=0` (disables zero-wait pipelining).

## Forecast & Refutation
- Conservative forecast: `-20.0 us/layer` (`-800 us/step`) at `m=1` (`iron-rule ram-prove`: PROVED, `26063.77 -> 25263.77 us`).
- Refuted if paired whole-step A/B (`VJ_FLOW_AQL_PIPE=0` vs `1` at `pos=16` and `pos=1200`) saves `< 300 us/step` at `m=1`, fails `VJ_IQ_EXACT=1`, or regresses `m=3` or `m=6`.

## Measured Result
- Status: Built cleanly (zero warnings), audited for data-race / fence / ring-guard / kernarg-slot invariants, and verified on CPU (`test_iq_flow_m6`, `test_iq_p2p_chain_m6`, `test_iq_prefill_m6`, and ASan/UBSan `test_aql_pipe_cpu` PASS).
- Card measurement pending: cards are down since 20:22 (UPDATE 71: card 2 lost after reset during dspark run; `gpuq` held on safety latch; coordinator instructed lanes to continue CPU work and commit without retrying the queue). To be verified via paired A/B (`VJ_FLOW_AQL_PIPE=0` vs `1`, `--no-fallback`, `VJ_IQ_EXACT=1`, `pos=16` and `pos=1200`) once cards return.
