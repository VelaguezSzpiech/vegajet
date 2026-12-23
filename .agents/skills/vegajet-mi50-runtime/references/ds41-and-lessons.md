---
name: vegajet-ds41-and-lessons
description: DS4.1 on MI50 — proven kernel choices, model invariants, GPU FITQ packing across leases, Engram and prefix-cache correctness.
---

# DS4.1 on 3× MI50

## Model and routing
- Use `encoding/encoding.py`, not the generic Jinja template. Preserve `silu(min(g,L))`, DSpark plain RoPE θ=10000, and FP32 score bitcasts in `__builtin_amdgcn_readlane`.
- mHC: sigmoid+eps pre, 2×sigmoid post, row-softmax+eps combine, 20 Sinkhorn iterations. KV handoffs [2,8,14,20] read L4. Reject `nextn_predict_layers` truncation.
- Shard FP8 `wo_a` and `wq_b` across TP3. Keep `wq_a`, `wkv` and L14 Engram `wkv` FP8. Reduce the full three-way head via 8-byte tropical argmax, never rank 0 alone.
- Recipe D is a control, not the only valid layout. Read each layer’s actual expert IDs and count. Slice router and bias together; reject duplicate, absent or out-of-range IDs. Read the draft keep list; do not assume 128 experts.
- Signed FITQ: scalar GU/H128 handle one row only. Probe the full grouped M=2..12 chain with actual banks and AR scratch. H128 scalar stage 8 carries down weights; `down_img` is scratch. CPU binding tests do not certify GPU inference.

## FITQ t3/32 packing (coordinator)
- Build Release with `VEGAJET_FITQ_GPU=ON`; `vj_fp8_pack --fmt fitq_t3 --fitq-gpu` uses up to three visible gfx906 cards, capped by `--threads`. Without the switch it uses CPU. This is not a decode switch.
- Card-0 matched CPU bytes. Check full images including FP16 scales. Three-card encode estimates exclude disk reads; never budget a lease from kernel time alone.
- Normal `gpuq` lease cap: 1800 s. Start in fresh output with `--max-seconds 1450` (soft: tensors finish and writes sync). Exit 0 plus `pack.resume` means paused, not done.
- Next lease: same binary, paths, inputs, recipe and output; add `--resume --max-seconds 1450`. Never edit or copy a partial pack. Clean stops only, not kill recovery.
- Completion requires no checkpoint, `pack-0000.vjdata`, `pack.json`, `pack.idx` and `--verify-index` without time/resume flags. Check input receipts separately; resume does not hash the prefix. See `tools/FITQ_GPU.md`.

## Engram and prefix cache
- On ntfs3, `IORING_OP_READ_FIXED` returned `-EFAULT`. Use plain `IORING_OP_READ` + `O_DIRECT`, split weight/scale addresses, host LRU and argmax-time L1 prefetch. Prioritize L1; overlap L14 with earlier layers.
- Rehashing ancestors made sequential saves quadratic. Use a request-local `SaveCursor` per immutable prompt or append-only committed vector; separate prefill and decode. Revalidate from root on edits, stale IDs, eviction or clear.
- Expected amortized O(1) applies to sequential append bookkeeping without eviction, not restore. Keep 128-token rows; non-cone fixed state every 4,096 tokens plus exact turn/end anchors. Preserve rank checks and spill headroom.
- CPU 1M fixture: 8,192 hashes, no parent rehashes, 2.68 GiB payload, 16/16 exact restores. This is not live prefill throughput.

## Kernel choices
- Prefer XOR-8 `VJ_Q4_DOT8`, short-K 8/16-lane packing, 6-wave MLA W4, Wave64 DPP router, packed PMC GU/Down and raw prebaked replay. Coalesced FITQ beat scalar access on both single and grouped rows.
- Keep parallelism: wave drops, 1-WG/head CSA, wider BAR0 tiles and halved router grids regressed. Avoid global ticket spins, per-WG requantization, `grid_sync_240`, and unrolled `wob_mega` ≥21.9 KiB.
- Do not use 2-bit FWHT results from Gaussian Q3 to justify signed FITQ. Keep compact PMC verify at k=6; raw `MAX_EXPERTS=4` is not interchangeable. Reject Q2 head screening and barrier-free chaining.
