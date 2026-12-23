# Proof: Overlapped RAM-Tier Decode Runtime, 1M Prefill Scheduler, and Server Integration

All numbers are labeled **MEASURED**, **DERIVED**, or **ESTIMATE**.

## 1. Per-Layer Execution & Overlap Timeline
In each of the 40 layers during raw M=1 decode:
1. **Attention + `Tier::guess()`**: While dense attention runs on the 3 cards (Q8_0 `q_a`/`kv`, 1M CSA KV cache `288 B` FP4_E4M3_16 + `68 B` FP4_E8M0_32 + 128-token FP8 window, Q5_K `q_b`/`o_a`/`o_b` `3/2/3`, BAR0 AR #1), the host issues best-effort `tier.guess()` hints for likely cold experts.
2. **Router + Immediate `Tier::fetch()`**: BF16 `ffn_gate_inp` selects top-6 experts; host records the route in `ram::Routes::row(step, layer, ids, 6)` (off by default in timed runs per UPDATE 12) and immediately calls `tier.fetch({layer, expert, rank}, lease, rank)` for all 6 × 3 shards.
   - Resident shards (`3/3/3`, `inter=768`) hit immediately (zero copy).
   - Cold shards (`4/2/3` even, `3/2/4` odd) start asynchronous SDMA on all 3 PCIe links (`34.89 GB/s` concurrent under full HBM reads vs `34.95 GB/s` alone, **MEASURED** UPDATE 10).
3. **Compute-Copy Overlap**: While cold SDMA copies are in flight, the 3 GPUs execute (at `787/811/788 GB/s` concurrent HBM bandwidth, `-6.1%..-8.7%`, **MEASURED** UPDATE 10):
   - Shared expert `Q5_K` (`vj_ds41_iq1m_dense_q5k_gu[_f32]` + `vj_ds41_iq1m_dense_q5k[_f32]`)
   - All **resident** experts in the top-6 (`vj_ds41_iq1m_gu_m1[_f32]_<type>` + `vj_ds41_iq1m_down_m1[_f32]_<type>`, `add_to_out = 0`).
   - Exact FP32-activation reference path is default until card KLD/top-1 comparison approves Q8-fast (UPDATE 13 Item B).
4. **Cold Completion**: Call `tier.wait()` on the cold leases, run cold experts with `add_to_out = 1` (accumulating directly into `ffn_out`, zero extra combine launch), wait for GPU completion, call `tier.release()` on ALL fetched leases (including waited errors) via RAII guard, then execute BAR0 AR #2.

## 2. Arithmetic (DERIVED)
- **Baseline (blocking copy-before-compute at 26.7% random miss)**:
  - `479.2 MB/tok` PCIe at `32.2 GB/s` effective (`14,880 us`) + GPU base (`9,400 us`) = **`24,280 us`** (**DERIVED**).
- **Candidate (SDMA overlapped behind shared + resident compute)**:
  - Average `~60 us/layer` (**ESTIMATE**) of SDMA hidden across 40 layers = **`-2,406 us/tok`** -> **`21,874 us`** (**FORECAST**) at 26.7% random miss.
  - Under UPDATE 12's measured layers 0–2 placement curve (`4.2%` misses at 75% on-card -> `~100 MB/tok` -> `3.1 ms` PCIe, **DERIVED** if other 37 layers behave alike): hiding ~1.5 ms behind compute leaves `~1.6 ms` exposed copy wait + `~9.2 ms` GPU base = `~10.8 ms` (`~92 tok/s`, **DERIVED**).

## 3. Refutation Criteria
Refuted if card-measured overlapped SDMA saves `< 1.0 ms/tok` vs blocking copy-then-compute, or if split resident (`add=0`) + cold (`add=1`) output disagrees with fused 6-expert output beyond FP32 rounding, or if any lease leaks.
