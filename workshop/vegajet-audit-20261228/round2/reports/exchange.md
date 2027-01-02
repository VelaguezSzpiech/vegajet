I read the engine-level dead-end/learnings files for all four engines, then the actual exchange sources: `ops/kernels/vj_vm_ar.hpp`, `vj_vm_bar0_ar_batch.{hip,hpp}`, `vj_ar_tp3_alltoall.hiph`, and the host/kernel sides in Qwen4 (`tools/q4/q4_xchg.hpp`) and Nano (`LEARNED.tsv`, `HANDOFF.md`).

## 1. Is the bottleneck real today?

Yes, in three of four engines, but it is **not mostly the wire**.

| Engine | Exchange cost / step | Share | Build, date |
|---|---|---|---|
| Hy4.1 | 1,199 µs of 6,790 | 17.7 % | sprint-1227b, 2026-12-27 |
| Qwen4 | 2.73 ms of 20.92 | 13.0 % | swarm53 / table 7, 2026-12-27 |
| Nano | 3.051 ms of 24.914 (M30) | 12.3 % | `60b8abcc`, 2026-12-28 |
| DS4.1 | 1.03 ms of ~16 | 6.5 % | `mri/full1m`, 2026-12-27 |

Sources: `prod/src/mri/mri_parts.csv` (`close` 55.7 + `site_attn` 525.1 + `site_ffn` 591.8 + `site_head` 26.7, slowest-card column); Qwen4 `lanes/LEARNINGS.md` corrected trace; Nano `HANDOFF.md` M30 bucket table; DS4.1 `mri/full1m/parts.csv` row `copies, pushes, waits`. All MEASURED.

**Split.** MEASURED peer-write bandwidth (`docs/RIG_POLICY.md`, P2P table, calibration 2026-12-11): 12.98 GB/s between the two x16 cards, 6.84–6.88 GB/s for any pair touching the x8 card — a factor 1.89.

- **Transfer.** Hy4.1's site is 2 peers × 6,144 B (fp16 wire, `vj_ar_tp3_alltoall.hiph`, `length=3072`) × 89 launches = 1.09 MB/step → 122 µs on an x16 card, 159 µs on the x8 card (DERIVED, /0.82 link efficiency already in the 12.98 figure). That is 10–13 % of the exchange; **the x8 slot's share of the whole step is 37 µs, 0.5 %.**
- **Latency.** The remaining ~1.04 ms is fixed cost per site: ~10.6 µs (`site_attn`) and 12.2 µs (`site_ffn`) for 2 µs of bytes.
- **Waiting for the slowest card.** MEASURED as `card_skew_us` in the same CSV: 32.0 + 117.8 = 150 µs on Hy4.1. Qwen4 measures it directly: card 1 waits 2.97 ms per step in the attention exchanges, cards 0/2 only 1.67 → **~1.3 ms idle (DERIVED)**, the largest single number in my area.
- Nano: 30 rows × 6,144 B × 2 peers per site ≈ 15 MB/step, which at 6.86 GB/s would be 2.2 ms — yet the three ranks' exchange+latent buckets differ by **0.1 ms** (3.051 / 3.148 / 3.049). If the wire were binding, the x8 rank would be ~1 ms slower. It is not, so Nano's 3.05 ms is per-site fixed cost (~74 µs/site), not bytes.

**Slot swap.** I could not establish what occupies the remaining x16 slot — no PCIe topology inventory exists in the readable tree (`hardware/` holds only read-only probe scripts; `RIG_POLICY.md` gives links but no BDFs). The prize is bounded above: 37 µs (Hy4.1), 107 µs/token (DS4.1), ≤1.04 ms (Nano). Only Nano justifies a physical move, and only if card 45 lands on x16 with the same HBM temperature headroom.

## 2. Fixes

**F1. One load group for the peer flags, one lane per flag.** `ops/kernels/vj_vm_ar.hpp`, `ar_wait_tile()`: the loop `for (c…d.n)` issues a separate `global_load_dword … s_waitcnt vmcnt(0)` per card, so a poll pass costs n serialized PCIe read round-trips. `vj_vm_bar0_ar_batch.hip` already does it right (`if (t < d.n)` — one lane per flag); `vj_ar_tp3_alltoall.hiph` still does three `coherent()` calls per iteration. Fix: lanes 0..n−1 own flag c, one `s_waitcnt vmcnt(0)`, `__ballot` to decide. Exact. Max = 2 saved RTTs × 89 sites ≈ 180–270 µs (4 %) on Hy4.1. Realistic +1.5–2 % (145 → 148 tok/s) after my 0.5 discount. Refute at: step time unchanged at 30 opens; stop if the delta is under 50 µs. Portable to every VegaJet-family engine and to Qwen4's `q4_xchg` poll.

**F2. Give card 1 one K/V head for two thirds of the chats (Qwen4).** New evidence reopens the refuted `VJ_Q4_HEAD_SPLIT`: that loss (20.1 vs 19.4 ms) was measured before `GDN_FAST` cut linear state 2.15 → 1.46 ms and `MIX_PLE` cut the word table 0.81 → 0.44, and the post-mix3 trace now isolates the imbalance at 1.3 ms. Exact (bits stay equal). Max 1.3 ms = 6.2 %; Qwen4's own forecast was 0.7 ms; realistic 0.3 ms (+1.5 %, ~+0.7 tok/s/chat at 48). Refute at: 30-chat step ≥ 20.6 ms in two alternating pairs.

**F3. `kArBatchMaxM` 8 → 12.** `vj_vm_bar0_ar_batch.hpp:41` caps the batched AllReduce at 8 tokens while the DeepSeek recipe runs `VEGAJET_DS41_VERIFY=12`; rows 9–12 must then repeat the fence+flag+poll per token. Nothing in the kernel depends on 8 (`groups = Mv*ng`, strided). Exact; the receive buffer grows by 4 × rows × 2 B × 6 ≈ 220 KB — nothing against 0.34 GB free. Max: 84 AllReduces × 4 rows × ~2 µs ≈ 0.67 ms/verify ≈ +1.3 % on 115 tok/s; realistic +0.5 %. Refute at: a 12-row verify slower than 3× the 4-row verify — then the fixed cost is already amortised.

**F4. Fill the push phase at M=1.** Same kernel: with `tile_rows = 256`, `groups = M × 32`, so at M=1 only 32 of 256 threads issue stores while 224 sit at `__syncthreads()`. Raising `tile_rows` to 2048 (`groups = 256`) or launching 32-thread workgroups uses the wave. Exact. Max ~1 µs/site × 89 = 89 µs (1.3 %); realistic +0.5 %.

My estimates are discounted by half, and I never quote a maximum: seven of the last ten Hy4.1 fusion forecasts came in at a fifth of forecast or negative, and Nano's own history shows the same for peer experiments.

## 3. Looks like a bottleneck, not worth work

- **The x8 slot itself** for Hy4.1/DS4.1: 37 and 107 µs. Qwen4 already harvested its share (`AR_SPLIT` −0.88 ms, `AR_STRIPE` −0.50 ms, both MEASURED).
- **Reduce-scatter + all-gather over 3 ranks** (33 % fewer bytes): buys bytes where none of the four engines is byte-bound, and adds a second hop of the latency that is binding.
- **Paged/shared KV as a speed path**: Qwen4 measured 0.2–0.5 ms with memory busy 6 % of the values kernel — closed. Nano and Hy4.1 hold 3 GiB and 1.9 GiB free; DS4.1's "0.34 GB free = 32 µs" says the memory ceiling is not the lever.
- **More BAR0 tiles, overlapping send with the product, INT8 wire** — all measured losses (34 → 44 ms; 373–379 vs 174–176 µs; 8-bit exchange 19.2 → 10.9 µs on the wire but slower end-to-end at 70 of 80 sites).

## 4. What I could not check

The PCIe slot inventory (what sits in the other x16 slot, whether card 45 can move). Which Nano rank holds the x8 card — that decides whether F1's ordering matters there. Whether the DeepSeek host actually splits a 12-row verify into 8+4 (F3's whole premise). No card run; every gain above is DERIVED from measured parts.
