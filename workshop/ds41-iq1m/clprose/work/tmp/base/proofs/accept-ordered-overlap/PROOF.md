# Proof: `accept-ordered-overlap` — O3 Full Ordered Hot/Cold Overlap under `VJ_IQ_EXPERT_ORDER=1`

## Diagnosis (Coordinator 09:40 CPU Study)
In `c3_engram_p2c1_m12.log` (`mega12`, `VJ_IQ_EXPERT_ORDER=1`), `prose2` D5 M6 `target_no_engram_ms` was `42.85 ms` (`45.86` cold misses/step) vs `32.08 ms` on `prose_p512` (`5.50` misses/step) — `+10.77 ms` (`267 us/miss`).
Root cause in `core/ds41_iq1m_m6_step.hpp` line 542:
```cpp
const bool all_late = ordered && count[2];
```
Because `VJ_IQ_EXPERT_ORDER=1` is mandatory in the speculative loop for bit-identical repeat/undo, whenever **even one** expert misses in a layer, `all_late` empties `hot_phase`, stalling all 3 GPUs idle behind cold-expert PCIe SDMA (6.564 MB/expert avg = `224.8 us` at `12.98 / 6.85 / 12.98 GB/s`) before launching any hot routed expert.

## Structures Compared (CPU Study + Real AVX2 Benchmark)
1. **CPU RAM expert compute (`bench_cpu_expert.log`, Threadripper 1920X)**: **REFUTED** — DDR4 read BW `25.8–26.9 GB/s` (`244–254 us` read floor alone), real AVX2+OpenMP FFN `1,370 us` (`IQ1_S`, 9 thr) / `1,689 us` (`Q1_0`, 6 thr), 6–14× slower than `225 us` PCIe, loses VRAM LRU cache reuse, and cannot match GPU FP32/F16 bit-exactness.
2. **Speculative prefetch from layer `l-1` / draft token ID (`study_prose_misses.log`, held-out `test-prose`)**: **REFUTED** — at 236 slots, `l-1` precision is only `2.6–14.0%` (`net -0.20..-8.08 ms`), `tokID` `1.9%` (`-6.26 ms`); wrong guesses saturate the x8 PCIe link.
3. **O1 Clean/Dirty Token Split**: hides clean tokens' GU+Down, but re-reads hot experts shared between clean and dirty tokens and yields 0 overlap when all tokens are dirty (including `m=1`).
4. **O2 Split-GU Ordered Overlap**: hides Shared + all Hot GU (`-1.03 ms` `test-prose` 236 slots / `-2.20 ms` 36 slots), zero duplicate reads, but does not overlap clean tokens' Down.
5. **O3 Full Ordered Overlap (SELECTED)**:
   - Partition tokens `0..m-1` into `clean` (0 cold misses in layer) and `dirty` (>=1 cold miss).
   - Assign globally disjoint `ea_base` slots (`<= 36`) with clean users ordered before dirty users inside each shared hot expert.
   - **`hot_phase` (overlapped with cold SDMA!)**: Shared FFN + **ALL Hot GU** (zero duplicate GU weight reads!) + **Clean-Token Ordered Down** (`add_to_out=1`, ascending `expert_id` order).
   - **`cold_phase` (after `missing.wait()`)**: **Cold GU** only + **Dirty-Token Ordered Down** (`add_to_out=1`, ascending `expert_id` order over dirty tokens' hot + cold experts).
   - **Zero new GPU kernels** (every existing `down6_*`, `down_rows_iq1s`, `down_m1_*`, `down_flat_*` already skips untouched tokens when `add_to_out=1` and reads `task.ea_base` directly).
   - **100% bit-identical (`0 ULP`)** to `VJ_IQ_EXPERT_ORDER=1` (`all_late`).

## Forecast (`compare_cold_structures.log` + `iron-rule ram-prove`)
- `iron-rule ram-prove` (`overlap: false -> true`): `waiting_for_ram` `9,998.6 -> 7,601.8 us` (**`-2,396.8 us/step`**).
- Real IQ1_S routes (`mega13` layer times: shared `30 us`, GU `146 us`, Down `118 us`, PCIe `12.98/6.85/12.98 GB/s`):
  - Held-out `test-prose` M6: `1.92 -> 0.51 ms` (**`-1.41 ms/step`**, slots=236); `5.42 -> 2.47 ms` (**`-2.95 ms/step`**, slots=36).
  - High-miss `q-ref1-chat` (prose2 proxy) M6: `13.55 -> 10.27 ms` (**`-3.28 ms/step`**, slots=236); `21.98 -> 17.18 ms` (**`-4.80 ms/step`**, slots=36).
  - Booked conservatively at `1,400 us/step` (`35 us/layer` × 40 layers, `mechanism: overlap`).

## Active Marker & Refutation Criterion
- Opt-in via `VJ_IQ_ORDERED_OVERLAP=1` (default OFF); prints `ordered_overlap=1` in `SPEC DIAG`.
- Refuted if greedy outputs differ from `VJ_IQ_ORDERED_OVERLAP=0` or 6-row `target_no_engram_ms` fails to drop by `>= 0.8 ms/step` on `prose2` and `>= 0.5 ms/step` on held-out prose.
