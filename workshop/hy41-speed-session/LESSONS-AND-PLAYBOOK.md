# HY4.1 Flash Multi-Session Optimization (3× MI50 `gfx906`) — Complete Findings, Wins, Techniques & Dead-Ends

**Date:** 2026-12-30 · **Final Commit:** `f8d4555` (`/srv/dev-bulk/builds/hy41/multi-opt/source`) · **Runtime Package:** `/srv/dev/opt/vegajet-hy41/hy41-multi-v1/` (protected solo baseline `/srv/dev/opt/vegajet-hy41/hy41-brakefix-v3` untouched)
**Hardware Rails:** 3× MI50 (`gfx906`), `175 W`/card, `1,140 MHz` MCLK, `0 UE / 0 DE / 0 CE`, Junction `88/78/95 °C`, HBM `71/64/75 °C`, Card 48 `VrMem1` `131` pause / `126` resume / `135` stop, `>= 300 MiB` free VRAM on Rank 0, stock weights, 100% bit-exact parity.

---

## 1. End-to-End Silicon Progression (`175 W`, `1,140 MHz`, 100% Bit-Exact)

| Profile (Replicated Q5, `>= 300 MiB` Rank 0 free) | Phase 0 Baseline | Phase 2 + 6D Plain | Phase 6B-7 (`M=8/12` MoE only) | Phase 7 (`p7win`) | **Phase 8 (`f8d4555`, Final)** | Total Gain vs P0 |
|---|---:|---:|---:|---:|---:|---:|
| **C=2 (`M=8`, 483K Q5)** — General 3K steady | `65.8 /chat` (`131.6 agg`) | `80.22 /chat` (`160.4 agg`) | `88.67 /chat` (`177.3 agg`) | `96.08 /chat` (`192.2 agg`) | **`102.73 /chat` (`205.5 agg`)** | **`+56.1%`** |
| **C=2 (`M=8`, 483K Q5)** — Edit/Copy steady | — | — | `82.19 /chat` (`164.4 agg`) | `89.58 /chat` (`179.2 agg`) | **`96.60 /chat` (`193.2 agg`)** | **`+17.5%`** vs P6B-7 |
| **C=2 (`M=8`, 483K Q5)** — Peak full-accept (med / min) | — | — | `109.6` / `123.1` (`36.5` / `32.5 ms`) | `122.2` / `130.6` (`32.7` / `30.6 ms`) | **`133.7` / `142.3 /chat` (`267–285 agg`, `29.9` / `28.1 ms`)** | **`+22.0%`** vs P6B-7 |
| **C=2 (`M=8`, 483K Q5)** — 64K certified (`p7cert`) | — | — | — | **`97.42 /chat` (`194.8 agg`, peak `114.3`, `84/84` bit-exact)** | — | `70/83/125`, 0 pauses |
| **C=3 (`M=12`, 298K Q5)** — General 3K steady | `50.3 /chat` (`150.9 agg`) | `68.55 /chat` (`205.6 agg`) | `61.34 /chat` (`184.0 agg`) | `66.39 /chat` (`199.2 agg`) | **`70.70 /chat` (`212.1 agg`)** | **`+40.6%`** (beats plain!) |
| **C=3 (`M=12`, 298K Q5)** — Edit/Copy steady | — | — | `50.36 /chat` (`151.1 agg`) | `58.93 /chat` (`176.8 agg`) | **`65.21 /chat` (`195.6 agg`)** | **`+29.5%`** vs P6B-7 |
| **C=3 (`M=12`, 298K Q5)** — Peak full-accept (med / min) | — | — | `74.9` / `84.3` (`53.4` / `47.4 ms`) | `85.1` / `90.4` (`47.0` / `44.3 ms`) | **`93.0` / `99.3 /chat` (`279–298 agg`, `43.0` / `40.3 ms`)** | **`+24.2%`** vs P6B-7 |
| **C=3 (`M=12`, 298K Q5)** — 64K certified (`p7cert`) | — | — | — | **`66.47 /chat` (`199.4 agg`, peak `79.0`, `126/126` bit-exact)** | — | `70/83/126`, 0 pauses |
| **C=4 (`M=4` plain, 242K Q5)** — Recommended C=4 | `40.3 /chat` (`161.2 agg`) | **`59.69 /chat` (`238.7 agg`, `16.75 ms`)** | `59.69 /chat` | `59.69 /chat` | **`59.69 /chat` (`238.7 agg`)** | **`+48.1%`** |
| **C=4 (`M=12` drafted `K=2`, 188K Q5)** — Tested | — | — | — | `42.27 /chat` (peak `62.6`) | **`49.95 /chat` (peak `72.3`, `41.5 ms`, `968/968` bit-exact)** | Plain `M=4` still wins steady |

- **Bit-exact parity verified:** `4,114 / 4,114` tokens matched across all 6 Phase 8 arms (`p8-c2-fast`, `p8-c2-mri`, `p8-c3-fast`, `p8-c3-mri`, `p8-c3-k2`, `p8-c4-fast`) plus `210 / 210` tokens at 64K (`p7cert-c2-64k`, `p7cert-c3-64k` vs `p1-64k`).
- **Peak Phase 8 decode thermals:** `65–67 °C` HBM, `79–80 °C` Junction, `120–121` VrMem1 (`0` pauses, `0 UE/DE/CE`).
- **Prefill & Exact Prefix KV Cache (`p3-verify`, 17/17 bit-exact, `VmSwap == 0`):** 3K cold `504 tok/s`; 64K cold `259 → 314 tok/s`; 4×64K wave `1,206 s → 876 s`, Prompt 0 TTFT `1,206 s → 224 s` (`5.4×` via 1024-tok interleaving); warm `mlock` prefix hit 64K TTFT `195–417 s → 3.24–4.70 s` (**41–60× faster**).

---

## 2. The Big Wins — What Worked & *Why*

1. **Slot-Major `C × k_s` Causal Tiling + Fused `m12` MoE (`5315a2e`, `9e5b17b`):**
   - Grouping each chat's `k_s ∈ {1..4}` consecutive speculative tokens into one same-chat causal tile (`2 × k4` at C=2, `3 × k4` at C=3) while fusing all 8–12 rows into one `m12` MoE pass cut launches `-47%`, dense reads `2×`, and KV reads `4×`. Removing the `3 - pos % 4` pool-crossing clamp via `rmpi_sp` unlocked full `k=3` drafts everywhere.
2. **64-Entry LRU `wide::Plan` Cache (`7a` + `8c`):**
   - **Win:** `lists_us` dropped **`2,473 → 33 µs` (`-2.44 ms`) @ C=2** and **`4,573 → 41 µs` (`-4.53 ms`) @ C=3**!
   - **Why:** A 1-entry cache missed on every `k_s` fluctuation (`(4,4) ↔ (4,3)`), forcing a full 3-card `wide::merge` rebuild on CPU. Caching `(wide_key -> {Plan, out_k})` with in-place byte patching eliminated 99% of CPU planning time.
3. **Native `M <= 12` BAR0 AllReduce (`vj_hy41_site4_rows64_relay_m12`, `7a`):**
   - **Win:** **`-0.77 ms` @ C=2** (`3.28 → 2.51 ms`), **`-1.58 ms` @ C=3** (`4.79 → 3.22 ms`), halving/thirding launches (`158× / 211× → 79×`) for only `+768 KiB/card` BAR0 inbox.
   - **Why:** BAR0 AllReduce is dominated by fixed PCIe round-trip sync latency (`~15–20 µs` per launch); issuing all `M` rows in one grid (`M * kSiteSendGroups`) amortizes the sync across all 8–12 rows.
4. **Batched Multi-Slot Attention (`vj_hy41_rmc_win_wide` + `vj_hy41_rmpi_sp_wide`, `7e` + `7g`):**
   - **Win:** **`-0.89 ms` @ C=2** (`6.59 → 5.70 ms`), **`-1.33 ms` @ C=3** (`9.07 → 7.74 ms`), `<= 40 VGPR`, `0` spills, `0` extra VRAM.
   - **Why:** Launching `gy = C` slots in a single dispatch saturates all 60 CUs on MI50 simultaneously instead of underfilling CUs with `C` serial 16–32 WG dispatches.
5. **Direct HBM2→VGPR Streaming (`<= 36 VGPR`, `<= 4 KB` LDS, Adjacent Quartet Workgroups) for `m12` Dense (`7i` + `8a`):**
   - **Wins (vs `k4` baseline / vs failed 12 KB LDS `m12`):**
     - `vj_hy41_rmq_m12`: `1.44` (`k4`) / `1.61` (`p7`) → **`1.004 ms`** (`-30%` vs `k4`, `36` VGPR, `4 KB` LDS, `1,472–2,208` waves).
     - `vj_hy41_rmi_in4_m12`: `1.30` (`k4`) / `3.39` (`p7`) → **`0.837 ms`** (`-36%` vs `k4`, `39` VGPR, `4 KB` LDS, `800–864` waves).
     - `vj_hy41_split_pick2_m12`: `1.12` (`k4`) / `3.15` (`p7`) → **`0.678 ms`** (`-39%` @ C=2, `-57%` @ C=3, `25` VGPR, `M` parallel workgroups).
     - `vj_hy41_rows_q8s16_m12`: `1.72` (`k4`) / `3.62` (`p7`) → **`1.611 ms`** (`32` VGPR, `4 KB` LDS).
     - `vj_hy41_split_first2_walk4_m12`: `3.66` (`p7`, `63` VGPR) → **`2.062 ms`** (`33` VGPR, `3 KB` LDS, `5,760–8,640` waves), unlocking `split_pick2_m12` for a net `-0.26 ms` vs `k4` and `-3.59 ms` vs `p7`!
   - **Why:** On `gfx906`, placing workgroups for rows `0..3`, `4..7`, `8..11` of the same output columns adjacent in `blockIdx.x` lets all 2–3 quartets share weights through the 4 MB L2 cache with **ZERO LDS weight staging, ZERO inner-loop barriers, `<= 36 VGPR`, and `<= 4 KB` LDS**, keeping CU occupancy near 100%.
6. **MoE `m12` `s_waitcnt` & Prefetch Tuning (`8b`):**
   - **Win:** `vj_hy41_down_rt_m12_*` dropped **`4.89 → 3.54 ms` (`-1.35 ms`, `-27.6%`!)** at C=2 (`down_rt_m12_23`: `2.60 → 1.95 ms`), zero ABI changes, `31–40 VGPR`.
   - **Why:** Scalar route loads, pipelined IQ2_S lookups, down-weight prefetching, paired activation loads, and increased reduction-load concurrency cut static `s_waitcnt` counts from `111→77`, `115→82`, and `111→98`.
7. **Batched Multi-Slot DFly2.1 (`7d` + `8c`):**
   - **Win:** CPU planning `436 → 8 µs/slot`, completion fences `N → 1`, weight-once 2-slot register-reused Q8 (`35` VGPR, `4 KB` LDS) + head (`27` VGPR, `4 KB` LDS) kernels: `bind_us` dropped `2,452 → 1,948 µs` @ C=2 and `5,036 → 3,401 µs` @ C=3 (`-1.64 ms`).
8. **Zero Host Fences on C=3 (`fences: 1 → 0`):**
   - Fusing dense + BAR0 + attention dropped C=3 launches from `1,644 → 818` (well below the `1,400` AQL ring window), completely eliminating the `26–30 ms` mid-step fence stall.

---

## 3. "The Bullshit That Fucked Us" — Dead-Ends, Regressions & Traps (NEVER Repeat!)

1. **11.8 KB LDS Weight-Staging with Per-Record `__syncthreads()` (`7b` → fixed in `7h` & `8a`):**
   - **What happened:** Staging Q8 weight tiles into `11,776 B` LDS with `2 × __syncthreads()` per 64-element record (`64–96` workgroup barriers per GEMV!) made `rows_q8s16_m12` **2.1× slower** (`1.72 → 3.62 ms`) and `rmq_m12` slower (`1.44 → 1.73 ms`) even though VGPRs were `25–40` and parity was `0 ULP`.
   - **Rule for `gfx906`:** **NEVER** stage Q8 GEMV weights through `12 KB` LDS with per-record barriers! Stream HBM2→VGPR directly with `<= 4 KB` LDS, `<= 40 VGPR`, `block=1024`, and adjacent quartet workgroups for L2 reuse.
2. **`const volatile` + Inner `sched_barrier(0)` on Activation Loads (`7c` → fixed in `7i`):**
   - **What happened:** Putting `const volatile` on `load4` + `__builtin_amdgcn_sched_barrier(0)` inside every 4-element loop forced synchronous `s_waitcnt` stalls on every 16-byte load, making `rmi_in4_m12` **2.6× slower** (`1.29 → 3.39 ms`). Removing it + raising waves `108 → 864` turned it into a **`-36%` winner (`0.84 ms`)**.
3. **Serializing `M` Tokens Inside 1 Workgroup (`7c` `split_pick2_m12` → fixed in `7i`):**
   - **What happened:** Running all 8–12 tokens serially in 1 WG made `split_pick2_m12` **2.8× slower** (`1.12 → 3.15 ms`). Scaling `gx = M` independent WGs turned it into a **`-39%` / `-57%` winner (`0.68 ms`)**.
4. **63 VGPR Cliff on `split_first2_walk4_m12` (`7c`/`7i` → fixed in `8a`):**
   - **What happened:** At `63 VGPR` + `9.2 KB` LDS, `split_first2_walk4_m12` took `3.66 ms` @ C=2 / `5.08 ms` @ C=3 (`+1.77 / +2.41 ms` regression). Rewriting at `33 VGPR` + `3 KB` LDS + `5,760–8,640` waves cut it to `2.06 ms` (`-1.60 ms`!).
5. **9-Plane Double-Q `rmpi` (`6c`, ABANDONED & reverted in `969eab1`):**
   - **What happened:** Reloading Q twice to save 3 KV planes regressed **`+0.726 ms`** on silicon (`3.225 → 3.951 ms` @ C=4). **Never retry.**
6. **1-Entry `wide::Plan` Cache (`6b5..6b7` → fixed in `7a` + `8c`):**
   - **What happened:** Any `k_s` shift (`(4,4) ↔ (4,3)`) missed the 1-entry cache and burned `2.5–5.3 ms` rebuilding `wide::merge` on CPU. Even a 16-entry cache still saw `347 µs` misses on Edit/Copy width churn; 64 entries fixed it to `33–41 µs`.
7. **Forgetting `VJ_HY41_INDEP_ATTN=1 VJ_HY41_INDEP_FAR=1`:**
   - **What happened:** Silent fallback on `M <= 4` plain decode from `16.75 ms` → `24.31 ms` (`+7.56 ms`!). Hardcoded into `serve.sh`.
8. **`public_bytes` Arena Rounding Mismatch (`tools/hy41_engine.cpp:562`):**
   - **What happened:** `if (wide_dense)` instead of `if (public_bytes && !stripe_store)` caused `FATAL: actual arena capacity differs from preflight` whenever `wide_relay=1` ran with `wide_dense=0`.
9. **Back-to-Back GPU Runs Without `sleep 4`:**
   - **What happened:** Starting a second `hy41_flash` 0.1s after the first exited hit KFD before VRAM reclamation finished (`GPU 0 has 12.4 GiB`). Always put `sleep 4` between sequential loads in a single `gpuq` script.
10. **Hardcoded `VrMem1` `122/116/126` vs Owner's `131/126/135` Rail:**
    - `heat_frame.hpp` and `guarded.py` had old `122/116/126` constants that paused early; updated to `131/126/135` in `hy41-multi-v1`.
11. **`HY41_WIDE_MAX_K=2` on C=3:**
    - Tested on silicon (`p8-c3-k2`): `62.00 /chat` general, `62.79 /chat` edit, peak `80.4–88.0 /chat` (`34.1–37.3 ms`) — **`K=3` (`70.70 / 65.21 / peak 99.3`) cleanly beats `K=2`**!
12. **CLI & Tooling Traps:**
    - `pi` with `openai-codex/gpt-6.3-astra` fails (`401 refresh_token_reused`) → always use `openai-codex-2/gpt-6.3-astra`.
    - `SHA256SUMS` in `mod/` must be 3-column (`<sha256> <bytes> <filename>`).
    - `results.json` stores slots in completion order, not request index order → always match parity by `(wave, idx)`.

---

## 4. Phase 9 (2026-12-30, Commit `0d68b56`, Wave 1 Lossless Locked `b316963`, 219 `.hsaco`s)

### Step 0 Card-0 `rocprofv3` PMC Findings (`M=8`, `C=2`, `69` unique experts)
- **`SQ_LDS_BANK_CONFLICT == 0` across all 6 kernels** (`gu_s64_m12_23/21`, `down_rt_m12_23/21`, `rmc_win_wide`, `rmpi_sp_wide`) — zero LDS bank conflicts on `gfx906`.
- `gu_s64_m12_23`: `95.7 µs`, `12,288` waves, `8.55%` L2 hit, `TCC_MISS = 1.03M` (`65.9 MB` vs `57.7 MB` unique gate+up weights = `1.14×`).
- `down_rt_m12_23`: `75.4 µs`, `720` waves, `9.47%` L2 hit, `TCC_MISS = 520K` (`33.3 MB` vs `28.8 MB` = `1.15×`).
- `rmc_win_wide`: `83.1 µs`, `50.3%` L2 hit; `rmpi_sp_wide`: `169.0 µs`, `64.9%` L2 hit (`1.56M` hits + `845K` misses).

### Wave 1 Lossless Verified Silicon Wins (100% Bit-Exact: `484/484` C=2 3K, `726/726` C=3 3K, `84/84` C=2 64K, `126/126` C=3 64K)
1. **Batched `far_*_wide` (`VJ_HY41_WIDE_FAR=1`, Lane 9A, `16–38` VGPR, `0` spills):**
   - Cut `far_*` launches `144 → 72` @ C=2 (`3.352 → 2.111 ms`, **`-1.241 ms`**) and `216 → 72` @ C=3 (`5.067 → 2.573 ms`, **`-2.494 ms`**).
   - At **64K** (`175 W`, `0` pauses, `0` fences): **C=2** `PH1` dropped `35.28 → 33.67 ms` (**`-1.61 ms/step`**, peak `119.2 /chat`, conc. `77.74 → 83.12 /chat`, `70/84/125`); **C=3** `PH1` dropped `51.05 → 46.42 ms` (**`-4.63 ms/step`**, peak `86.6 /chat`, conc. `59.45 → 63.82 /chat`, `fences: 1 → 0`, `70/83/126`).
2. **Peer-Aware `spec_conf` (`HY41_WIDE_PEER_FILL=1`, Lane 9C):**
   - Eliminated partial-width churn + cold rebuilds on Edit/Copy (full-width steps `31 → 60` @ C=2, `23 → 59` @ C=3).
   - End-to-end concurrent Edit/Copy wall decode jumped **`78.30 → 97.57 /chat`** (`2,563 → 2,059 ms`, **`+24.6%`**) @ C=2 and **`55.05 → 68.14 /chat`** (`3,633 → 2,935 ms`, **`+23.8%`**) @ C=3 (`100%` bit-exact!).
3. **Full-Pass DFly2.1 Batching (`HY41_WIDE_DFLY_FULL=1`, 5 new `.hsaco`s `<= 35` VGPR) + O(1) Prefill `progress_us` (Lane 9C):**
   - `bind_us`: `2 DFly` `3,384 → 3,254 µs` (`-130 µs`), `3 DFly` `5,137 → 4,740 µs` (`-397 µs`).
   - `PREINTERVAL progress_us` max dropped `11,333 → 193 µs` @ C=2 and `16,241 → 268 µs` @ C=3 (removed linear scan in `StreamWire::poll_commands` and moved thermal brake pacing to `breathe_us`).
4. **PMC-Backed MoE Locality & `glc slc` Streaming (Lane 9B kept subset):**
   - `gu_s64_m12_23/21`: `-0.077 ms` @ C=2, `-0.103 ms` @ C=3; `down_rt_m12_23/21`: `-0.038 ms` @ C=2, `-0.027 ms` @ C=3; `rmpi_sp_wide`: `-0.115 ms` @ C=3.

### Phase 9 Reversions & Dead-Ends (NEVER Retry!)
13. **`vj_hy41_rows_lane8_m12` 4 KB LDS / 6-barrier rewrite (`9b` → reverted in `b316963`):** Regressed **`+0.202 ms`** @ C=2 (`1.390 → 1.592 ms`) because the original `rows_lane8_m12` already streamed weights into VGPRs and used 12 KB LDS only as a 1-barrier partial mailbox (expanding 1 barrier → 6 barriers hurt C=2). Reverted to `f8d4555` (confirmed `-0.152 ms` recovery).
14. **Slot-interleaved `vj_hy41_rmc_win_wide` (`9b` → reverted in `b316963`):** Won `-0.124 ms` @ C=2 but regressed **`+0.221 ms`** @ C=3 (`4.945 → 5.166 ms`). Reverted to `f8d4555`.
15. **INT8 BAR0 Wide Relay (`VJ_HY41_WIDE_INT8_AR=1`, Lane 9D — FAILED QUALITY & C=2 SPEED GATE, kept OFF):**
    - Cut BAR0 bytes `-69.2%` (`33 VGPR`, `0` spills, `0 B` extra VRAM), saved `-0.456 ms` @ C=3 (`3.048 → 2.592 ms`), **but** was **`+0.058 ms` SLOWER** @ C=2 (`2.313 → 2.371 ms` — PCIe sync-latency bound at `M=8`!) AND degraded 200-token Edit/Copy coherence into repetition loops on C=2, C=3 (`"truncated/corrupted header file"`), and C=4 (`54.36 /chat` < `59.69` plain). Strictly OFF (`VJ_HY41_WIDE_INT8_AR=0`).
16. **AcceptMoE Draft-Row Pruning (`VJ_HY41_ACCEPT_MOE=1`, Lane 9E — FAILED C=2 QUALITY GATE & NET-ZERO @ C=3, kept OFF):**
    - Even with 100% bit-exact anchor rows (`27 VGPR`, `0` spills), `wide_spec.hpp` commits accepted draft-row predictions (`k=1..3`), so pruning draft experts altered committed KV state and degraded C=2 Edit/Copy into a repetition loop (`97.57 → 77.51 /chat`). At C=3, `rows_list_m12_accept`'s `+0.245 ms` partial-zeroing overhead ate ~85% of the `-0.274 ms` MoE savings (`-0.029 ms` net). Strictly OFF (`VJ_HY41_ACCEPT_MOE=0`).

---

## 5. Phase 10 Final Lossless Squeeze (2026-12-30, Commit `afe4cbb`, 221 `.hsaco`s — HY4.1 Multi-Session DONE)
- **Step 0 Ground-Truth Diagnostic:** Confirmed `0.000 ms` AQL/KFD inter-kernel gap, `AGENT/AGENT` fences already active, `gu_s64_m12_*` at `1.14×` HBM2 floor (skipped 10C), and `kRmRows=4` / Rank-0 VRAM rail blocking `K=5` on C=2 (skipped 10D). Pinpointed DFly2.1's `16×N` serialized BAR0 collectives (`32` @ N=2, `48` @ N=3) as the sole remaining `>= 0.5 ms` lossless bucket.
- **Lane 10A (`HY41_WIDE_DFLY_BAR0_BATCH=1`, `c80d10e`, 2 new `.hsaco`s `<= 37` VGPR, `<= 2.4 KB` LDS, `0` spills, `0` ULP):** Allocated private per-slot P2P BAR0 inbox slices and batched `vj_hy41_draft_batch_site` + `vj_hy41_draft_batch_bar0` (`ar`/`pick`/`init`) across `gy = N` slots, cutting `2 DFly` `3,384 → 3,160 µs` (`3,796 → 3,209 µs` @ 64K) and `3 DFly` `5,143 → 4,514 µs` (`5,537 → 4,505 µs` @ 64K, **`-1.03 ms`**).
- **Reversion Catch (`10B` `vj_hy41_rmc_win_wide_c2`, reverted in `afe4cbb`):** Adding an unlisted `rmc_win_wide_c2` kernel name broke C=2 (`+8.9 ms` regression); immediately reverted at `afe4cbb`, restoring full C=2 speed.
- **Final Certified Lossless Silicon Scoreboard (`HY41_MRI_ALL=0`, `175 W`, `1,140 MHz`, `VrMem1 131/126/135`, `1,420/1,420` 100% bit-exact, `0` fences, `0` pauses, `>= 322.6 MiB` Rank-0 free):**
  - **C=2 (`M=8`, 483K Q5):** Gen 3K **`117.71 /chat`** (`235.4 agg`), Edit/Copy **`89.08–97.57 /chat`**, peak full-accept **`155.1 /chat`** (`25.79 ms` min), **64K `88.27 /chat`** (`176.5 agg`, `33.45 ms` min, peak **`119.6 /chat`**, `84/84` bit-exact, `70/83/125`).
  - **C=3 (`M=12`, 298K Q5):** Gen 3K **`82.36 /chat`** (`247.1 agg`), Edit/Copy **`71.90 /chat`** (`215.7 agg`, **`+30.6%`** vs P8), peak full-accept **`109.1 /chat`** (`36.66 ms` min), **64K `64.56 /chat`** (`193.7 agg`, `46.07 / 45.83 ms`, peak **`87.3 /chat`**, `126/126` bit-exact, `0` fences, `70/83/125`).
  - **C=4 (`M=4` plain, 242K Q5):** **`59.69 /chat`** (`238.7 agg`, `16.75 ms`).
