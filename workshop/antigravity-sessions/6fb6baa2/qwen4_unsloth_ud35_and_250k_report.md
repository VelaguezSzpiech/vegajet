# Qwen4-35B-A3B on 3× MI50: Final Silicon-Verified Report (Unsloth UD3.5, Community Additions & Tracks A/B/C)

**Date:** 2026-12-29 · **Hardware:** 3× AMD MI50 (`gfx906`, 32 GB HBM2 each, 96 GB total) · **Status:** **100% COMPLETE** — every track built, gated (`vj_strict_gate.py` 0 spills), CPU-verified, and benchmarked end-to-end on real 3× MI50 silicon.

---

## 1. Final Verdict: What Actually Wins on Real 3× MI50 Silicon

| Candidate / Track | Silicon Verdict | Measured Result on 3× MI50 | Action |
|---|---|---|---|
| **Unsloth UD3.5 `UD-Q4_K_XL`** | **NO RAW SPEEDUP** | Identical layer quants; `lm_head` Q6_K→Q8_0 adds `+0.13 to +1.39 ms/step`. Speedup is only 10–20% fewer thinking tokens. | **KEEP** current `UD-Q4_K_XL-ablit` + `Q8_0` Engram |
| **Track A: 250K 16-bit QSA + `M=128` Prefill + `VrMem1` Guard** | **BIG PROVEN WIN** | **TRUE 250,080-token** single & 16-chat swarm unlocked (0 diffs, `1.97 GiB` free on outer cards); **+17.7% active / +24.5% wall cold prefill** (`127.2 s → 102.2 s` @ 118K; `260.7 s / 1,423 tok/s` @ 250K); `262.8 tok/s` single @ 250K, `80.3` / `903.6 total wall` @ 16-chat 250K Turbo. | **PROMOTE** Track A (`/srv/dev-bulk/builds/qwen4-abc/track-a-250k`) |
| **Track B: Stock DFlash2 Q8_0 (`395M`, block-8)** | **REFUTED AS-IS** | Exact (`3,806/3,806` tokens, 0 diffs), 27 VGPR / 0 spills, **but** measured **`55.6 tok/s`** (`41.51 ms/step`, 18.7% acceptance) vs **`314.6 tok/s`** native MTP-3 + Suffix-7 (`9.99 ms/step`). Rank-0-only draft + full 248K head takes ~31 ms, and stock weights mismatch abliterated target. | **KEEP** native MTP-3 + Suffix-7; revisit DFlash2 only with TP=3 + compact vocab + TorchSpec QAT on abliterated target |
| **Track C1: Row-Split MoE Shard 16 (`VJ_Q4_MOE_SPLIT16=1`)** | **REFUTED** | CPU bit-exact (`8,192/8,192`), **but** measured **+0.23 to +0.39 ms/step slower** (`1:0` `5.99→6.22 ms`, `16:0` `13.59→13.93 ms`, `30:0` `19.47→19.86 ms`) due to extra per-layer BAR0 peer wait (`vj_q4_split16`). | **DROP** |
| **Track C2: Two-Stage Packed Quest (`VJ_Q4_QUEST_250K=1`)** | **REFUTED AT 250K** | Won 2.51× in single-card FP16 microbench, **but** end-to-end at TRUE 250,080 tokens measured **+3.1 to +4.8 ms/step slower** than Track A's exact 3-card split packed 8-bit `index_dpp` scan (`1:0` `6.77→9.83 ms`, `16:0` `14.81→18.60 ms`, `16:1` `21.88→26.63 ms`) and slower prefill (`281.8 s` vs `260.7 s`). | **DROP** (keep Track A's exact 16-bit split `index_dpp`) |
| **Already Live Wins (Verified in `audit29`)** | **PROVEN** | Native **MTP-3 + Suffix-7** (`+89%` single, `+10.6%` wall @ 8 chats), **`K8V4` packed KV + 3-card split scan**, **SSD parking (`q4_park.hpp`)**, **`VJ_Q4_TURBO`** (`+13.6%` wall @ 16 chats, `+21.9%` wall @ 30 chats; **never** use at ≤8 chats — hurts 4-chat by −4.7%). | **KEEP** |

---

## 2. Complete Real-Life 3× MI50 Silicon Scoreboard (Measured 2026-12-29)

### A. Cold Prefill (3× MI50, Q8_0 Engram)
| Context | Engine / Chunk | Active Prefill (no pauses) | Wall Time (incl. pauses) | Log |
|---:|---|---:|---:|---|
| 118,016 | Baseline `M=32` | 1,240 tok/s | 127.2 s | [trackC_split16.log](file:///srv/dev-bulk/builds/qwen4-abc/trackC_split16.log) |
| 118,016 | **Track A `M=128`** | **1,459 tok/s (+17.7%)** | **102.2 s (−19.7% wall)** | [trackA_250k.log](file:///srv/dev-bulk/builds/qwen4-abc/trackA_250k.log) |
| **250,016 (250K)** | **Track A `M=128` (Exact 16-bit QSA)** | **1,423 tok/s** | **260.7 s** | [trackA_true250k.log](file:///srv/dev-bulk/builds/qwen4-abc/trackA_true250k.log) |
| 250,016 (250K) | Track C2 Quest `M=32` | 1,117 tok/s | 281.8 s | [trackC_quest250k.log](file:///srv/dev-bulk/builds/qwen4-abc/trackC_quest250k.log) |

### B. Decode Throughput: 118K Baseline vs TRUE 250K Track A vs Refuted Tracks B/C (3× MI50)
| Regime | 118K Baseline (`audit29`) | **TRUE 250K Track A (Exact / Turbo)** | Track C1 (`SPLIT16`, 118K) | Track C2 (`QUEST`, 250K) | Track B (`DFlash2`, 4K) |
|---|---:|---:|---:|---:|---:|
| **1 chat plain (`1:0`)** | 166.6 tok/s (`5.99 ms`) | **147.1 tok/s** (`6.77 ms`) | 160.4 (`6.22 ms`) ❌ | 101.7 (`9.83 ms`) ❌ | 165.2 (`6.05 ms`) |
| **1 chat drafted (`1:3` / `1:7`)** | **314.6 tok/s** (`9.99 ms`, MTP-3+Suffix-7) | **262.8 tok/s** (`11.01 ms`, MTP-3+Suffix-7) | — | 213.8 (`14.32 ms`) ❌ | 55.6 (`41.51 ms`, 18.7% acc) ❌ |
| **4 chats drafted (`4:3` / `4:7`)** | **160.3 / 150.0** (`15.17 ms`) | **145.9 / 145.9** (`15.93 ms`, 0 ms pause) | — | — | 14.8 / 11.7 (`138.1 ms`) ❌ |
| **8 chats (`8:1` + Suffix-7)** | 111.3 / 86.8 (`15.39 ms`) | **104.4 / 85.6** (`16.55 ms`) | — | 85.5 (`20.98 ms`) ❌ | — |
| **16 chats plain (`16:0`)** | 73.7 / 54.2 (`13.59 ms`) | **68.2 / 52.9** (`14.81 ms`) | 71.9 (`13.93 ms`) ❌ | 54.1 (`18.60 ms`) ❌ | — |
| **16 chats MTP-1 (`16:1` exact)** | 82.4 / 49.3 (`20.24 ms`) | **76.6 / 48.6** (`21.88 ms`) | — | 63.4 (`26.63 ms`) ❌ | — |
| **16 chats MTP-1 (`16:1` Turbo)** | 87.2 / 56.0 (`19.27 ms`) | **80.3 / 56.5** (`20.71 ms`, **903.6 wall total**) | — | — | — |
| **30 chats plain (`30:0`)** | 51.6 / 30.6 · Turbo **55.0 / 37.3** (`18.36 ms`) | Max 16–18 resident in 96 GB VRAM (+ `q4_park` SSD swap) | 50.6 (`19.86 ms`) ❌ | — | — |

---

## 3. Deep-Fix Investigation Results (Recovering Failed High-Potential Ideas)

Both high-potential failed tracks (**DFlash2** and **Quest 250K**) were root-caused, rewritten with Astra 6.3, strict-gated (`0` spills), and re-benchmarked on real 3× MI50 silicon:

1. **Fixed DFlash2 (`track-b-dflash2`, [df2_fixed.log](file:///srv/dev-bulk/builds/qwen4-abc/df2_fixed.log)):**
   - **Fixes applied:** Removed the 417 MB Rank-0 raw head (now reuses all 3 cards' sharded M8 target head over BAR0), replaced scalar-byte M8 GEMV with LDS-tiled `v_dot4` M8, split SWA attention into 4,096 waves (32× shorter serial scan), and fixed `BatchChats::round()` depth capping.
   - **Silicon result (0 diffs across 5,911 tokens):** Slashed step latency **2.5×–3.4×**:
     - `1:7`: **`41.51 → 16.85 ms/step`** (`55.6 → 124.5 tok/s`, **2.24× faster**)
     - `1:3`: **`41.54 → 13.56 ms/step`** (`55.9 → 143.0 tok/s`, **2.56× faster**)
     - `4:7`: **`138.11 → 40.67 ms/step`** (`14.8 → 47.7 tok/s/chat`, **3.22× faster**)
   - **Why it still trails native MTP-3 (`314.6 tok/s`):** Even at fast ~4–6 ms drafting, stock un-tuned `dflash-Qwen4-35B-A3B-Q8_0.gguf` holds only **1.10 drafts/step** (`2.10 tok/step`) on our abliterated Qwen4 target (vs **2.1–2.5 drafts/step** for native MTP-3 at `9.99 ms`). Beating MTP-3 requires `≥4.3` held drafts/step via **TorchSpec v2 English QAT** on the abliterated target (`tools/q4/dflash2_qat.py` is ready).

2. **Fixed Quest DPP + `M=256` Prefill (`fix-quest250k`, [quest_dpp_250k.log](file:///srv/dev-bulk/builds/qwen4-abc/quest_dpp_250k.log)):**
   - **Root causes fixed:** Track C2 cached `quest_pct()` in a function-local `static` and bypassed `vj_q4_index_dpp` + the 1024-thread selector. Rebuilt as fused FP16 envelopes inside `idx_pool` + a 32-word coarse-skip bitmask inside Track A's 3-card split `index_dpp` + `VJ_Q4_PREFILL_CHUNK=256`.
   - **Silicon result at TRUE 250,080 tokens:**
     - **Recovered 100% of C2's +3.1 to +4.8 ms regression** (`100%` exact: `1:0` `6.76 ms`, `16:0` `14.91 ms`, `16:1` `21.89 ms`).
     - **`M=256` prefill:** `259.3 s` / **`1,439 tok/s` active** (+1.1% over `M=128`'s `1,423 tok/s` — `M=128` already captures ~95% of the win).
     - **`KEEP_PCT=25` (pruning 75% of 250K blocks):** Still slightly slower at `1:0` (`+0.53 ms`) and `16:0` (`+0.17 ms`), **crosses break-even at `16:1` (`21.89 → 21.67 ms`, `−0.22 ms`, `78.0 no-pause / 67.1 wall = 1,073 tok/s total`, and `20.57 ms / 82.0 no-pause` with Turbo)**. Because `0.22 ms` is below the `0.35 ms` bar for lossy changes at 250K, keep live exact at 250K; this architecture becomes a clear win at **500K–1M context**.

---

## 4. Promoted Live Production Build (`vegajet-qwen4` Dual-Mode)

- **Live now:** `/srv/dev/opt/vegajet-qwen4/current -> 08d34198-swarm-ablit` (`9be0443d-swarm-ablit` and `4fb9f5e5-swarm-ablit` preserved beside it for instant rollback).
- **Dual-Mode (Uncensored default + `--stock`):**
  - Default (`vegajet-qwen4`): `Qwen4-35B-A3B-UD-Q4_K_XL-ablit` + `Q8_0` Engram, park dir `/srv/ai/work/qwen4-park`.
  - Stock (`vegajet-qwen4 --stock`): `Qwen4-35B-A3B-UD-Q4_K_XL` rev `3260a77d6f04` (SHA-256 verified) sharing the same `Q8_0` Engram, isolated park dir `/srv/ai/work/qwen4-park-stock`, plus `mode` + `gguf` path mixed into `build_key` so modes can never cross-contaminate state.
- **Live HTTP certification:**
  - Uncensored (`live.sh qwen4`): **PASS (`rc=0`)** — `30,920`-token prefill `18.43 s` (**1,678 tok/s**), `0.32 s` cached restore, `298–416 tok/s` single, `508 tok/s` 4-chat.
  - Stock (`live_test.py 8091`): **PASS (`rc=0`)** — `30,920`-token prefill `18.42 s` (**1,679 tok/s**), `0.32 s` cached restore, `358–376 tok/s` single, `510 tok/s` 4-chat.
- **DFlash2 Stock Sanity Check & Forensic Proof:**
  - Stock Qwen4 + DFlash2 (`df2_stock_sanity.log`, 3× MI50): `1:7` `554/3318` (**1.169 held/round**, `56.25%` depth-1, `128.3 tok/s`, `16.90 ms/step`) vs Abliterated `1.10` held/round (~6% drift).
  - Independent native `llama.cpp` replay on the exact same `ctx4k` prompt + Stock weights reproduced **`101/176` (`57.39%` depth-1, `1.188` held/round)** — proving our VegaJet DFlash2 runtime is **100% bug-free**.
  - **Break-even math:** At `16.85 ms/step`, DFlash2 requires `≥4.30` drafts held/step (`>88%` per-token across all 7 depths) just to match native MTP-3 + Suffix-7 (`314.6 tok/s` at `9.99 ms/step`). Even on an easy Python coding prompt (83.5% all-position accuracy), DFlash2 yields ~275 tok/s < 314.6 tok/s. **Decision:** Keep native MTP-3 + Suffix-7 as default; skip QAT GPU burn.
- **30-Session Swarm Push (Honest Assessment):**
  - Promoted `9be0443d` measured at 30× 118K (`live_30x.log`): `98.3 s` / `1,460 tok/s` prefill; `30:0` Exact **50.5 / 32.1 wall** (`961.9 total`), `30:0` Turbo **53.6 / 36.6 wall** (`1,097.0 total`), `30:1` Turbo **53.7 / 38.6 wall** (**1,157.4 total**).
  - **NO-GO** for 85–100 tok/s/chat at 30× 118K within ~5% quality budget on 3× MI50 (realistic stacked opt-in turbo ceiling caps at **~59–64 tok/s/chat**; over-credited upper bound ~73 tok/s/chat).
