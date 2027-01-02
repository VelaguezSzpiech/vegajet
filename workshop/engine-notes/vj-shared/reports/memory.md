# Shared card-memory planner: what it must compute (research, 2026-12-28)

No card was touched and no engine was run. Four Sonnet subagents read one engine each. I spot-checked
only a few of their citations and recomputed the DeepSeek errors; treat the other file:line numbers as
unverified. **M** = measured (existing log), **C** = computed from source formulas, **G** = guess.
Error = (predicted - measured) / measured.

## 1. Totals per card

| Engine, configuration | Formula total C | Measured M | Error | What the comparison really tests |
|---|---|---|---|---|
| Hy4.1, 1M, q5, drafts, 1 session | 30822 MiB | 30852 MiB (x3 cards), driver peak | -0.10% | arena policy + fixed extras; arena contains hand-counted constants |
| Hy4.1, 32K, q8 | 25990 MiB | 26014-26020 MiB | -0.09..-0.12% | same |
| DeepSeek, 1M, spec, 64 / 188 slots | 32.909 / 33.217 GB (big block only) | 33.028 / 33.334 GB | -0.36 / -0.35% | block = engine's own number; +110 MB extras not added |
| DeepSeek, 1M, chat, 36 / 140 slots | block + 542 MB tiles | 33.440 / 33.727 GB | -0.35 / -0.36% | (block alone: -1.97%) |
| Nano, 10 x 250,880, MTP, cards 0/1/2 | 27.88 / 27.86 / 27.50 GiB | 28.35 / 28.32 / 27.80 GiB | -1.7 / -1.6 / -1.1% | weights taken from a plan table, not recomputed; no driver term |
| Qwen4, 30 chats, 122,880, vs engine counter | 26.447 / 26.496 / 26.771 GiB | 26.45 / 26.50 / 26.77 (card 0) | 0.00..0.02% | formulas vs the engine's own requested bytes only |
| Qwen4, same, vs card usage (card 0 / card 1) | 26.45 / 12.64 GiB | 27.16 / 13.21 GiB | -2.6 / -4.4% | usage DERIVED = 31.984 GiB capacity - logged free (M) |

Logs: Hy4.1 `hy41-flash/spd/work/cards/M2-deep.log:797`, `A-deep.log`, `A-short-01.log`. DeepSeek
`ds41-iq1m/clrace3/work/cards/slots1mb.log:23-32,769`, `words1m.log`, `main/work/cards/far1m_two.log`,
`clctx/work/cards/cs2_auto.log`. Nano `builds/m5n/release/work/goal130/live/final.log`, `final.jsonl`,
`builds/m5n/HANDOFF.md:13,36`. Qwen4 `qwen4-race/swarm/log/ablit1.log:21-24`, `cert1.log:6`, `cert2.log:7`.

## 2. Allocation classes, sizing and fit rule

### Hy4.1 (`hy41-flash/prod/src`)
- One arena per card in 512 MiB buffer objects (`core/kfd_runtime.cpp:811-870`), sub-allocated at 256 B.
  The driver is charged the whole arena.
- Arena: `tools/hy41_engine.cpp:341-357` (max weights + 0.6 + 1.25 draft + 0.45 Q8 draft + 0.25 spec,
  plus far cache, capped 30.05 GiB).
- 1M, MiB/card: arena 30772 = weights 23531/23468/23447, decode+draft buffers 1066/1066/1057 (hardcoded
  table `:80`), KV/index 5764 (`core/hy41_step.hpp:46`, `core/hy41_far.hpp:18-30`), prefill 166, spare.
- Outside: kernarg 16, mailboxes 16, inboxes about 11, code at most 7 (G).
- Fit: `core/hy41_room.hpp:13-32` (200 MiB spare in arena); `core/host_preflight.cpp:107-193`
  (arena <= capacity - 1 GiB and fits free VRAM). About 25-30 MiB driver residual unexplained.

### DeepSeek IQ1_S (parked staging tree `main/work/staging`; `main/src` lacks split/auto slots)
- One 2 MiB-aligned block, same size on all cards: dense 2.59/2.19/2.59 GB, resident experts 26.61 GB,
  expert slots (4,546,560 B x N, default 36), KV 0.933 GB (sized for 1M, not the request;
  `core/offload/ram_engine.hpp:223`), draft 2,480,930,816 B.
- Outside: tiles 542 MB (chat, `core/ds41_iq1m_tile.hpp:158`), mailbox 16 MiB, kernarg 16 MiB, scratch,
  flow workspace, CSA ring 2.7 MB, code about 3.3 MB.
- Fit: card limit default 30.2 / max 31.5 GiB (`ram_engine.hpp:26,59`), `arena+outside <= limit`
  (`tools/iq_prefill_decode.cpp:1093`), 1 GiB runtime admission (`core/host_preflight.cpp:125`), auto slot
  count = largest that passes (`ram_engine.hpp:93`). About 22 MB unexplained on card 1 (G: page tables).
- Its older `build_plan` (`core/ds41_iq1m_plan.cpp:62`) is off by -6 to -7% (no draft).

### Qwen4 (paths in `qwen4-race/swarm-attn/tools`, not the two paths in the request; the subagent
says the runtime matches `lanes/mix`; `swarm/vj_q4_swarm.cpp` has no `alloc` calls)
- Weights sliced per shard (`q4/q4_gguf_load.hpp:712-977`), draft layer and head, attention cache per
  chat and position (`q4_runtime.hpp:452-468`), linear state per chat (`:570-590`), state records and
  16-bit half cells (`q4_attn.hpp:78,87`; half cells are allocated even with `VJ_Q4_GDN_HALF=0`),
  scratch (`q4_runtime.hpp:473-556`), exchange (`:557-569`), kernarg 2x8 MiB, prefix cache slots
  (`q4_cache.hpp:22-31`), pinned cache nodes outside the budget, 0.03 GiB of never-freed temporaries.
- Fit: none for card memory; allocation failure ends the process. Only limits on context and chats.
- Unseen by the engine at 30 chats: about 0.72 GiB cards 0/2, 0.58 card 1 (DERIVED; cause unknown).

### Nano (`builds/m5n/release/src/tools/m5n`)
- Weights 17.6-18.0 GiB, KV 8 x 2,508,800 rows x 400 B = 7.48, index keys 1.27, GDP rings 0.68,
  exchange 0.135, scratch about 0.14, prefix checkpoints 0.116 (allocated after the printed total),
  draft 0.03.
- Fit: none up front (`m5n_hsa.hpp:150` dies). Context fixed at capacity/lanes, at most 10 lanes
  (`vj_m5n_engine.cpp:3837,3884,3989`). Only the non-resident prompt cache sizes itself
  (`m5n_cache_engine.inc:26-50`). The 30.2 GiB ceiling is in the test sampler, not the engine.
- Unseen by the engine: 0.55 / 0.52 / 0.37 GiB (M minus C; cause unknown).

## 3. The existing generic planner (`builds/vj-shared/src/core`)
- `capacity_plan.hpp` `CapacityInput` covers: model bytes, dense bytes, per-expert bytes and traffic,
  one lumped reserve per card, host RAM and its reserve, stream window/row, disk allowed, RAM/disk speed.
  Card capacity and bandwidth come from `HwProfile`.
- Its only non-test caller, `runtime_adapter.cpp:303-311`, feeds it **dummy values** (4 GiB dense, two
  2 GiB experts, 2 GiB reserve).
- It splits dense weights by card bandwidth. The engines have their own shard tables.
- `universal_executor.cpp:177-191` subtracts `headroom::context_reserve` (`vram_headroom.cpp`): FP16
  K/V, generic GDN state, scratch fixed at 1 GiB. It does not describe any of the four engines' layouts
  (for example Nano rows are 400 B). Capacity comparisons against it were not computed.
- `quant_repacker.hpp` `VramBudgetPlanner` chooses formats under budget - reserve. Only signatures read.

Missing inputs:
1. Named allocations per card and class (context, state, scratch, exchange, code, draft, slots).
2. Fixed per-card weight bytes from the engine's shard table and on-card formats.
3. Pools: whole-reserved arena vs separate buffers; sub-alignment, buffer rounding, chunk size.
4. Driver memory the engine never sees, per engine and card, with its source (M or G).
5. Card limit and minimum free, separate from physical capacity; other users' current usage.
6. Workload: context, sessions, rows/batch, draft on/off, cache encoding and feature switches.
7. Elastic items (expert slots, prefix cache) with unit size and minimum/maximum.
8. Late and temporary allocations (checkpoints, pinned nodes, load-time peak).

## 4. Smallest interface change (sketch, not compiled)

```cpp
enum class MemClass : uint8_t { Weights, Draft, Context, State, Scratch, Exchange, Code, Cache, Driver };
struct CardClaim {              // emitted by the engine's own sizing code (dry run)
    MemClass cls;
    std::string name;
    std::vector<uint64_t> bytes; // per rank, after sub-allocation alignment
    int pool = -1;               // -1 = own buffer object
    bool measured = false;       // driver terms: measured or assumed
};
struct CardPool { std::vector<uint64_t> reserved; };   // arena charged whole; claims must fit inside
struct ElasticClaim { std::string name; std::vector<uint64_t> unit; uint32_t min = 0, max = 0; int pool = -1; };

struct CapacityInput { /* existing fields */
    std::vector<CardClaim> claims;
    std::vector<CardPool> pools;
    std::vector<ElasticClaim> elastic;
    std::vector<uint64_t> card_limit;  // policy limit per rank
    uint64_t buffer_round = 4096, min_free = 0;
};
struct CapacityPlan { /* existing fields */
    std::vector<uint64_t> rank_total_bytes, rank_free_bytes;
    std::vector<uint32_t> elastic_count;
};
```
`capacity_plan` must also accept `model_bytes == 0` when weights arrive as claims (today it refuses).
Total per card = sum of pool reservations + rounded unpooled claims (including Driver). Refuse if a
pool overflows or total > card_limit - min_free.

## 5. Verdict
Worth building, as a **shared ledger and fit check**, not as a planner that re-derives engine formulas.
Sizes depend on build flags, hand-counted tables and repacked formats; copies would drift. Each engine
should list its own claims before allocating (Qwen4 and Nano have no fit check today and would gain most).

2% is plausible but not proven. Hy4.1 and DeepSeek are within 0.4% where an arena holds nearly all.
Nano is within 1.7% without a driver term. Qwen4 is outside 2% against card usage without one; adding the
0.6-0.75 GiB fitted from the same logs would be circular until checked on another configuration.
2% of a card is about 0.6 GiB, larger than some engines' margins (DeepSeek keeps 64 MiB), so fit
decisions need exact claims plus a measured driver term, not a 2% estimate.

Not found: a multi-session Hy4.1 run; DeepSeek totals without drafts; a second Nano context/slot count;
Qwen4 card 1/2 "all buffers"; any idle driver-overhead measurement for Hy4.1, Qwen4 or Nano (DeepSeek
logged 21 MB); load-time peak memory; the driver's real allocation granularity.

To validate (needs card time, not done): log driver `mem_info_vram_used` before load, after load and at
peak, at two contexts per engine.
