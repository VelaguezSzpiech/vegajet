# VegaJet Qwen4-35B-A3B · 3× MI50 · 262,144-token audit

**Today: zero 250K sessions. After widening QSA: budget for 16 resident chats with server defaults, 18 without prefix snapshots.**
These are conditional memory limits, not tested capacities. The outer cards fill first; 30 cannot fit even without weights.
The biggest demonstrated prefill penalty is time paused. Decode still scans the entire index, not the entire KV cache.
Read-only source/log audit; no GPU measurements. “250K” means 262,144 allocated positions, not that many prompt tokens plus output.

## 1 · Exact incremental cache allocation

`shared/tools/q4/q4_runtime.hpp:454–525` (`alloc_full_cache`, `take_caches`, `chat_bytes`, `check_fit`), `q4_attn.hpp:49–94`,
`shared/ops/kernels/q4/q4_abi{,_attn}.hpp`. TP3, packed, KV split, scan split, PLE + MTP present, no optional HEAD_SPLIT.
Bytes per provisioned slot (including rollback and GDN policy storage, excluding fixed scratch, weights and allocator rounding):

| Configuration | N | Card 0 | Card 1 | Card 2 |
|---|---:|---:|---:|---:|
| Server, DEFER=1, HALF=1 | 122,880 | 630,476,352 | 88,078,208 | 630,476,352 |
| Same, projected layout | 262,144 | 1,299,918,400 | 134,035,328 | 1,299,918,400 |
| Only the four requested flags, DEFER absent | 122,880 | 619,709,952 | 75,158,528 | 619,709,952 |
| Same, projected layout | 262,144 | 1,289,152,000 | 121,115,648 | 1,289,152,000 |

- KV split makes V-head counts `v=(10,12,10)`, QK=v/2. Thirty linear layers cost `30v × 93,312` bytes:
  per head `(4+11)×256×4` conv + snapshot, `128²×4` state, `16×(64+128+2)×4` pending K/V/gates.
  PLE adds `26×8192×4 = 851,968`. DEFER adds `30v × (780×4 + 32,768)` with HALF present.
- HALF **adds** a second matrix, never replaces FP32. Without DEFER it does nothing. Allocation tests `getenv`, so even
  HALF="0" reserves it in normal serving. `vj_q4_serve.cpp:32–49` sets HALF=1 only in turbo, also reducing attention to 512;
  the 2,048-token exact path allocates the same bytes. Disabling drafts alone does not remove `cfg.has_mtp` storage.
- Outer cards each add `11 × (16,384 + 437N)` (10 trunk + MTP; 64×256 raw ring, K260 + V144 + pooled index 132/4).
  Middle adds `10 × (16,384 + 33N)`; no MTP index or KV. Formulas assume N divisible by four.

**Admission arithmetic.** For post-weight/scratch free bytes F on each rank, take the minimum over ranks of
`floor((F − 536,870,912 − saved_bytes) / chat_bytes)`, capped at 30. Default `--cache-gb 3` reserves 3,000,000,000 **per card**.
At 250K, 16/17 need 22.6643/23.8749 GiB free on each outer card; 16 need only 5.2912 GiB on card 1.
Historical `/srv/dev-bulk/builds/qwen4-swarm/shared/{refuse,pair}.log`: 23.189 GiB on 0 at 122,880; 23.242/21.969/23.242
at 8,192. These older logs used a smaller reserve; applying today's check gives **16**, or **18** with `--cache-gb 0`.
No exact future free-memory reading exists. At 30 the outer caches alone need 36.32 GiB **each**. SSD parking (`q4_park.hpp`)
restores saved spans, not live paged attention; it cannot increase active slots. Shared prefixes save compute, not slot allocation.

**Blocking changes before any run:**
1. `vj_q4_serve.cpp:114,389–391`: 122,880 context, 30 chats; generation fit reserves eight positions. At the proposed cap
   prompt + generation must fit 262,136. `q4_runtime.hpp:674,692` separately rejects >131,072 in both initializers.
2. `kQsaMaxBlocks=32,768` must cover 65,536. Change all score strides and rebuild host/device together. The aliased
   `attn_partial` already has 16×32×256 = 131,072 floats/row; the **logical stride** is too small, not the backing allocation.
3. `vj_q4_attn.hip:494–580` and `vj_q4_full_attn.hip:442` wide selection cover 1,024×32 candidates. Widen masks or merge
   tiles with global tie ordering. `vj_q4_scan.hip:19–50` packs two **15-bit** IDs; use two 16-bit IDs under the 32-bit tag.
   Test IDs 32,767/32,768/65,535, equal scores, partial pools, draft rollback and park/restore. Do not just raise the CLI limit.

## 2 · Cold prefill: single and swarm

`HANDOFF.md:27–28`: first HTTP read at 118K **160–180 s (656–738 tok/s)**. `swarm/log/mix2.log` separates one historical
118,016-token shared-start build: **170.9 s wall, 1,222 tok/s excluding heat pauses** → 96.6 s active, 74.3 s paused (43%).
That is not a timing breakdown of the HTTP run. The fan mapping subsequently changed (HANDOFF); do not assume that pause duty today.
The 0.4 s `cert1` shared start in `swarm/mri/prefill.csv` is reuse, not fresh inference.

- `q4_batch.hpp:53–54` → `q4_cache.hpp:148–224`: restore longest prefix, then **one SID**, ≤32 contiguous tokens, stop at
  snapshot/park boundaries. `step_batch(b,last)` runs all 40 layers, logits only at end; optional shifted `mtp_step_batch`
  refreshes draft state. Other chats get decode rounds between chunks, not a joint 4/8/16-prompt GEMM. 3,688 → 8,192 chunks.
- `q4_runtime.hpp:2196–2299`: CPU history → 16 PLE row IDs/token, request/read pages + token embedding, worker pool and
  next-batch gather overlap. GPU PLE projections/convolution remain. Cold page faults can stall; no evidence host lookup dominates.
- `:1989–2010`, `vj_q4_lin_attn.hip:53,503,618`: multi-token conv → split GDN → norm. Parallel heads/state stripes,
  **serial token recurrence inside each stripe**, not one launch/token and not WY. HALF/deferred plain decode is not this path.
- `:1329–1410`, `vj_q4_moe_grp.hip:253–260,802`: top-8/256 + shared, grouped task plans, tiled MOE8/stream when eligible,
  grouped four-input fallback. Neither 32 independent GEMVs nor a large dense GEMM. Uniform routing averages 1/4/8 routed
  rows per expert at M=32/128/256; larger windows improve weight reuse only if planning spans those rows.
- `:1614–1667,1894,2291`: packed DPP/blocks scan + radix select per causal query, **not** unpacked `qsa_prefill`.
  Above 512 complete pools, ten trunk layers examine ~`10N²/8` pool entries: 17.40B → 85.89B (4.94×), 2.30 → 11.34 TB
  logical index reads before reuse, excluding MTP. Selected attention, GDN and experts are linear after the budget fills.

**How much faster?** `swarm/mri/trace_parts.csv` short prefill (2.5K, drafts=−1) sums to 25.07 ms critical per batch:
router+expert up/down 8.90 ms, two exchanges 4.25 ms, conv+state+norm 1.63 ms (state 0.754), scan+select 0.048 ms.
Not a long-prefill profile. Even deleting GDN state gives only 1.031× there. Halving router/experts and exchanges plus
tripling conv/state/norm gives **1.44×** on that mix. WY changes FP reduction order; validate against the exact engine.
Prioritize tiled packed int8 `v_dot4`/FP16 vector math (gfx906 lacks MFMA), fused exchange, and reuse each pooled key across
causal queries while preserving per-row scores. M128/256 reduces chunk count 4×/8×, not arithmetic. Requires new prefill path:
`:2239` enforces 32, 64 draft rows are not prefill, raw ring 64 would wrap before pooling, GDN LDS assumes ≤64, and
560 MoE tasks, plan windows, AR cells, PLE and MTP buffers need resizing or safe subtiles.

**Planning sensitivity, not a benchmark:** if scan/selection is fraction f of 118K time, `T250/T118 ≈ 2.22(1+1.22f)`.
For f=10%, 170.9 s → **426 s** at unchanged pause ratio (~241 s active). Speeding linear work 1.44× and quadratic work 2×
gives ~**280 s** (1.52×). At baseline 426 s, unrelated cold prompts at 4/8/16/30 cost ~28/57/114/213 min serially,
before competing decode; 30 requires waves. For common starts, compute once and restore, then pay only suffix work and copies.

## 3 · Decode: plain steps, no drafts

`swarm/mri/trace_parts.csv` critical-path scan, ten layers; source TRACE ctx=118,082. Projection multiplies by
65,536/29,520 = 2.220. **Not measured**; fixed launch costs, changed selector and synchronization can shift results.

| Chats | 118K scan ms | 250K same trace ms | 250K estimate with 47% split: outer / middle ms |
|---:|---:|---:|---:|
| 1 | 0.1166 | 0.259 | 0.259 / — |
| 4 | 0.4109 | 0.912 | ~0.16 / 0.29 |
| 8 | 0.7700 | 1.709 | ~0.32 / 0.57 |
| 16 | 0.2859 | 0.635 | 0.635 / 1.115 |
| 30 | 0.5147 | 1.143 | 1.143 / 1.868 (capacity hypothetical) |

The 4/8 traces (`mri_long`) have zero card-1 scan; **do not infer an 8→16 speedup**. `q4_scan.hpp` maps 1 to 47%,
M≥4 splits rows 1/2/1, 2/4/2, 4/8/4, 8/14/8. Small split estimates scale the 16-chat per-row times (optimistic at low occupancy).
M=1 scans twice in parallel on outer cards. MRI attributes the longest attention segment's rank, not max scan in isolation;
card 1 overlaps outer KV work. Draft checks add query rows and draft scans; e.g. 8×2 measured 0.367 ms → ~0.814 ms/round.

At 250K each query reads 86.51 MB of pooled keys across ten layers per scanning copy. Selection also walks O(N) scores;
1-chat 0.259 ms at 118K → ~0.575 ms if proportional. Scores/values still gather at most 2,048 + 3 positions (512 + 3 turbo),
~8.27 MB unique packed KV per outer card/chat across ten layers before rereads. Locality may worsen, not a 2.22× KV sweep.
Holding other work fixed, HANDOFF warm exact 1×1 **6.09 → ~6.55 ms**, 16×1 **13.67 → ~14.33 ms**, 30×1 **19.41 → ~20.36 ms**
(scan and select scaled only; mixed-run sensitivity, no heat pauses). GDN, MoE, head and communication volume are context-flat.

**Quest: not a demonstrated major decode win.** Even free scan saves ~4–6% of those steps; free scan + select ~8–13%.
`vegajet-spine/kernels/coarse_fine_indexer.hip` supplies FP16 single-query bounds and fine dots, not candidate selection or
Q4's sum of four rectified scaled dots (`vj_q4_attn.hip:400–410`). For 64 pooled keys/group, shared FP16 envelopes cost
512/(64×132)=6.1% of scan bytes; retaining 25% with packed fine keys gives at best 3.2× less key traffic, not step speed.
Exact pruning needs conservative per-head bounds including rounding, a proven kth cutoff and tie handling; loose envelopes
can retain everything. Fixed shortlists are approximate. Test survivor fraction and end-to-end cold prefill first: quadratic
work there is the stronger opportunity. No 250K recall, latency or exactness result follows from the 118K logs.
