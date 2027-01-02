# DS4.1 Flash 1214 — TP3 verify packet audit and opt-in reduction

**The 351 × M + 471 interpretation is wrong. The 13–15 ms goal is not demonstrated.** The line counts a setup compatibility probe, not the queue. At pos 32, the actual default **mock** M6 forward stream has **778**, not 2,577, dispatches/rank. The candidate has **633** (629 at M4), including raw embedding/Engram decode. Only two sites still loop over tokens. With the existing replicated Engram alternative the same patch reaches **zero** scalar sites and **621** forward packets at both widths, but reads more weights and needs more VRAM. I would test **sharded M4 first**, and keep Raw as the control on general prose.

## Evidence and limits

- Work directory: `/srv/dev-bulk/vj-ds41-swarm/w75_astra_verify_sub14ms_crush`. Snapshot of the dirty checkout (HEAD `df41fc7a4126dfd6ebb8e08fce09f70786cbd05a`), including untracked files. Incorporated the concurrent prefill-only changes in `core/{vm_engine.cpp,vm_lower_ds41.cpp,ds41_prefill_trunk.hpp}` before the final patch check. No edits to the shared checkout or models. CPU, offline compilers and Python only.
- `probe.cpp` uses the real pack planner, token plan, `VmEngine::create` and `prefill_chunk(..., preds, save_verify_snaps=true, ...)` via a TP3 `MockBackend`, 60 CUs, mock peer buffers, context 1024, M=4 or 6. Base `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d`, matching 128-expert MTP overlay and 32K shortlist, DSpark straight proposal and real Engram inputs. `run.sh` records the settings. Capacity and requested row count are both set to M. The M6 plan matches the live **675 / 351 / 471** and **30,491,136 / 30,327,296 / 30,489,600** value bytes exactly; M4 is **673 / 351 / 471**, **29,023,232 / 28,859,392 / 29,022,208**. The wider mock arena (40 GiB, virtual) is not a VRAM fit test.
- Sizing mode (`upload_weights=false`), not a 94 GB materialization. As in the existing packet fixture, read all 40 router matrices, check every FP32 low half is zero and model the loader's BF16 router ABI. Mock handles, no ELF execution, dummy readback, no real routing, no model-token or hardware timing claim. Sizing mode does not perform the upload-time RMS absorption. Packet captures are **the mock schedule**, not proof of what ran in an earlier process. The live log `../w74_live/mtp128_30p8g_server.log` confirms SOL selection, dual BAR, module hashes and the setup probe; it lacks a runtime packet/fence census, route IDs, full env and per-width latency. The supplied 35.2 ms is an anchor, not measured here; a cap of 6 does not imply every pass used 6 rows.

## What the log counts

`core/vm_engine.cpp` around 11180–11310 in the patched snapshot calls the scalar packer **once at row 0 in probe mode** unless a dedicated dense, WO-A, K7 or screened-head case wins. The log now says setup probe. `VJ_DS41_VERIFY_MICRO_AUDIT=1` also reports each probe contribution and the true uncached expansions. See `logs/probe{4,6}.tsv` for **every** standalone index/layer/symbol and disposition; `logs/breakdown{4,6}.txt` gives multiplicities and contributions. Draft-only straight rows are skipped (53/55); 40 separate DOWN sites are accounted for by their GU partner. 580 probe contributors remain.

| Setup single-row tags | Steps | Actual handling |
|---|---:|---|
| `csa_attn`, `csa_rope_ring_fused` | 40 + 40 | macro attention and Q-B/RoPE/ring chain, split/reduce past window |
| `hc_pre_fused`, `hc_boundary_fused` | 40 + 40 | PMC pre/HC and split V5 AR |
| `router_logits`, `router` | 40 + 40 | 40 macro routers, not 80 × M |
| `rms_quant_pair`, `rms_quant`, `quant_f32` | 40 + 4 + 4 | 44 micro RMS + 4 micro aux |
| `csa_fp4`, `csa_pool`, `csa_score`, `csa_select` | 16 + 4 + 8 + 8 | native indexer; short windows omit query-side work |
| `engram`, `hc_pre`, `head` | 2 + 1 + 1 | local Engram, final HC, batched head prep/project |
| `mtp_main_tap`, `mtp_seed_quant`, `mtp_main_proj`, `mtp_main_kv`, `mtp_seed_norm` | 3 + 4 + 1 + 3 + 4 | **scalar before**; packed after |
| `csa_rope`, `ring_fuse` | 3 + 3 | **scalar before**; three fused seed ring writers after |
| `engram_kv_gather` | 2 | **scalar on sharded plan**; private epoch per token |
| **Total** | **351** | **23 actual scalar sites → 2** |

**471 setup M-row steps:** 40 GU/DOWN pairs × 5 = 200; trunk B 48 × 1 + 42 × 2, ultra 4 × 1, SK 15 × 1, dual 40 × 1 = 191; 40 WO-A × 2 = 80. The new combine removes 40 at probe time too (431); not a prediction of runtime packets. Runtime `plan_native_steps`, `plan_attn_steps`, `emit_range` and `token_inner` in `VmEngine::prefill_chunk` apply further promotions, pair coverage and macro folds; `core/ds41_dispatch_hot.cpp` supplies the packers. Warm full-template hits bypass those loops, not the GPU work. An empty uncached histogram on a hit is **not** zero scalar packets.

## Forward packets per rank

All ranks checked. **Default** = promoted verify settings with DSpark as above. **Armed** adds `VJ_AQL_VERIFY_BAR0_AGENT=1 VJ_DS41_VERIFY_ZERO_HOST=1`, no new optimizations. **Candidate** adds the three new switches below. **Replicated** also sets `VJ_DS41_SHARD_ENGRAM_KV=0` before planning. No MRI stamp packets. `logs/hist{4,6}.tsv` has every runtime symbol. `logs/{base,armed,after,replicated}{4,6}.{err,out}` include probe logs, exact grids, kernargs and per-rank summaries. The CPU policy counts assume UC peer transport and standard fence options.

| M | pos0 | default | armed | candidate | replicated |
|---:|---:|---:|---:|---:|---:|
| 4 | 32 | 732 | 735 | **629** | 621 |
| 4 | 130 | 784 | 787 | **669** | 661 |
| 4 | 520 | 824 | 827 | **709** | 701 |
| 6 | 32 | 778 | 781 | **633** | 621 |
| 6 | 130 | 836 | 839 | **673** | 661 |
| 6 | 520 | 876 | 879 | **713** | 701 |

- Short sharded armed → candidate: `21M` seed packets become 18, plus 40 fewer DOWN combines: **−106 / −148**. Long adds 40 split-KV packets and previously 3M seed snapshot copies (now in-kernel); a straddling window only saves overwritten rows. `SKIP_IDX_SHORT` is promoted by default. Last token <512 eliminates 8 each of IQ, IW, query FP4, score and select = **40**. End at 511 vs crossing it was exercised. The `_m12` indexer names are shared symbols, not evidence that 12 rows ran.
- **80 actual FP16 ARs** (40 attention + 40 FFN) before and after, 40 tiles × 256 threads each. Add 2M 34-tile FP32 Engram gathers and one head exchange: **89/93** BAR0 collectives, or 81 replicated. No collective deleted by fusing DOWN. The scalar gather mailbox only has two alternating banks, not M simultaneous rows. Do not change grid Y or skip the gather on a sharded plan. Replication adds **170,287,104 B/rank** on rank 0 to the weight budget, also changes decode, and the 30.8 GiB fit is unproven.
- **Default:** 89/93 SYSTEM acquire+release dispatch pairs (178/186 individual scopes), one chunk. **Armed:** zero SYSTEM dispatch scopes, **three chunks and three completion waits per rank**. **Candidate:** zero SYSTEM dispatch scopes, **one chunk and one wait per rank**. `ZERO_HOST` and verify BAR0 AGENT are **not** promoted by `core/ds41_defaults.hpp`; raw AGENT is a different toggle. `core/kfd_aql.hpp::assign_aql_verify_fences` was applied to the captured flags. Real strict prebuilt/fallback paths require UC on all ranks and `PeerBarP2P`; the closing `BARRIER_AND` stays SYSTEM/SYSTEM. Never infer zero host synchronization. The uninstrumented server log cannot establish whether these options were set. Verify on the coordinator with `VJ_AQL_FENCE_REPORT=1`, `VJ_DS41_VERIFY_MICRO_AUDIT=1`, separate timing runs without stamps.
- Raw BF16 seed + two raw Engram decoders add three packets. Upload calls per rank stay at three; logical bytes in the mock drop **524,352 → 91,648** and **786,528 → 137,472**. Rank 0 still downloads twice; peers once. `zero_host ? false : batch_ready()` forces two intermediate Engram cuts even for ready inputs. One-submit gathers before launch, sacrificing possible overlap on cold misses. It retains all preflight, publication, completion and readback. The real `verify` wrapper additionally may undo rejected circular writes via a separate copy batch and wait. **Not in the forward counts**: for each rejected position p add one copy per `ds41_undo` entry with `p >= slots` (including 43 ring sites at p≥128, plus eligible compressor pools). No draft, rejection, accept or sampling time is counted here.

## Patch and A/B procedure

`verify_sub14ms.patch` is relative to the **working tree**, not clean HEAD. Apply to a private matching checkout, rebuild host and gated object, update the deployment manifest with the one entry in `hsaco/SHA256SUMS` (do not replace the full manifest). Restart with fresh module metadata, check loaded hash including bundle/`_nolicm` precedence. Explicit opt-ins only; turn them off to revert.

```sh
export VEGAJET_DS41_VERIFY=4     # repeat with 6, same workload and draft configuration
export VJ_AQL_VERIFY_BAR0_AGENT=1 VJ_DS41_VERIFY_ZERO_HOST=1
export VJ_DS41_VERIFY_COMPACT_SEED=1 VJ_DS41_VERIFY_COMBINE_V5=1 VJ_DS41_VERIFY_ONE_SUBMIT=1
```

1. `COMPACT_SEED` uses the existing six-row DSpark Q8-wave, W4A8, quant and norm ABIs. It never gives 4–6 rows to `_m3`. The new tap kernel preserves the shared coefficient vector and interior `[M,3,5120]` destination stride. The original and new ISA both compute product 1 then FMAC 0,2,3. Matched offset-zero seed RoPE + FP8 ring use the existing long writer with per-slot undo, start position patched on replay. Reject mismatched addresses, unsupported shapes, draft-only launches and nonzero draft offsets. Promote only on all ranks. No changes to the draft or target weights.
2. `COMBINE_V5` folds seven SOL DOWN planes into the FFN V5 vector push, left-to-right FP32 then one FP16 rounding. Keeps status/timeout, UC publication/acquire, epochs, wire, tiles and HC update. Does not replace attention AR. Saves 40 dispatches and a logical read+write of plane 0 per layer. Cache keys distinguish both changes. The stock V5 and separate combine remain the fallback.
3. `ONE_SUBMIT` only affects the zero-host path, using the existing non-staged gather/flush. Measure this independently on warm and cold Engram rows. Test each switch in isolation; require identical greedy token IDs, per-row logits/argmax, acceptance lengths, undo/retry and next draft across 127/128 and 511/512 before promotion. Reject on any mismatch, timeout or p95 regression. Keep the 2,048 packet cap and completion fences.

## Traffic and time model

**Exact physical HBM2 bytes and packet latency cannot be inferred offline.** `audit.py` computes the following exact *selected logical matrix stream* for stated route unions from the captured `WeightRec`s, not cache miss counts. 40-layer sums on rank 0, pos 32: trunk including WO-A/Engram **1,302,421,504**, HC matrices **157,286,400**, BF16 routers **55,705,600**, head **124,139,520**, shared W4 FFN **265,420,800**, subtotal **1,904,973,824 B**. Rank 1/2 subtotals **1,574,352,896 / 1,904,881,664**. Per routed expert per layer per rank `3 × 1,720,320 = 5,160,960 B` (Q3, 14 B/32). For average distinct routed U, add **206,438,400 U**. Seed projections Q8 **83,558,400** + W4 **4,423,680** per pass: before ×M, after ×1. For long non-skipped queries add 24,985,600 B in the sizing model. Assumes one read per active matrix per invocation; excludes small vectors, activation/cache/KV traffic, coalescing, repeated loads and partially cached data. Actual U is unknown. No reduction of MoE expert bytes at equal U.

| M | U | rank 0 before B | after B | after @841 GB/s | after @715 GB/s |
|---:|---:|---:|---:|---:|---:|
| 4 | 18 | 5,972,793,344 | 5,708,847,104 | 6.79 ms | 7.98 ms |
| 4 | 20 | 6,385,670,144 | 6,121,723,904 | 7.28 ms | 8.56 ms |
| 6 | 24 | 7,387,387,904 | 6,947,477,504 | 8.26 ms | 9.72 ms |
| 6 | 28 | 8,213,141,504 | 7,773,231,104 | 9.24 ms | 10.87 ms |

- Three ranks run concurrently: use the critical rank, not rank 0 bytes divided by aggregate bandwidth. Sharded outgoing peer payload per rank `M × (80×2×5120×2 + 2×2×8544×4 + 2×8)` = **7,100,480 / 10,650,720 B** both arms, excluding local writes, flags and TLP overhead. Using the W71 6.5 GB/s x8 assumption gives 1.09/1.64 ms; adding a hypothetical 5 µs per collective and serializing with the 715 GB/s matrix budget gives **9.52–10.10 / 11.82–12.98 ms**. Not a measured floor: overlap, dequant/GEMM, reduction, head, attention, Engram, HC, host, inactive lanes and skew matter. Peak bandwidth alone cannot predict 13 ms.
- Dispatch sensitivity: `N × τ / 1000` ms when τ is non-overlapped µs/packet. At 1 µs, armed→candidate **0.735→0.629 / 0.781→0.633 ms**. At 0.5–2 µs the saving is 0.053–0.212 / 0.074–0.296 ms. No evidence that this explains a 20 ms gap. The seed streams save 263,946,240 / 439,910,400 logical B. Combine saves another 6,553,600 / 9,830,400 scratch B (often cached).
- **Illustrative incremental projection**, not a benchmark: using 29.56 ms M4 (W71 fit quoted by W74) and 35.2 ms M6 (brief) as if they were armed baselines, subtract saved logical bytes at 715 GB/s and removed packets at 1 µs, give no credit for two avoided drains or fences: **29.08 / 34.42 ms per step**. Either arm may be faster or slower than this; the anchors are not matched A/B measurements. W71's older MRI breakdown attributes much of M6 to GU/DOWN, dense and AR, not host launch overhead. Measure current route unions, per-kernel median/p95 and full verify including undo before prioritizing the next kernel.
- 33-step live sample: 31 accepted drafts → **1.94 committed/step** if one bonus each. Even 14 ms verify with **zero** draft cost is only ~139 tok/s there. With an illustrative 3.52 ms draft, 250/300 tok/s requires verify+other ≤4.24/2.95 ms, or at 14 ms requires 4.38/5.26 committed per step. No claim of 250–300 tok/s.

## Objects and checks

- `hsaco/vj_ds41_verify_compact.hsaco`, **9,368 B**, SHA-256 `df840a66d95c1165e78d656174aa7a063917a7edefef0af3241dc3310c143f91`. Offline gfx906 TheRock 7.12. `vj_ds41_verify_combine_v5` **37 VGPR**, 1,096 B LDS, hidden X=128; `vj_ds41_verify_main_tap` **14 VGPR**, 0 LDS, hidden X=40. Total .text 3,144 B, zero private/SGPR/VGPR spills, flat ops and s_bfe_i64. `logs/{cpu_gate,compact.elf,compact.isa}`. Manifest is three-column `<sha256> <bytes> <name>`.
- W74 GU4/GU6/DOWN6 re-gated against the local manifest: **33/35/36 VGPR**, 0 spills, `logs/w74_gate`. **Not** the binaries logged by the server, not included in this patch. Live hashes start `69927f90/a2cbebcf/749a7708`, W74 candidates `e9956896/45b4f57f/cce99a2c`. Test separately, same PMC toggles. `vj_ds41_verify_dense_v4.hsaco` is loaded (hash `d93c3782…`, M4 max 40, M6 max 47 VGPR), but **zero v4 dispatches** in these captures: SOL selects V5 and macro chain. The actual MoE symbols are `vj_verify_pmc_gu4` or `gu6` and `vj_verify_pmc_down6` ×40. No generic M6 kernel swap is indicated.
- Reproduce in this directory: `bash verify.sh` (CPU build, tests, pack replay, audit, privacy), `cpu/test_ds41_verify_batch_attn` (long CPU numerical replay), `bash kernel.sh` (offline rebuild and gate), `bash package.sh` (patch generation/check). `logs/verify`, `logs/attn`, `logs/audit`, `logs/patch`. The fixture checks synthetic serial/batched token parity with a corruption control; new tests include exact seven-plane FP16 wire bytes and negative controls. The real pack checks compare all three ranks' packed pointers, positions, undo, collective descriptors, untouched packets and warm vs freshly rebuilt kernargs with reset epochs. They do **not** execute GPU instructions or validate live-model outputs.
