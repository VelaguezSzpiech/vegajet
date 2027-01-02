# Two dispatches per Hy4.1 window/MoE layer — flow, 00:01

**Decision:** one persistent grid per half, not one block per layer and not separate queues. 60 groups x 256 = 240 waves; 4 waves/CU averaged. Limit 48 VGPR target (64 hard tiled), 8 KiB reusable LDS target and <24 KiB code *per half*. No inter-group dependence on a group outside this grid. All deadlines bounded, abort sticky. This is a feasibility prototype, **not** a 230 tok/s forecast.

**Shape:** layer 30, no Engram, window, 22 heads on rank 0, IQ4_XS gate/up/down, one token. Production target uses balanced cuts. Rotate the boundary: A starts with the previous MoE cells; B starts with attention cells. Each consumes once and pushes its final projection directly. Output boundary = tagged MoE cells with still-live four streams + post; next layer opens them. Final head and Engram layers must instead close before their special handling. Sparse, dense and Engram layers not interchangeable with this prototype.

## Roles and price

DERIVED decimal MB per rank and ideal read us at 881 GB/s (optimistic; measured only on head); excluding extra reads/writes. MEASURED comparisons from q8 r1, ffn2 and synth step1/2, not added as if they were measured together.

| dispatch / role | assignment after rendezvous | MB | ideal us | reference or issue |
|---|---|---:|---:|---|
| A and B entry | groups take 1024 cells in slices; start fetching fn, streams, norm before polling, sum in rank order, post RMS -> streams -> HC -> next RMS | 0.393 each fn | 0.45 each | ffn2 warm boxed 12.71 us, synth step2 sites 40–43 incl skew |
| A stack | first tiles issue split q_a, kv_a; send by row, gather 1600 values in parallel with gate | 0.209 | 0.24 | peers 768 rows each = 2.507 MB, 2.85 us |
| A gate | all remaining tiles; independent through values | 18.383 | 20.87 | 23.02 us standalone |
| A norm + q_b | one group q/kv RMS + cache write; then 22 teams q_b | 6.128 | 6.96 | q_b 8.97 us |
| A absorb | per head k_b and 64 rotary | 2.298 | 2.61 | k_b 5.27 us |
| A attend | same head team: scores + sink, softmax, weighted latent | 0.590 per 512-token window once | >=0.67 | 22 heads x 512 x (576+512) FMAs; reuse in L2, compute remains |
| A values | v_b + apply sigmoid gate | 3.064 | 3.48 | v_b 6.73 us |
| A out | whole grid, own each triple of rows, push 16 B per cell to both peers and local box | 18.383 | 20.87 | 24.02 us standalone before send |
| B router + down | early tiles, 176 BF16 router rows + 512 Q8 down, gather 2048 floats | 2.752 | 3.12 | sends before shared work |
| B shared | gate + up, SiLU | 3.342 | 3.79 | only 3.79 us to cover the gather at peak |
| B choose | one group bias/rank, 16 ids and normalized weights | 0.002 | <0.01 | must finish before expert addresses known |
| B experts | 16 x 512 gate/up pairs, then 1536 down rows summed in slot order | 13.369 + 6.685 | 15.18 + 7.59 | 24.90 + 17.27 us warm standalone |
| B out | routed up and shared down, send three destinations like A | 6.685 | 7.59 | 12.52 us standalone |

DERIVED A+B weights approx 82.09 MB (93.2 us, this is a heavier than average layer). Add two output exchanges, 2 peers x 16 KiB per exchange, x8 outbound serialization 4.78 us each. Hide under the 20.87/7.59 us projections by early complete cells, **not** by initiating all stores after a grid join. Stack/FFN gathers send at most 4/3 times the FP32 payload per peer; group segments never straddle rank-owned rows. Gathers can only hide behind independent gate/shared work, not the next dependent reads.

## Longest chain

A: previous cell -> post sum -> HC mix/squared norm -> next norm -> stack + gather -> query norm -> q_b -> k_b -> QK -> softmax -> weighted V -> v_b -> out cell. B: cell -> post sum -> HC mix/squared norm -> next norm -> router + gather -> select -> GU -> down -> up/down cell. **DERIVED 20 dependent edges** (12+8), 20–40 us if each exposed transition incurs one 1–2 us device-memory turn. These are potential exposed latencies, not all HBM misses. Compress local chains in registers/LDS. With ffn's Gram identity HC can use one join instead of three, subject to double check. Keep q_b -> k_b -> attend -> V local to head teams when possible. A global rendezvous on every edge alone would exceed 16 us/layer. Two dispatches cost ESTIMATE 2 x 2.98 = 5.96 us alone; at 250 only ~2 us left at average balance. Even idealizing launch and waits away, the measured IQ4 pair exceeds read time by 19.4 us. **Not enough for either target yet.** TARGETS.md step3 ffn+dense sites 3487 vs 200 us (3344 at long, provisional due to token mismatch): 2.38 us/site including exchange, 0.45 us of that fn alone. Current warm site is >5x over. Budget requires covering exchange under output and cutting the norm chain, not two queues alone. Never add gate or out beside MoE: for one token site_ffn needs out and the next gate needs site_attn. See GAPS.md. One queue overlap 0%; two independent queues cannot remove those edges.

## First falsification

Start with full widths, synthetic weights, position 0, rank 0. Single card substitutes two fixed peer inputs (known and independently checked) and distinct local peer destinations. Initial version keeps replicated small matrices, explicit phase joins, ordinary FP32 sums, no algebraic HC shortcut. This separates join cost from PCIe and avoids assuming the gather hides. Reuse plain Q8 scales and native IQ4_XS; no fp16 activation shortcut. Read stamped phase costs and uninstrumented wall separately. CPU proof must exercise every committed phase and all spans, compare both hidden transitions, ids, cache and final cells to independent double; timeout paths do not count. Refute dispatch saving below 40 us per step extrapolated over the 8 applicable non-Engram IQ4 window layers, or if code exceeds either gate. No production enablement, no unbounded spin, no claim of equivalence to real TP3 traffic.

## Prototype as built, 692126f6

`core/hy41_layer_abi.hpp`, `ops/kernels/vj_hy41_layer.hip`, `tools/hy41_layer.cpp`, `tests/hy41_layer_real.hpp`, `tests/test_hy41_layer_bounds.py`. Fixed synthetic fixture 92,562,088 weight bytes, 512,656 state bytes. True rank0 cuts for large products; small products whole. CPU real-weight variant first routes, then loads just its 16 real experts. For synthetic only the 512 expert ids use 16 banks by congruence, synthetic router still ranks 512. Host control uploads once, reloads the same module GTT/VRAM/GTT in one process (test-only VJ_HY41_CODE_TEST), 41 measured AB pairs after 2 warm-ups, plus traced periods. Check all intermediates bitwise across arms, output and tags on all 3 destinations, oracle on first/last. Agent barriers between split kernels. 20 phase launches vs 2, same ISA; step3 ffn+dense already uses 13, therefore estimate capped at 8*(13−2)*2.98 = 262.24 us and irrelevant if the 18 internal joins cost more than 32.78 us/layer. Not a forecast against the whole production model.

Phases in both halves: 0 take 1024 triples, sum in rank order, 16 wave square sums; 1 update streams, fn dots and flat RMS in 48 groups; 2 mix and cur square sums in 12 groups; 3 finish norm. A4 stack and gate interleaved by wave; A5 two norm groups; A6 q_b; A7 k_b + rotary; A8 score/sink/weighted V per head; A9 v_b + gate; A10 out + cells. B4 router, routed down, shared; B5 rank, choose, shared activation; B6 GU; B7 expert down; B8 routed up + shared down + cells. Last phase pulled outside the persistent loop to drop register pressure. All groups join between phases; one release flag per producer per phase, 60 consumers poll in parallel with a 10 ms bound and sticky status. No flags reused during one half. No out-of-grid waits. Consumer acquire checked in ISA (global_load_dword glc, buffer_wbinvl1_vol). Emulation proves phase math, not progress/latency of concurrent groups. 60 groups at 2176 B LDS and 35/47 VGPR permit 1 group per CU with headroom; no unconditional wait assumes that placement.

CPU log: flow/work/layer-cpu.log, real worst relL2 2.91e-7, 1/576 cache values differ within envelope. Uninstrumented GPU timings decide if replacing dispatches with internal joins helps. Timestamps per phase are first-start to first-start, including joins, not kernel-only. The first prototype uses simple row dots (not q8/kexp fast adapters).

## Decision after layer1, 00:22

MEASURED card 2, local synthetic peers, equal intermediate bytes and cells, worst relL2 2.75e-7 vs double. Wall us split/persistent GTT 1568.56/1566.98, VRAM 1567.01/1564.95, GTT 1567.83/1568.16. **Reject** all-group joins at every transition. DERIVED at best 2.06 us saved for 18 removed launches; even before charging the 7-launch handicap against synth, this misses the 32.78 us goal. Traced VRAM sites A+B 48 us, GU 508.80, down 351.84, rank+shared 77.44 us. The 60-group one-wave-per-row implementation is a correctness prototype only. No credit from code placement in this loop of two small kernels; cold code in the real step is different (step4 17.41 -> 12.92 ms with VRAM code). Next use existing fast producer groups to send peer cells early in the whole step. Future persistent design needs consumer-specific publication instead of a 60x60 rendezvous, and real q8, rank and IQ4 roles.

## Quantitative Comparison: 2-Launch Persistent (`roles_a`/`roles_b`) vs Wait-Free Multi-Role (`wf_layer`), 02:24

Pricing with `gate/math_engine/engine/kernel_model.py` (`KERNEL_FIT.json`: `t0 = 2.917 us/launch`, `rate = 894.6 GB/s`, `IQ4_XS = 1.014e6 w/us`) and `engine/lessons.py` (`LESSONS.json`: `fuse_dependent` median ratio `0.0`, `n=4`; `fuse_independent` median ratio `1.0`, `n=1` `mixpair1` 444/376 us):

### 1. Waiting-Group Audit of `roles_a` + `roles_b` (2 launches/layer, `G=120` / `G=180`)
- **Launch physics (`kernel_model.saving`)**: `13 -> 2` launches = 11 removed -> **`32.09 us/layer`** (`256.7 us` on 8 IQ4 window layers, `1,315.6 us` on 41 MoE layers).
- **Internal waits & fences (`ops/kernels/vj_hy41_roles.hip`)**:
  - `roles_a` (4 wait points, **248 `__threadfence()` calls**): `SiteScA` (15 WGs wait), `CurA` (**104/164 WGs spin** for entire Site A ~16 us in TP3), `Kv` (up to 22 head WGs), `PreOut` (**up to 98/158 WGs spin** waiting for slowest head/gate tile).
  - `roles_b` (4 wait points, **560 `__threadfence()` calls**): `SiteScB` (15 WGs wait), `CurB` (**104/164 WGs spin** for entire Site B ~16 us in TP3), `Ids+U` (**8/68 WGs get 0 B-In tiles** since `kInTotal=112`, up to **119/179 WGs spin**), `Gu+Sh` & `PreFfnOut` (**24/84 WGs get 0 Down tiles** since `n_down=96` and spin for all of `expert_down`).
  - Monolithic 20–24 KB text, 55–62 VGPR. `fuse_dependent` lost in 3/4 historical card runs.

### 2. Wait-Free Multi-Role (`wf_layer`, ZERO waiting groups, `fuse_independent` + `router_bf16`)
Every launch mixes ONLY independent work (`0` `wait_flag`, `0` spin loops, `0` `__threadfence()`, `0` deadlock risk), using `gate` (`18.38 MB`, 176 tiles, 100% independent of `q_a..v_b`) to saturate HBM during every small Half-A op, and running `choose16` (1 WG) beside `shared_act_down` (96 WGs) in Half B:

| Launch (excl. 2 sites) | Independent roles sharing the launch | WGs | Bytes (MB) | `kernel_model` us | `step11b` (`q8exact`) us |
|---|---|---:|---:|---:|---:|
| `WF-A1` | `q_a` (32) + `kv_a` (18) + `gate[0..10]` (10) | 60 | 6.27 | **9.93** | `q_a+kv_a+gate`: 31.52 |
| `WF-A2` | `q_norm` (1) + `kv_norm+rope+cache` (1) + `gate[10..42]` (32) | 34 | 3.34 | **6.65** | `query_norm`: 3.96 |
| `WF-A3` | `H` head pipelines (`q_b->k_b->attend->v_b` in LDS/regs, 22) + `gate[42..176]` (134) | 156 | 24.72 (+0.59 L2) | **~30.8** | `q_b` 10.02 + `k_b` 8.90 + `attend` 43.96 (559 pos1000) + `values` 9.82 |
| `WF-A4` | `out` + `sigmoid(gate)` + early cell push | 120–176 | 18.38 | **23.47** | `out`: 27.92 |
| **Half A subtotal** | **4 zero-wait launches** (vs 7 in `step11b`) | — | **52.71** | **70.85** (`1.13x` 842 GB/s) | **136.10** short / **651.5** pos1000 |
| `WF-B1` | `router_bf16` (32) + `routed_down` (48) + `shared_gu` (32) | 112 | 11.50 | **15.78** | `ffn_in`: 31.50 (F32 router + wait) |
| `WF-B2` | `choose16` (1) + `shared_act_down` (96) | 97 | 1.67 | **4.79** | *(inside `ffn_in` + `ffn_out`)* |
| `WF-B3` | `expert_gate/up` (native optimal format kernel) | 256 | 13.37 | **23.16** | `expert_gate/up`: 23.16 |
| `WF-B4` | `expert_down` (native optimal format kernel) | 96–192 | 6.68 | **15.78** | `expert_down`: 15.78 |
| `WF-B5` | `routed_up` + add `sd_out` + early cell push | 96–120 | 5.01 | **8.52** | `ffn_out`: 11.56 |
| **Half B subtotal** | **5 zero-wait launches** (all 41 MoE layers incl. L15) | — | **38.23** | **68.03** | **82.00** |
| **Total A+B (excl. 2 sites)** | **9 zero-wait launches**, 0 waiters, 0 fences | — | **90.94** | **138.88** | **218.10** short / **733.5** pos1000 |

- **Decision rule**: Keep `/srv/dev-bulk/builds/hy41/flow/roles/` frozen for `roles3`, AND build `wf_layer` in `/srv/dev-bulk/builds/hy41/flow/wf/` with a 3-arm alternating card probe (`base13` vs `roles2L` vs `wf`) on real Layer 30 weights at `pos=0` & `pos=511`. Let measured card timestamps decide between `roles2L` and `wf` (or hybrid `WF-A + WF-B`).
