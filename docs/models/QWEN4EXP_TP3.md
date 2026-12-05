# Qwen4Exp TP=3 design (3x MI50, PEER_BAR_P2P)

Status: design, not implemented. Replaces the layer-pipeline split (`gpu0=L0..L12 gpu1=L13..L26 gpu2=L27..L39`,
residual bounced through host RAM between segments) with tensor parallelism over all three cards for every layer.

## Model dimensions (from the GGUF `qwen4exp.*` keys, not from other docs)

| Block | Value |
|---|---|
| Embedding E | 2048; residual = 4 hyper-connection streams, D = 8192 floats |
| Layers | 40 trunk (30 GDN, 10 QSA attention) + 1 MTP block |
| GDN | `ssm.group_count` 16 K groups, `ssm.time_step_rank` 32 V heads, state 128, inner 4096; V head h uses K group h % 16 |
| Attention | 16 Q heads, 2 KV heads (GQA 8:1), head dim 256 |
| MoE | 256 experts, 8 active, expert FF 512, shared FF 512 |

## Shards (cards in KFD rank order: rank 0 = 0c, rank 1 = 45 slower HBM, rank 2 = 48)

| Block | Rank 0 | Rank 1 | Rank 2 | Reduction |
|---|---|---|---|---|
| GDN K groups | 6 | 5 | 5 | none (local) |
| GDN V heads (k and k + 16 for each local k) | 12 | 10 | 10 | `ssm_out` column shard -> AR(E) |
| Attention Q heads | 0..5 (KV 0) | 6..10 (KV 0, 1) | 11..15 (KV 1) | `wo` column shard -> AR(E) |
| MoE expert FF rows (gate/up rows, down columns) | 192 | 160 | 160 | partial routed + shared down -> AR(E) |
| Router, HC mixers, norms, PLE post | replicated | replicated | replicated | none |
| LM head vocab rows | 1/3 | 1/3 | 1/3 | per-rank argmax, host picks max (lowest index on ties) |

Local V-head order on a rank is `[k for k in K] + [k + 16 for k in K]`, so local V head i uses local K group
i % |K| and `vj_q4x_gdn_step` runs unchanged with nk = |K|, nv = 2|K|.

The 6/5/5 split follows the measured per-card bandwidth (1017 / 908 / 1017 GB/s): rank 1 (card 45) gets the
smaller share. A finer asymmetric split is not possible at 16 K groups.

## AllReduce

- Two ARs of E = 2048 floats per layer (GDN or attention out, MoE out): 80 per token.
- New kernel `vj_q4x_tp_ar`: push the FP32 partial into each peer's PEER_BAR_P2P mailbox
  (`ar_rx_base_va(peer, rank)` + ping-pong bank), set the peer flag (`ar_flag_va`), wait for the peers' flags
  (`s_sleep`), sum in canonical rank order `((p0 + p1) + p2)`. Every rank computes the identical sum, so the
  replicated residual stays bit-identical across cards.
- FP32 wire (8 KiB per peer per AR) rather than FP16: the sum order already differs from the 1-card result; a
  lossy wire would add a second deviation for 4 KiB of PCIe saved.

## Parity

TP changes the summation order of every sharded reduction, so outputs are not bit-identical to the layer-split
path. Gate (Option 1): lockstep against the clean float CPU reference with flips restricted to reference near-ties,
logged KLD, and 100 % exact MTP-vs-plain identity on the TP path.

## Expected result (to be measured, not established)

Decode is dispatch-bound: 12.15 ms GPU per token for 3.65 ms of weight bytes at roofline, about 8.7 us fixed cost
per dispatch over ~980 dispatches. TP divides the bytes by 3 but every rank still runs every layer's dispatch chain,
plus the ARs: estimate 10-11 ms per token (~90-100 tok/s). The measured per-rank span and exposed AR time decide
whether the next step is persistent per-layer kernels.

## Measured (bring-up, Q8 UD-Q8_K_XL, chat_code tg256, 3 cards)

| Path | tok/s | Notes |
|---|---|---|
| Layer split 13/14/13 | 76.44 / 76.73 | baseline, same window |
| TP=3, host PLE gather | 84.93 / 87.78 / 89.03 | per-card GPU span 10.60 / 10.85 / 11.07 ms/tok |
| TP=3, PLE in VRAM (`VJ_Q4_PLEVRAM`, default with TP) | 87.77 / 87.24 | vs 82.41 / 74.76 host-PLE in the same window; tokens identical |
| TP=3 + MTP K=1 | 114.48 (host PLE) / 115.98 (PLE in VRAM) | accept 126/129; tokens identical to plain |

Parity vs the CPU float reference (lockstep, 24 generated tokens per prompt):

- Float-activation path (`--no-dp4a`), math: TP 52/52, max |dlogit| 0.0012; layer split 52/52, max 0.0013. The
  shard plan is exact; only the FP32 summation order differs.
- DP4A path: TP 224/236 (text 31/33, code 38/38, math 50/52, chat_code 105/113); layer split 226/236. The two
  math disagreements (steps 27-28) are not reference near-ties; with the float path exact they come from the
  changed rounding order amplified through q8 activation quantization (Option 1 statistical gate).
- TP output is deterministic: repeated runs, the timed run and MTP K=1 are token-identical.

Cost model check (`vj_qwen4exp_gpu --bar-probe`, GPU 0): a chained empty dispatch costs 3.6-4.0 us, a grid barrier
inside a persistent kernel 1.35-1.6 us (240 / 120 / 60 workgroups). Pure launch overhead is therefore about
980 x 3.8 us = 3.7 ms of the ~11 ms TP token; the rest is kernels running below bandwidth (small grids, tails, 80
AllReduces at ~10.5 us). Persistent super-kernels recover the launch share and must also fix in-kernel efficiency
to go further.

Open: two TP `--check-ref` runs failed once each (a command-processor page fault at process init on all 3 cards; a
queue stall around pass 46 of 52 on the float path). Neither reproduced on rerun; both ran while the CPU reference
held the whole model in host RAM. RAS stayed 0.

## Persistent super-kernels (`VJ_Q4_SUPER`, measured, default off)

Each trunk layer is recorded once per (rank, m) from the runner's own dispatches and replayed through persistent
240-workgroup step interpreters (`vj_q4x_super_x/_y/_m`, op subsets chosen so each fits <= 64 VGPR, 0 B spill, < 24
KiB); the rest (`vj_q4x_moe_b`, single steps) is dispatched as recorded. 10,680 recorded dispatches per rank become
2,160 launches (4.5 per layer). Output is token-identical to the plain TP path (2 x 256 tokens, MTP K=1).

It is slower: 66-68 tok/s vs 87 (Q8 chat_code tg256). `VJ_Q4_SUPER_PROF=1` per step (incl. its grid barrier):
small steps (quant, swiglu, combines, conv) 3-6 us, `hc_rmsq` 8, `gemv_q8` 13, `hc_down` 13, `hc_post` 15,
AllReduce 12-18 us. A dependent step costs a memory round trip + store drain + barrier whether or not it is a separate
dispatch, and the GEMV / HC steps run at 4 resident workgroups per CU instead of 8. The decode wall is ~22 dependent
steps per layer x per-step latency; the next lever is fewer steps (producer->consumer fusion keeping data on chip)
with GEMV memory parallelism preserved, not fewer launches.

Implementation rules found on the way: every wave drains and fences its stores before the barrier arrival (a fence
by thread 0 alone let the next step read stale data); AllReduce epoch ordinals are renumbered per launched item.

## Host setting for check-ref runs

Two runs failed once each with a command-processor page fault at process start (GPU VM permission fault, client
CPF). Compaction may migrate mlock()ed pages unless `vm.compact_unevictable_allowed = 0` (now set in the host's
`/etc/sysctl.d/99-mi50-dma.conf` next to `kernel.numa_balancing = 0`); a migrated GPU-mapped userptr page (queue ring,
kernarg ring) makes the driver evict the queues. One further fault (card 0 only, first dispatch, no page migrations
in that window) happened after the change, so it is not the only trigger: `VEGAJET_VA_LOG` now records every runtime
VA reservation so the next fault address can be attributed to a buffer.

## TP=2 (diagnostic fallback only, `VJ_Q4_TP=1 VJ_GPU_DEVICES=1,2`, measured)

TP=3 is the only target topology (owner decision 2026-12-05); this section documents the two-rank plan as a fallback
for hardware diagnosis. Do not optimize or benchmark on it.

The same tensor-parallel trunk runs on two ranks: GDN K groups 8/8 (V heads 16/16), Q heads 8/8 (one KV head each),
expert and shared FF rows 256/256, LM-head vocab halves, PLE table rows halved (10.13 GiB per rank). Per rank
the arena is the rank's share of trunk + head + caches + PLE + 1.75 GiB (about 30 GiB on a 32 GiB MI50).

Warm in-process sweep on two MI50 (200 W cap), chat_code prompt, 128 generated tokens, Q8_K_XL:

| mode | tok/s TP=2 | tok/s TP=3 (same build family) |
|---|---|---|
| plain | 85.4-86.7 | ~88 |
| MTP K=1 | 111.8-112.7 | ~116 |
| MTP K=2 | 112.6 | ~112 |
| MTP K=3 | 97.6 | ~96 |

Every run token-identical to the plain run. Decode at this size is bound by the chain of ~22 dependent dispatches
per layer (about 290 us per layer), not by per-rank weight bytes, so the third card adds only ~2-4 %.

Kernel variant mask `VJ_Q4_VAR` (`--sweep K:V`): bit 0 selects the LDS-staged `vj_q4x_hc_down` (activation row
staged once per workgroup, MUBUF weight loads, 4 iterations in flight per lane; bit-identical). Measured +0.3 to
+0.6 % (3 of 4 alternating pairs), default on.
