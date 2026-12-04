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
