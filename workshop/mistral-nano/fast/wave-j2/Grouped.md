# Grouped MRI

DERIVED in milliseconds. Each cell gives M1, M4, M8, M12. The complete ungrouped ledger is in [MRI.md](MRI.md).

| Group | 8K copy | 8K strip | 1M copy | 1M strip |
|---|---|---|---|---|
| dense | 2.65/3.16/3.47/3.90 | 2.64/3.96/3.98/4.25 | 2.68/3.14/3.48/3.93 | 2.64/3.97/4.02/4.31 |
| collapse | 0.35/1.13/1.44/1.73 | 0.35/0.12/1.16/1.49 | 0.35/1.12/1.44/1.73 | 0.35/0.12/1.16/1.50 |
| experts | 0.25/0.99/1.49/2.01 | 0.25/0.97/1.47/1.97 | 0.25/1.00/1.49/1.99 | 0.25/0.97/1.48/1.96 |
| recurrent | 0.00/0.63/1.11/1.56 | 0.00/0.58/1.04/1.53 | 0.00/0.63/1.11/1.57 | 0.00/0.58/1.04/1.55 |
| mix | 0.85/0.90/1.33/1.54 | 0.85/1.06/1.34/1.56 | 0.84/0.90/1.32/1.56 | 0.89/1.04/1.30/1.56 |
| route | 0.36/1.11/1.58/2.05 | 0.36/1.10/1.58/2.00 | 0.36/1.10/1.58/2.05 | 0.36/1.10/1.59/2.02 |
| latent | 0.11/0.78/0.85/1.05 | 0.11/0.75/1.09/1.44 | 0.11/0.82/0.88/1.07 | 0.10/0.77/1.09/1.46 |
| scan | 0.00/0.00/0.00/0.00 | 0.00/0.00/0.00/0.00 | 0.35/0.90/1.59/2.34 | 0.35/0.92/1.59/2.31 |
| select | 0.23/0.22/0.25/0.28 | 0.23/0.22/0.24/0.27 | 0.59/0.66/0.93/1.26 | 0.59/0.65/0.93/1.23 |
| attention | 0.57/0.46/0.80/0.43 | 0.56/0.46/0.79/0.42 | 0.58/0.48/0.84/0.46 | 0.57/0.49/0.83/0.45 |
| norm | 0.35/0.34/0.35/0.35 | 0.35/0.35/0.36/0.35 | 0.36/0.34/0.35/0.36 | 0.35/0.35/0.37/0.35 |
| host | 0.16/0.17/0.18/0.17 | 0.16/0.15/0.17/0.19 | 0.16/0.20/0.19/0.22 | 0.17/0.18/0.28/0.27 |
| other | 0.01/0.02/0.04/0.05 | 0.01/0.02/0.04/0.05 | 0.01/0.02/0.04/0.05 | 0.01/0.02/0.04/0.05 |
| TOTAL | 5.89/9.92/12.88/15.13 | 5.88/9.76/13.26/15.51 | 6.65/11.32/15.24/18.60 | 6.65/11.18/15.72/19.01 |

## Kernel names in each group

- dense includes short_set, tile2d, once_strip8, slim_down4
- collapse includes collapse
- experts includes compact_down, moe_down
- recurrent includes recur_lanes_large
- mix includes write_mix, ar_mix_fast_m, row_mix, write_mix_fast_m, ar_mix
- route includes stage1_quick, stage1_lanes_large, stage2_lanes_large, ep, group
- latent includes moe_up, up_lat_fast_m4
- scan includes block_score
- select includes idx_prep, vote_blocks, merge_blocks, write_blocks, block_remap, idx_score, idx_select, idx_score_lanes, idx_select_lanes
- attention includes attn_chunk, attn_merge, attn_chunk_lanes, attn_merge_lanes, full_chunk
- norm includes norm64, norm3072, layernorm, quant
- host includes host
- other includes argmax_final, argmax_part, embed
- TOTAL includes TOTAL
