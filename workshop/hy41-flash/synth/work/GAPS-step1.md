# Gaps of one Hy4.1 decode step, context 66

Floor (every byte once, a third per card): 3.81 ms. Busiest card under core's layout: 4.26 ms. Forecast: 11.92 ms. Measured step: 30.35 ms (13% of the hardware limit).
Sources: /srv/dev/projects/hy41-flash/synth/work/cards/step1.trace. 41 rows measured.

us are per step on the busiest card. gap = measured (else forecast) minus the floor.

| part | format | layers | measured | forecast | floor | gap | owner |
|---|---|---|---|---|---|---|---|
| launches | - | 925 | - | 4348 | 0 | 4348 | core |
| down | IQ4_XS | 23 | 3116 | 247 | 161 | 2955 | kexp/dsexp |
| gate+up | IQ4_XS | 12 | 2248 | 258 | 168 | 2080 | kexp/dsexp |
| kv_read | F16 | 42 | 1847 | 11 | 8 | 1838 | attn |
| site_ffn | - | 42 | 1511 | 0 | 0 | 1511 | core |
| router | F32 | 41 | 1597 | 327 | 90 | 1506 | kexp |
| gate+up | IQ3_S | 11 | 1607 | 237 | 125 | 1482 | kexp/dsexp |
| site_attn | - | 38 | 1315 | 0 | 0 | 1315 | core |
| down | IQ3_S | 11 | 1317 | 118 | 62 | 1255 | kexp/dsexp |
| exchanges | - | 84 | - | 1225 | 0 | 1225 | core |
| gate+up | IQ2_S | 9 | 1277 | 194 | 76 | 1201 | kexp/dsexp |
| attn_gate | Q8_0 | 42 | 1736 | 882 | 672 | 1064 | kexp |
| top_16 | - | 41 | 960 | 0 | 0 | 960 | core |
| attn_out | Q8_0 | 42 | 1602 | 882 | 672 | 930 | kexp |
| routed_down | Q8_0 | 41 | 887 | 270 | 72 | 815 | kexp |
| down | IQ3_XXS | 7 | 839 | 75 | 35 | 804 | kexp/dsexp |
| kv_a | Q8_0 | 42 | 784 | 114 | 28 | 757 | kexp |
| q_a | Q8_0 | 42 | 786 | 190 | 49 | 737 | kexp |
| gate+up | IQ2_XXS | 5 | 744 | 108 | 34 | 710 | kexp/dsexp |
| sh_gate | Q8_0 | 41 | 763 | 105 | 72 | 691 | kexp |
| sh_up | Q8_0 | 41 | 757 | 105 | 72 | 685 | kexp |
| routed_up | Q8_0 | 41 | 659 | 270 | 72 | 588 | kexp |
| q_b | Q8_0 | 42 | 744 | 427 | 224 | 520 | kexp |
| k_b | Q8_0 | 42 | 589 | 331 | 84 | 505 | attn |
| gate+up | IQ3_XXS | 3 | 450 | 65 | 30 | 420 | kexp/dsexp |
| sh_down | Q8_0 | 41 | 400 | 105 | 72 | 328 | kexp |
| v_b | Q8_0 | 42 | 425 | 278 | 112 | 314 | attn |
| output | BF16 | 1 | 528 | 312 | 259 | 269 | kexp |
| index_store | - | 12 | 243 | 0 | 0 | 243 | core |
| idx_k | Q8_0 | 12 | 228 | 11 | 2 | 226 | attn |
| query_norm | - | 42 | 218 | 0 | 0 | 218 | core |
| engram_kv | Q8_0 | 4 | 244 | 129 | 35 | 209 | kexp |
| engram | - | 4 | 150 | 0 | 0 | 150 | core |
| gate+up | IQ2_S+IQ3_XXS | 1 | 146 | 22 | 9 | 137 | kexp/dsexp |
| close | - | 4 | 109 | 0 | 0 | 109 | core |
| act | - | 42 | 103 | 0 | 0 | 103 | core |
| hc_pre_attn | F32 | 42 | - | 84 | 6 | 78 | core |
| hc_pre_ffn | F32 | 42 | - | 84 | 6 | 78 | core |
| site_head | - | 1 | 33 | 0 | 0 | 33 | core |
| engram_rows | - | 4 | 31 | 0 | 0 | 31 | core |
| argmax | - | 1 | 30 | 0 | 0 | 30 | core |
| dense_gate | Q8_0 | 1 | 44 | 20 | 16 | 28 | kexp |
| dense_up | Q8_0 | 1 | 44 | 20 | 16 | 28 | kexp |
| idx_q | Q8_0 | 12 | - | 37 | 9 | 27 | attn |
| dense_down | Q8_0 | 1 | 36 | 20 | 16 | 21 | kexp |
| idx_proj | F32 | 12 | - | 7 | 1 | 7 | attn |
| begin | - | 1 | 4 | 0 | 0 | 4 | core |
| hc_output | F32 | 1 | - | 2 | 0 | 2 | core |
| idx_comp_v | F32 | 12 | - | 1 | 0 | 1 | attn |
| idx_comp_g | F32 | 12 | - | 1 | 0 | 1 | attn |
| index_scan | F16 | 12 | - | 0 | 0 | 0 | attn |
