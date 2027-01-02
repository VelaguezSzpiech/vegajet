| kernel | vgpr | sgpr | vgpr spills | sgpr spills | scratch (B) | LDS (B) | .text (B) | lds_dword | s_bfe_i64 | wbinvl1 | sys-fence (`_vol`) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `vj_ds41_hc_pre_fused` | 46 | 59 | 0 | 0 | 0 | 20712 | 13544 | 0 | 0 | 0 | 0 | PASS |
| `vj_ds41_hc_post_ar_fused` | 61 | 66 | 0 | 0 | 0 | 16392 | 4028 | 0 | 0 | 0 | 1 | PASS |
| `vj_mla_olora_fused_wob` | 53 | 67 | 0 | 0 | 0 | 13056 | 19716 | 0 | 0 | 0 | 1 | PASS |
| `vj_mla_kv_ring_f32in` | 50 | 52 | 0 | 0 | 0 | 0 | 6712 | 0 | 0 | 0 | 0 | PASS |
