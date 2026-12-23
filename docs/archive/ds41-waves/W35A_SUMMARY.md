# W35A — Ultra DSpark: 68 bound proposal packets

`VJ_DSPARK_AUDIT_SCHEDULE=1` on both full and shortlist `test_ds41_dspark_e2e` fixtures: **212 straight / 68 Ultra** per rank for M=4, zero proposal VM packets. Prior Ultra was 164. The 18 seed packets stay separate. Ultra now has one embedding packet, three 18-packet stages, and 13 head packets including the nine sequential Markov packets. Packet 68 is `vj_dspark_confidence_batch`.

- Up to five rows: independent HC counters and operands, paired Q/KV projections and norms, batched router/quant and top-k, GU and down, and a single FFN HC AllReduce per stage. Six-row plans retain the old path. All new entries live in the already registered `vj_dspark_straight.hsaco`.
- First occurrence owns each routed ID; packed row-to-slot masks skip duplicates and sentinel IDs. Q3 and W4 loads precede the row loop. Down combines in original slot order. Shared logical matrix reads fall from Q to one per stage; routed reads fall from the number of live slots to the number of unique experts. Physical HBM traffic depends on overlap and hardware.
- TP3 uses dedicated double-buffered RX with fixed five-row pitch and one flag per spatial tile. Epoch offset 160 and SYSTEM fencing are preserved. gfx906 disassembly shows the all-wave drain, barrier, publisher `s_waitcnt vmcnt(0)` and `buffer_wbinvl1_vol` before `global_store_dword ... glc slc`, and both AGENT acquire polls as `global_load_dword ... glc`.

## Offline evidence

- TheRock 7.12 gfx906 strict gate, `--max-vgpr 48` plus kernarg maps: straight max 46 VGPR, 12,072 B text per kernel, zero spills, `lds_dword=0`, `s_bfe_i64=0`. New GU/down: 35/33 VGPR, 6,400/5,600 B LDS. Both legacy HC builds passed; the unchanged scalar HC path retains its 20,744 B LDS allocation. All new entries use <16 KiB LDS.
- 8/8 `test_ds41_dspark*` plus `test_ds41_hc_fused_parity` passed. Tests cover bound row/peer addresses, per-rank epochs, head golden, HC coefficients/post and router goldens, Q=1–5 route ownership and packed Q3/W4 dots against scalar extraction including a corruption control. Privacy audit passed. Local logs: `build/audit`, `build/hip`, `build/isa`.
- No GPU access. Mock replay and CPU arithmetic tests do not establish end-to-end GPU parity, BAR0 progress on silicon, measured bandwidth, or <1.5 ms latency. Validate those before deployment.
