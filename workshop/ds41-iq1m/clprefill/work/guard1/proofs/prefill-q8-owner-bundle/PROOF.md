# Prefill Q=8 `s_load_dwordx8` + LDS `sum[]` + 64/128-Thread Fine WGs + Owner-Directed BAR0 Stores (`prefill-q8-owner-bundle`)

## Baseline (MEASURED)
- `prefill2/work/cards/tilepipe1.log` (`n=1200, cap=1280, pipe=1`, commit `c11fde74`, 3x MI50, `S302.place`, `VJ_CODE_VRAM=1`): **2,965.83 ms** (`404.61 tok/s`, `bitEq=1`; `experts 1501.5`, `attention 1003.5`, `prepare 262.8`, `router 152.4`, `index 43.6`, `head 1.6`).
- `prefill2/work/cards/sl1d_probe2.log` (`0481d991`, 1-card exact PASS `relL2 <= 3.12e-7`): proved `+64 B` sL1D + DB `s_load` + paired GU jumped `gu_q1_0 k16 3.01->3.52 (+16.9%)`, `k8 3.23->4.06 (+25.7%)`, `gu_iq1s k16 2.83->3.23 (+14.1%)`, `k8 2.80->3.48 (+24.3%)`, `gu_q5k 2.71->3.18 (+17.3%)`, `q5k_3072 3.30->3.79 (+14.8%)`, and pipelined `value(5000,h24) 5.08->4.24 (-16.5%)`, while `dn` dipped `-1.3..-3.8%` from `sched_barrier` overhead.
- `clprefill/work/cards/tl15.log` (`tile_times.py`): quantified remaining non-GEMM wall — `attention` copy `85-116 ms`, `experts` copy `88-124 ms`, `experts` residual `137 ms`, `engram` `q5k_2048` `40 ms` + `~25-30 ms` BAR0 copy, `bf16_5120` `41 ms`.

## Root Causes Diagnosed From `sl1d_probe2` ISA & `tl15`
1. **`gu_q1_0_k16` (`3.52`) vs `gu_q1_0_k8` (`4.06`) and `dn_q1_0_k16` (`4.69` TMAC/s)**:
   - `K=16` issued **128 `s_load_dwordx4`** per 512 FMAs (1 SMEM op per 4 FMAs) vs `K=8`'s **32 `s_load_dwordx8`** (1 SMEM op per 8 FMAs).
   - `256`-thread WGs produced only `192 WGs` (`3.2 WGs/CU` -> 20% wave-tail loss!) for `gu` cold groups (`rows=768`), `64 WGs` for `q5k_4096` (`1.79 TMAC/s`!), and `32–58 WGs` for `bf16_5120` (`0.83 TMAC/s` — half the GPU idle!).
   - Holding both `sum[16]` and `acc[16]` (32 VGPRs) in registers pushed `q5k_*` to `63 VGPR / 97 SGPR` (4 waves/SIMD) and `gu_iq1s_k16` / `dn_iq1m_k16` to `56–64 VGPR / 91 SGPR`.
2. **Serialized PCIe BAR0 P2P copies (`~360–435 ms` across stages)**:
   - Attention `O_b` writes local `at.y` then copies `600–737 MB` over BAR0 (`85–116 ms`) with 60 CUs idle.
   - Engram `q5k_2048` writes `at.en` then copies `180 MB` over BAR0 (`25–30 ms`).
   - Experts `reduce` waits for all cold groups then copies `600–737 MB` over BAR0 (`88–124 ms`) even though ~70–75% of tokens have all 6 routed experts complete BEFORE the final cold group.
3. **Shared-holder read-only hot slab bounds (`sl1d_db1` failure)**:
   - `Tile::open()` did not register `session.imported_hot_va(r)` in a read-only `weight_in()` check.

## Structural Comparison (3 Architectures Evaluated)
1. **Split `K=16` jobs into two `K=8` jobs (`prefill_k16_to_2k8`) — DROP**: Doubles weight reads and decode ALU for only ~63 ms theoretical (`~186 us/6-tok` after history < 200 us gate); strictly dominated by bringing `Q=8` + LDS `sum[]` + 64-thread WGs directly to `K=16`.
2. **Card-1 Row Ownership Rebalance `own(1)=42%` (`prefill_card1_row_rebalance`) — DROP**: Cuts `2x push_partial(y)` on Card 1 by `-46 ms` but increases `push(x)` (`2*own(1)`) by `+57 ms` and Stage A share by `+15 ms` (net `+26 ms` regression).
3. **`prefill-q8-owner-bundle` — SELECTED**:
   - **`Q=8, H=2` (`s_load_dwordx8`) + LDS `sum[]` spill + 64/128-thread fine WGs** across `tile_gemm`: halves SMEM ops (`128 x4 -> 64 x8`), drops SGPRs `97->65..73` and VGPRs `63->45..54` (0 spills), gives 4x finer WG grids on zero-LDS formats (`gu_q1_0`, `dn_q1_0`, `gu_q5k`, `dn_q5k`, `q5k_*`, `q8_5120`, `bf16_5120`) and 2x finer on LUT formats (`iq1s`, `iq1m`, `iq2xs`, `iq2xxs`), keeping 100% bit-identical FP32 FMA and per-block `sum += acc` order.
   - **Owner-directed BAR0 stores on Attention `O_b` (per 2-strip chunk) and Engram `q5k_2048`**: writes each owner's 16-aligned token slice directly to `partial(s, r)` (peer BAR0 mailbox or local `at.y`/`at.en`), eliminating `push_partial_range` in Attention (`-85 ms`) and Engram BAR0 copies (`-25 ms`).
   - **Incremental direct-to-mailbox `vj_ds41_tile_reduce_dir` in `experts()`**: groups tokens by the last expert group `ready_group[t]` touching any of their 6 experts; launches `reduce_dir` writing directly to `partial(owner, r)` immediately after each group finishes so ~70% of expert BAR0 TX overlaps behind the remaining cold groups (`-65 ms`).
   - **Cycle 2 bundled wins + shared-holder `add_import`/`weight_in` fix**: carries `+64 B` sL1D stride, paired Gate+Up, 2-strip `attn_cap=608`, streaming double-buffered cold groups (`stream_exp`, `-70 ms`), branchless pipelined `value` (`-16.5%` measured), and read-only `imported_hot_va(r)` bounds verification.

## Conservative Forecast (DERIVED, 100% Exact FP32)
- `experts`: `-370 ms` (`-235` GEMM, `-70` `stream_exp`, `-65` incremental `reduce_dir`) -> `46.25 us/layer` (6-tok).
- `attention`: `-250 ms` (`-130` Q5_K GEMM, `-85` owner-directed `O_b`, `-35` pipelined `value` + `attn_cap=608`) -> `31.25 us/layer` (6-tok).
- `prepare + router`: `-80 ms` (`-25` owner-directed Engram, `-55` 64-thread `bf16_5120` + `Q=8` `q8_5120`) -> `10.0 us/layer` (6-tok).
- **Total**: **`-700 ms`** at `n=1200` (`2,965.8 -> 2,265.8 ms`, `404.6 -> 529.6 tok/s`, **`-3,500 us` per 6 prompt inputs**).
