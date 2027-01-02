# Iron Rule proof: dspark-body-u4-hc

Change: five coordinated kernel/layout upgrades in the DSpark TP3 draft body and commit ring
builder (`VJ_DSPARK_U4_OLD=1` restores legacy path; `set_old_path(true)` also toggles body+wkv3
in same-load A/B):
1. **16-byte (`U4`) transposed FP8 `wq_a+wkv` (`vj_dspark_fp8_qkv_u4`) + split-K reducing
   `vj_dspark_glue_normkv_s`**: replaces row-major `vj_dspark_fp8_qkv` (20x L2 amplification:
   63.9 MB L2 vs 9.3 MB DRAM) with 16-byte coalesced transposed loads, split-K=10 (280 WGs),
   and scalar uniform `X4` loads (`s_load_dwordx4`), reducing the 10 partials inside `normkv_s`.
2. **Parallel 1-pass HC (`vj_dspark_hc_fn_sh` + `vj_dspark_hc_site2`)**: folds `sh`/`sy` norm
   chunks into `hc_fn_sh` (grid 17x8) and replaces the 5-WG (3% CU busy) 2-pass `vj_dspark_hc_site`
   with 105-WG (grid 21x5, block 256) 1-pass `hc_site2`.
3. **Native BF16 `U4` split-K=128 router (`vj_dspark_router_bf16` + `vj_dspark_misc_route_s`)**:
   reads 1.31 MB native BF16 instead of 2.62 MB FP32 with scalar `X4` loads (128 WGs, 18 VGPR),
   reducing partials directly inside `misc_route_s` (128 threads, 24 B LDS).
4. **16-byte `U4` transposed commit `main_proj` (`vj_dspark_fp8_mp_u4_q12` / `q35`)**: scalar `X4`
   loads + split-K=4 (320 WGs, 92% memory busy at Q=2), replacing `mp2`/`mpk` (and halving
   `mp_red` split reduction 8->4 at Q=2).
5. **16-byte `U4` transposed commit 3-layer `wkv3` (`vj_dspark_fp8_wkv3_u4_q12` / `q35`) +
   `vj_dspark_kv_put_l3_s`**: replaces `vj_dspark_fp8_gemv2_l3` with split-K=10 `U4` loads
   (80x3 WGs), folding partial reduction into `kv_put_l3_s`.

Forecast (`irongate-sim` model `8a40d2d72d96`, `rc=0`, `failed={}`, exact compiled `work/tp3_hs/*.hsaco`,
receipts `dspark/work/sim_v6/{base,new}_v8.json`):
- `fp8_qkv` -> `fp8_qkv_u4`: `52.480 -> 24.829 us/layer` (`-27.651 x 3 = -82.953 us/draft`)
- `hc_fn + hc_site` -> `hc_fn_sh + hc_site2`: `(9.488+16.037)=25.525 -> (8.997+8.637)=17.634 us/site`
  (`-7.891 x 6 = -47.346 us/draft`)
- `gemv2` -> `router_bf16`: `14.945 -> 5.380 us/layer` (`-9.565 x 3 = -28.695 us/draft` gross,
  `~-22.7 us/draft` net after 128-split L2 partial read in `route_s`)
- Commit `main_proj` Q=2: `143.428+8.431=151.859 -> 88.522+7.066=95.588 us` (`-56.271 us/step`);
  at Q=5: `269.341 -> 183.040 us` (`-86.301 us/step`)
- Commit `wkv3` Q=2: `32.18 -> 11.436 us` (`-20.744 us/step`); at Q=5: `56.57 -> 20.902 us` (`-35.668 us/step`)
Total conservative net step saving: **227.0 us/step at prose Q=2** (**272.0 us/step at code Q=5**).

Verification:
- Exact same weights (E4M3+E8M0, BF16->FP32 exact bit-shift, FP32 HC), no quantization or expert changes.
- CPU-emu parity tests (`dspark/work/cpu_body_v8.log`, `-ffp-contract=off`): all 6 test suites PASS,
  `qkv_u4`/`mp_u4`/`wkv3_u4` `relL2 <= 1.29e-7`, `normkv_s` `y relL2 6.03e-8` / `kv bit-exact`,
  `kv_put_l3_s` bit-exact, `hc_fn_sh` `relL2 <= 1.3e-7`, `hc_site2` `relL2 <= 8.36e-8` / `q4 exact 1.0000`,
  `router_bf16+route_s` `logits relL2 2.61e-7` / `id_diff=0` (`bitEqIds=1`).
- Strict gate PASS on all 13 modules (`<=40 VGPR`, 0 flat, 0 scratch, 0 SGPR spill).
- Mock pointer audit PASS on both new path (`39642` checks, `bad=0`) and old path (`38226` checks, `bad=0`).
- `preflight.py` PASS on `work/port_b/iq` + `work/mods/body_v8`.
