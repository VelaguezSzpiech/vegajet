# Proof: hy41_head_screen6_v2 (FP16-bias v_dot2_f32_f16 screen6 + 60x256 coalesced pick6)

## Diagnosis from combo1.log (MEASURED)
- `head6` v1 (`9f5b7694`) beat `screen8` by 17..26 us greedy (142.88..151.04 vs 159.84..176.96 us) while saving 29.2 MB VRAM, but missed the 141 us target by 1.88..10.04 us because:
  1. `pick6` took 19.04 us even at `kept=1` (vs `pick8` 11.36 us): all 630 WGs redundantly computed `exact_bf16_row(br)` 630x (5040x at k=8), striped `hi[lane*tiles+t]` amplified cache-line traffic 16x (2520 B stride), and the seed row `br` was recomputed during replay.
  2. `screen6` took 123.84 us for 94.994 MB (767 GB/s vs 834 GB/s `screen8`) due to 3.31 VALU/weight (`v_bfe_i32` + `v_cvt_f32_i32` + `v_fmac_f32` + 5 ops for q15), 64 `s_waitcnt`, and 9252 B unrolled `.text`.

## Structural fix
- **`screen6` v2**: pack unsigned 6-bit `u = q + 31` directly into IEEE FP16 mantissa positions (`1.0 + u/64.0`) and unpack pairs via `v_bfi_b32` + `v_dot2_f32_f16` (25 VALU ops per 16 weights = 1.56 VALU/weight, zero `s_load` in inner loop using `v_readlane_b32` from 3 activation VGPRs, exact `|x - xh| * |w_hat|` error bound stored per row -> 95.155 MB, forecast ~113 us).
- **`pick6` v2**: launch 60x256 WGs (1 WG/CU, 4 waves/WG): 3 waves collaboratively compute `exact_bf16_row(br)` once per WG in exact `h1` 12-block sum order; skip `r == br` during replay (storing the cached exact seed directly); scan `hi[t*64+lane]` coalesced across strided tiles `t = wg + i*60`; balance surviving rows across all 4 waves via an LDS queue (forecast 5..9 us greedy, ~118..122 us total < 141 us target).

## Correctness and addresses
- Exact `h1` bit-parity on all kept logits, zero missed ties, and `<=1e-6` vs double verified across all 120,832 real GGUF rows x 6 distinct golden inputs (`k=1, 8, 32`) + synthetic ties with guard pages (`balance/work/head-screen6-v2.log`).
