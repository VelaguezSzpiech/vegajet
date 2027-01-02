# Iron Rule proof: dspark-attn-split

Change: draft body attention split-K over 6 contiguous key segments per (row, head) with
partial combine + quantisation (replaces attn_rp + woa_prep), a once-per-step RoPE cos/sin table,
a fused wq_a+wkv launch, a fused norm_q+kv_nr launch, and final pre-mix inside the last AR2 post.

Forecast (irongate/sim model with timing-only fp8r stub; real fp8r runs once per thread in both
old attn_rp and new comb, so it cancels):
- attention+prep: old 3*(73.745+3.880)=232.875 us/draft; new 3*(17.605+6.744)+2.419=75.466 us;
  saving 157.409 us/draft.
- dense wq_a+wkv: old 3*(40.455+26.617)=201.216; new 3*55.407=166.221; saving 34.995 us.
- norm_q+kv_nr: old 3*(5.141+4.033)=27.522; new 3*5.160=15.480; saving 12.042 us.
- misc_pre in last AR2 post: 3.822 us once per draft.
Total forecast saving 208.268 us/draft (booked 204.446 by the measured-history class model).

CPU: CPU-emu parity tests PASS (attn split/comb/rope_tab relL2<=1.08e-5 from FP8 boundary flips
at split association, pk bytes exact; normkv bit-exact; fp8 qkv bit-exact; no FAIL).
Strict gates PASS on all 13 modules; mock pointer audit PASS 39111 checks, 0 bad.
Only summing association in attention changes (~1e-7 before FP8 rounding); no precision,
quantisation or expert changes. final_pre formula tested via card exactness when cards open.
