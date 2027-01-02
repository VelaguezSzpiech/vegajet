# core-real-q8s: zero-extra-VRAM q8s suite in the real engine on the first11 arm

Baseline MEASURED first11 (real weights, 3 cards): card 10201 us, recording 265 us, rows 61 us,
whole 10579 us/token (94.5 tok/s), short + long1200 exact, golden PASS.
Change: engine arm `+q8s` (with `ffn+dense+slice+site4+early+screen+q8attn+engram+grids`):
- GPU in-place repack of enabled Q8_0 weights through one 23.9 MiB scratch per card (zero extra
  permanent weight VRAM); q8 lane verified repackers byte-exact against host q8s_pack_native.
- q8s_step_patch rewrites Stage A (q_a+kv_a+gate[+index_k] -> q8s_in4), q_b (one_f8x2), k_b
  (kb_loop), values (val), out (one_l16/l8), engram_kv (one_l8), layer-0 dense (one_l4/l8).
Forecast DERIVED from q8 card measurements: save 529 us on first11 -> 10050 us whole (refuted
if <200 us saved, or any short/long token differs). CPU: q8 guarded real-weight proofs PASS
(worst 1.608e-7), core test_q8s_arm 765,280 launches cached patched vs fresh 0 differ,
gatecheck all modules ok. q8s is refused for striped context (weights stand native there).
