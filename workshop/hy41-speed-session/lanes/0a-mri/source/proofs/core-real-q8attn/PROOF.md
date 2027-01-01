# core-real-q8attn + pinned inputs: q8 bit-exact attention-matrix suite and no per-step input upload

Baseline MEASURED first8 (real weights, arm ffn+dense+slice+heads+site4+early+screen):
card median 10388 us, recording 347 us, table rows 63 us, whole 10816 us/token (92.5 tok/s), golden PASS.
Changes:
1. New switch `q8attn` rewrites q_a+kv_a+gate (+index_k on sparse layers) into one
   vj_hy41_q8_attn_in_16 launch, q_b into vj_hy41_q8_short_q4 and k_b into
   vj_hy41_q8_k_exact_32 (q8 lane bit-exact suite; values/out stay as they are).
   q8attn can also coexist with heads (heads keeps q_b/k_b/values, q8attn does q_a group);
   the card run uses the no-heads arm `ffn+dense+slice+site4+early+screen+q8attn`.
2. StepInputs (9408 floats = 37632 bytes) is allocated once in pinned host memory mapped on all
   three cards (`alloc_userptr_pinned(..., true)`); the host memcpy replaces the three synchronous
   upload_to_vram copy launches per step. No silent fallback: allocation failure ends the run.
Forecast DERIVED from q8 attn_stream1 (bit-exact suite saved 549.6 us vs step8 base) and first8
recording 347 us: claim 10816 -> 10350 us whole (466 us saved, refuted if < 200 us). Host recording
subclaim: 347 -> below 250 us.
CPU: q8 guarded real-weight proof PASS (worst 1.22e-7 vs nb12, bit-exact vs absorb);
gatecheck all modules ok; launch cache 3,654,318 launches equal fresh lists for 6 arms (including
combined q8attn+heads); engine build PASS. StepInputs offsets were already guard-page proven by
test_hy41_step_emu; all cards read the same pinned buffer at its mapped VA.
