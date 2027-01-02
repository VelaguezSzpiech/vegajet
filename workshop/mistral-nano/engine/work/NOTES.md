# engine lane notes
- state: reading refs. refs in work/ref (vLLM fork mistral/Mistral5-NemoChonk-Preview mistral_large5, llama.cpp PR35028 diff).
- headers of checkpoint in work/headers.json
- next: write CPU oracle (numpy) work -> src/tools/m5n/
- 00:15 DONE: tools/m5n/{m5n_oracle.py,m5n_tok.py,m5n_twin.py} selftest OK. refs: work/ref, tekken.json in work/.
- UPDATE 2: input is GGUF /srv/ai/work/mistral5-nano-gguf/ (verify.log). llama.cpp PR35028/35052 as cross oracle.
- next: GGUF backend for the oracle; llama.cpp PR build for cross-check; then engine (VegaJet) side.
- 00:30 GGUF oracle done; tensor map verified complete against the real header (work/ref/gguf_head.bin).
- GPU: card 1 only (UPDATE 4). next: C++ model description + engine (CPU backend, then HIP) wiring lane kernels.

## 2026-12-22: engine decodes on card 1 (branch m5n/engine, committed)
- vj_m5n_engine + tools/m5n/build_engine.sh; merged gdp 65f5e17, moe-attn f6e8c1f; rg=7; split 1376/1376/1344.
- work/synth6.gguf (--fixed-router, 6 blocks, random) vs work/ref_synth6f (--int8-act): 39 taps PASS at cos>=0.999.
- next: real GGUF parity (none downloaded yet); 3-card run; chunked verify + MTP draft; sparse indexer; AQL/no host
  exchange; llama.cpp cross-check of the oracle.

## 2026-12-22 round 2 (committed): AQL + BAR0 all-reduce + DSA attention + gdp round 2
- parity PASS on synth6 (ref_s6_2048, cos>=0.998); llama.cpp cross-check in work/llama_s6 (llama-m5n/ build).
- next: tools/m5n/parity_real.sh once the GGUF is verified; 3-card run (--devices 0,1,2) when card 0 is free.
