# packer notes
- Task changed (UPDATE 2): load published GGUF directly; no safetensors pack. Done + committed: core/m5n_gguf_load.*,
  tools/vj_m5n_gguf.cpp, twin at /srv/ai/work/mistral5-nano-twin/, INTERFACES.md section. Bytecheck: work/bytecheck.log.
- Cross-check: python3 work/xcheck.py TWIN.
- Next: GPU load test (card 1 only, gpuq), then full `check` on the real GGUF after verify.log says OK.
- Download: /srv/ai/work/mistral5-nano-gguf/resume.sh
- Build: ninja -C work/build -j2 vj_m5n_gguf
- 00:20: twin check bit-exact, twin upload on card 1 OK (commit caf14b2). Download of real GGUF ETA ~01:05.
  Next: work/verify_real.sh after verify.log says OK.
