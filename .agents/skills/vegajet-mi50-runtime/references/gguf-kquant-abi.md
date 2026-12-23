---
name: vegajet-gguf-kquant-abi
description: Exact GGUF k-quant and Safetensors FP4/FP8 layouts, BF16 allowlist, AMDHSA kernarg/VA/AQL safety, epoch mirrors, rmsnorm_absorb, and loader config checks for VegaJet.
---

# VegaJet GGUF K-Quant, Safetensors, and Kernel ABI Rules

## Block Layouts and Loader Rules
- GGUF k-quants and Sub4: `Q4_K` (12) = 144 B, `Q5_K` (13) = 176 B, `Q6_K` (14) = 210 B, `Q8_0` (8) = 34 B per 32 weights, and `VJ_Q4_DOT8` = 4.5 bpw XOR-8 for `v_dot8_i32_i4`. Cut TP K slices on one metadata-driven native K unit (32-aligned inside 256-value blocks) and fail closed. Refuse out-of-range sub4 metadata with `std::invalid_argument`; do not clip. Apply `Q2` capacity mode only via `--sub4 q2-capacity` (slice = `sub4_row_bytes*rows + 16`).
- Safetensors scales: probe `strip_suffix(name, ".weight")` + `{".scale", ".scale_inv", "_scale"}`; DS41 uses `X.scale`, not `X.weight.scale`. Treat `I8` as packed FP4 (2 E2M1/byte, low nibble even column) only when companion scale is `F8_E8M0`, `scale.rows == weight.rows`, and `scale.cols * 32 == 2 * weight.cols`; otherwise fail loud.
- BF16 allowlist: routers (`ffn_gate_inp`), `indexer.proj`, and norm families are lossless BF16 (0 low-16 bits; 131.58/296.72 MB exact). Keep `exp_probs_b.bias`, `hc_attn_fn`, `hc_ffn_fn`, `output_hc_fn`, and `engram_gate` FP32; mixing router BF16/FP32 reads corrupted MTP outputs. Extend the allowlist only after exhaustive low-bit checks.
- Config validation: never trust `ModelArgs` defaults; call `validate_config()` on every loader (`route_scale=1.5`, `swiglu_limit=10.0` asymmetric, `rms_norm_eps=1e-20`, `rope_factor=16`, `original_seq_len=65536`, `compress_rope_theta=160000`). Inspect `VJ_PLAN_AUDIT_JSON` and fail closed on host/kernel mismatches: `bar_host[ai].tile_rows=2048` vs kernel 256 silently disabled all 79 fused AllReduces; `replicate_mixer=true` triplicated routers, HC projections, and shared experts (+3.36 ms/step).

## AMDHSA Kernarg, Upload, and Shared-Buffer Safety
- Keep every by-value `Args` struct 8-byte aligned (`sizeof(Args) % 8 == 0`) so the AMDHSA hidden block starts cleanly. Distinguish `IoBlock` destinations so bounds-checked argmax/output writes cannot clobber other buffers.
- Build-time assert ELF `hidden_block_count_x` offset equals host `kernarg_bytes`. A 32-vs-24 byte mismatch put `gridDim.x` at the wrong offset, read zero, and pinned every CU in an infinite loop (multi-card reset and PC freeze). Also assert `grid_x % wg_x == 0` and that `BatchDispatch.grid_x` is workitems (`wgs*wg_x`), not workgroups.
- Epoch mirror: every standalone launch must set `tl.direct_kernarg`; on KFD, null `direct_kernarg` silently enqueues the 24 B VM slot, so post kernels see `rows=0, epoch=0`, skip GEMV+AR, and fake high tok/s. Patch per-token AR epochs into both `ar_epoch_mirror_host` and device `ar_epoch_mirror`; disable `straight_all_ar` whenever any by-value AR exists. Make `StepUploads::word()` handle `!capacity`.
- Zero-VA guards: fail closed before every `be_->download()`/`be_->upload()` if an address is 0. Inside `mtp_run()`, `s` is `*r0.mtp.st` and its `.mtp` sub-struct is zero-initialized; read `r0.mtp.*`, not `s.mtp.*`. This class caused an MTP page fault.
- AQL and stale artifacts: the KFD queue ring is 2,048 packets. Never submit `dispatches/tok * M >= 2048`; M=64 prefill emitted >3,300 and hard-froze the machine. Flush/chunk before the limit, reserve capacity before writing kernargs, fence pending packets before idle, and sync 512-dispatch chunks without rearming signals. Verify SHA-256 manifests for every `.hsaco`/`.o` before a run and check `_nolicm` loader precedence.
- Activations and `rmsnorm_absorb`: only `wg == 0` writes shared `fn_q/fn_sc`. Do not absorb `ffn_norm` on MoE layers, fold `attn_norm` into Q8_0 (0.68% L2 error) or BF16 router weights, or skip dense `blk.0/1` `ffn_norm.weight` by matching absorbed `attn_norm`. Validate dispatch grids from the kernel/plan rather than memory.
