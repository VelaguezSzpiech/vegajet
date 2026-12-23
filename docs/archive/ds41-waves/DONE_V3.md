# Prefill BAR0 v3 handoff

- Audit review: grouped MoE CSR and AR descriptor uploads are staged until all pending dispatch slices and upload destinations have passed validation. Fast descriptor and staged upload destinations are checked across ranks before the first upload. IoBlock/status bases are checked before initialization, fast status use, and downloads.
- Added negative controls for zero peer fast descriptor, staged upload, and IoBlock VAs, and for late dispatch validation failure. The positive staged-upload path is also covered.
- CPU-only build and `test_ds41_prefill_safety`: PASS (synthetic checks, including M=16 plus tail parity; optional model pack absent).
- `bash tools/privacy_audit.sh`: PASS.
- No GPU, gpuq, or /dev/kfd work was performed. GPU behavior remains unverified.
- Bundle range: `d1a7d83..HEAD`; bundle location: `../prefill-bar0-v3.bundle`.
