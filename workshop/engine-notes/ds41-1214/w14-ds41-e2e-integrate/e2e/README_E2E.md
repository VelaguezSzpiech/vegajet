# e2e python half
- `gen_tiny_ds41_full.py OUT [--wo-a-bf16]` -> `tiny-ds41-1214-full/` (seed 1214); `run_pipeline.sh` = score (w7) + pack (w11 --trunk-w4) + verify.
- `ref_model.py --weights src|DIR [--fp32]`, `run_ref.sh` runs both variants -> `ref/{bf16,fp32}[_dirweights]/`.
- prompt A = seeded 16 tokens (`ref_trace_*.json: promptA`), prompt B = A + 3.
