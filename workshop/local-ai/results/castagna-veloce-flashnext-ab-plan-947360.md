# Castagna-veloce Flash-Next A/B plan (947360, 2026-11-14)

Goal: measure the fork's expert-grouped MoE GEMM prefill (its +21-22% Ornith win)
against our Strata endpoint's prefill, and its i-quant MoE decode kernels
(IQ3_XXS = exactly our quant) against our 48.1 t/s real OMP decode.

## Capacity reality (measured, not assumed)

- UD-IQ3_XXS: 78 GB file vs ~59 GB usable VRAM on 2 cards -> does NOT fit fully.
- UD-IQ2_XS: 71 GB -> does NOT fit either.
- So the fork CANNOT serve our Flash-Next fully resident on 2 cards (Strata's
  split-pack/expert-profile architecture remains the only way we do that).
- The A/B is therefore a KERNEL comparison, not an endpoint replacement:
  prefill rate at matched context, decode rate with matched offload settings.

## Harness (from 9de4c4, verified present)

- Build: $HOME/src/castagna-veloce/build-gfx906/bin (llama-bench, llama-server)
- Container: mixa3607/rocm-gfx906:6.4.4-complete (host ROCm 6.4.1 lacks gfx906 Tensile)
- Env: LD_LIBRARY_PATH=/opt/rocm-6.4.4/lib, GGML_CUDA_VIRTUAL_PER_GPU=1
  (else it emulates 6 virtual devices/card at 10.9 GB each)

## Arms (one change per comparison, both inside the same container)

1. fork llama-bench, UD-IQ3_XXS, 2 cards, -sm layer, --n-cpu-moe N (N sized so
   VRAM fits: start N=8..16), -fa on, -c 32768, -p 2048 -n 128, no drafter
   -> pp2048, tg128 (prefill is the headline; decode will carry CPU-expert cost)
2. stock llama.cpp same flags, same model, same N -> the honest same-harness
   baseline (do NOT compare against Strata numbers directly: different engine
   family, Q224 rule "a number without its regime is not a result")
3. Optional: fork with -md MTP Q8_0 --spec-type draft-mtp (drafter from the
   unsloth repo rev 38bb39ee; check if we have it locally first) -> tg128 with
   MTP, compare against fork-no-MTP for the MTP delta on this fork

## Gate

- If fork pp2048 beats stock pp2048 by >10% at matched settings: the prefill
  GEMM is worth pursuing for Strata too (port idea, log as LEAD for the Strata
  workstream).
- If fork tg128 with CPU experts lands anywhere near our 48.1 t/s Strata real
  OMP (unlikely: CPU experts cost ~50% decode on llama.cpp), note it as an
  anomaly worth understanding.
- Either way: record with bench_record.py, verdict cites both run ids.

## Safety

- 150 W burst, each llama-bench arm is < 3 min -> policy OK.
- Guard active; TRIPPED absent (checked).
- Endpoint stopped during arms; restart after.
