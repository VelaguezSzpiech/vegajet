# Tested kernels of the DeepSeek engines

gfx906 code objects exactly as they ran in the measured engines. `vegajet-run` checks them against `SHA256SUMS` and uses them on top of what your own build makes.

- `live/`: 48 of the 390 kernels of the pruned DeepSeek server. The other 342 are built from `ops/kernels` and come out byte-identical with TheRock 7.12 (list: `../kernels.txt`). Of these 48, four build identically but are over the 40-register target of the strict build gate; 42 were built from earlier states of the sources in `ops/kernels`, so today's sources give other code; `vj_ds41_raw_wob_mega_v2` and `vj_ds41_raw_wob_stage0_v2` have their closest sources in `src/`, which do not rebuild them byte for byte.
- `iq1m/`: the 42 kernels (set hs42) of the experimental IQ1_M engine, mostly built with ROCm 6.4.1. With TheRock 7.12 two of its kernels need scratch memory and fail the gate.
