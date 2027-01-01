# Raw M=1 Turbo only — offline candidate

Pair the staged vj_ds41_raw_wob_mega.hsaco with dispatch.diff and the dynamic 8-wave down consumer. Do not enable with an old HSACO: legacy select6 treats packed caps as uncapped. The dispatch patch targets the standard fused receiver only, not T64, 160, or split control. VEGAJET_DS41_EXPERT_WEIGHT_MIN is a fraction [0,255/256], rounded to nearest Q8; 0.125 encodes 32. Unset/zero leaves the descriptor intact. Thresholding precedes route_scale; surviving relative weights sum to one, stored weights sum to route_scale. A hard cap of one wins over the protected pair. Bias may cause noncontiguous survivors. Shared slot unchanged.

From this directory with VJ_ALLOW_GPU=0:

```
../fast_lab/compile_hsaco.sh "$PWD/vj_ds41_raw_wob_mega.hip" "$PWD/vj_ds41_raw_wob_mega.hsaco" --max-vgpr 40 --kernarg-map kernarg.map
c++ -std=c++17 -O2 test_select6.cpp -o test_select6 && ./test_select6
git -C ../repo apply --check "$PWD/dispatch.diff"
sha256sum -c SHA256SUMS
```

Strict gate passed; see compile.log. Diagnostic audit flagged low x4/wait (0.39), zero hazards. ELF hidden_block_count_x=368; zero spills. isa.txt 0x3cec–0x3d04: four peer reads before EXEC mask at 0x3d14. This full-wave correction is independent of gating and differs from the original receive source even at zero threshold. CPU checks compare select6 given identical sigma/bias, not full GPU logits or token parity. Patch hunk smoke-tested in isolation, not a full engine build. Repository privacy audit passed. No GPU measurements. Compare against a corrected threshold-zero control before attributing changes to skipping; measure active slots, bytes, throughput and KLD separately from Lossless. The 5% quality budget is unverified.
