# core-real-arms: slice, heads, site4, early and screen arms on the real model

Baseline MEASURED first6 (real weights, arm ffn+dense): card step 14.373 ms, host 0.389 ms,
whole wall 14.76 ms; all short reference tokens exact.
Forecast DERIVED from synth step8: the arm with screen+slice+heads+site4+early takes 0.84x
of ffn+dense+screen (all-four 9871 us vs 12070 us synthetic short), so real card step ~11.9-12.0 ms,
whole wall ~12.3 ms (claim 2.46 ms saved; refuted if not 0.5 ms faster or any token changes).
CPU: runtime gatecheck of every module; launch cache patch equals fresh StepBuilder/fused_arm lists
in 2,426,290 launches across short, <64 prefix and scan regions for plain, ffn+dense,
ffn+dense+slice+heads+early+site4 and ffn+dense+attn (0 differ). Engine stages site4 HC matrices and
head screen side per card before the first step; screen is disabled only on dumped positions so golden
logits stay comparable. Card job runs short golden cases and long/long2 (1200 tokens) in one load.
