# Four groups/head for saturated FP32 CSA

MEASURED UPDATE 25: 13.9 vs 9.3 ms CSA per token at 1000+ vs first 200. Only charge the difference to the longer row loop. The sealed short overhead 626.1 becomes 741.1 us/layer; this is a long-context scenario, not a change to the seal. Same default RAM/reads 7628.38 us, no index scaling claimed. The 1M result still needs separate selection pricing.

DERIVED: each wave now serializes up to 160 rows in one group/head, 24/16/24 active groups. Use the sol_csa scheduling idea: four independent groups/head, each evaluating exactly the rows of one old wave, four scores per iteration and applying the updates in their original order. At most 40 iterations. No credit for the full factor four: model just CU fill on the large ranks, 60/24 = 2.5. Thus 4600 * (1 - 24/60) = 2760 us gross. CU fill is conditional, not a measured issue rate.

Debit 20 us per split site (38 per token):

* Max 96 groups, 40 iterations, four LDS barriers per iteration protecting the 4 score/value rows (two pairs serialized to keep hs25's 5240-byte cap; the full tile passed strict but failed the compiler gate). 24*640*512*4*2 = 62.9 MB LDS reads+writes, 4.70 us at 32 banks * 4 B * 60 CUs * (6.7e6 / 3840) cycles/us. Charging even a whole 256-lane issue per barrier at peak is another 0.59 us. Bank conflicts and waits can be much larger.
* Four 520-word slots/head, round trip 399360 B plus 3 redundant loads per head of 2048 B Q and up to 2048 B selection each = 694272 B, 0.89 us at 787 GB/s (UPDATE 10). Fits existing ED scratch. No new exchanges or dispatches.
* One non-spinning last-arriver reduction per head, 4 releases and a final acquire with workgroup rendezvous. Budget one sealed inter-card allreduce synchronization allowance (12 us, 3x_mi50_gfx906.json) for this local synchronization, not a measured atomic latency. Round total up to 20. Prior Q staging barrier subsumed by LUT publication; old four-wave merge barriers removed only in split mode, because the waves no longer own separate accumulators, the leader group reads published planes instead. No outstanding reads on return to inverse RoPE, ordered by next dispatch barrier. Short path unchanged.

DERIVED 2760 - 760 = 2000 us, 741.1 -> 691.1 us overhead per layer, 37272.38 -> 35272.38 us. Reject below 2 ms saved in matched long runs, >2% short regression, stale publication, selection changes or failure of original CPU tolerance. Not additive with other proposals. Use ram-prove and prove_objects.py on the existing symbol per UPDATE 24.
