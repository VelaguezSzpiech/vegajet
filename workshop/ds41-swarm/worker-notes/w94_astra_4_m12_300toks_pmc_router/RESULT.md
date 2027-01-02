# M12 offline candidates — e87223d

`lane.patch` passed `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check` at e87223d. `hsaco/` contains the three gfx906 objects, built directly with TheRock 7.12 hipcc --genco and unbundled. Reproduce in this directory with `bash verify.sh`; see `build.sh`, `verify.log`, `SHA256SUMS`, `*.isa`, `*.notes`, `oracle.cpp`. All four symbols already occur in ops/kernels/hsaco_gates.txt. No host/grid changes or new entry points.

|object suffix / entry|VGPR|LDS bytes|kernel text|whole .text bytes|
|---|---:|---:|---:|---:|
|pmc_gu12 / vj_verify_pmc_gu12|37|13312|9292|13388|
|same / vj_verify_pmc_prep12|13|3232|3920|same|
|pmc_down12 / vj_verify_pmc_down12|40|15992|6668|6668|
|macro_router / vj_verify_macro_router|40|1764|15616|15616|

Every object passed the requested strict gate plus ABI-map and 16099-byte LDS checks. By-value offset 0, GU/prep 192 bytes, DOWN/router 112. Zero SGPR/VGPR spills, scratch, FLAT and signed/unsigned BFE64. Working-tree privacy audit passed (history baseline unavailable in isolated snapshot).

**Router scope:** `-DVJ_MACRO_STANDALONE` exports the requested M12-compatible primary kernel only to meet the whole-section text ceiling. This is a replacement for the M12 path, not a symbol-complete replacement for mixed deployments using optional `vj_verify_macro_router_v2` or `vj_verify_macro_hc_router6`. The source keeps those entries by default. Do not deploy the supplied router where those optional paths are required.

## Changes and tradeoffs

- GU: singleton fill distributed over 160 lanes. Other groups alternate two four-owner activation banks. Each publication retires the preceding bank, including across row groups and panels (20 slices/panel). Issue gate/up x4 and metadata before publishing activations: vmcnt(6/5/4) in ISA. One barrier per slice instead of two. Risk: 5–6 and 9–12 owners require one more weight pass than six-owner panels; shared M12 now has 60 slice barriers vs 80.
- DOWN: compile compact owners once per WG, alias candidate/position LDS with the later activation tile and remove the per-task owner publication barrier. Three waves stage code halves, fourth stages scales/sums. Three x4 activation loads per active loader overlap all three weight blocks before LDS publication (vmcnt 8/7/6). Retain retirement barrier and owner/slot order.
- Router: independent waves issue five x4 reads per chunk, reusing BF16 weights across the token pair; no dot-loop barriers (was ten at D=5120). Wide stable rank uses population/index keys, with four consecutive LDS reads. Risk: direct activation reads depend on cache reuse rather than explicit WG sharing.

## Evidence boundary

CPU replay passed 4,095 nonempty owner masks, 3,000 stable-rank schedules and M=7..12 packed GU/DOWN arithmetic checks using the repository oracle helpers. Staged vs direct BF16 logits and top-six IDs/scores matched bitwise on synthetic rows (including D=5120, odd tails and ties). GU and router negative controls detected one-bit corruption. The compiler warning is for the unused renamed repository test main; the harness invokes the numeric helpers, not its environment/dispatch test.

No GPU execution or timing. CPU replay validates the modeled transformations, not compiled GPU behavior, race freedom on hardware or end-to-end accepted tokens. The requested 7.5/4.5/2.0 ms and 300 tok/s remain unverified. Even if all three targets hold, their combined 5.25 ms saving alone implies 34.31–38.26 ms from the supplied baselines, not 30–32 ms. Coordinator should A/B each object separately with token comparison before combining.
