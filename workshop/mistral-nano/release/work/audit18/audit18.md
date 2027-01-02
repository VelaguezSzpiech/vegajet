**The estimates reproduce; the claimed statistical exclusion does not.**

- **Independent recomputation:** 210 positions give 1.489× and 1.631× with free drafts. I reproduced both block-bootstrap intervals: 1.325–1.643× and 1.438–1.827×.
- **Tree optimality:** Enumerating depth caps as well as row counts corrects a weakness in `tree_opt.py`: cumulative-probability ordering alone ignores depth charges. Only five paid decisions change, yielding 1.494×; free drafts remain 1.631×. This is near-optimal for the assumed probabilities, not necessarily actual acceptance.
- **Uncertainty:** The 21 blocks come from just three prompts. Individual prompt estimates span 1.315–1.587× paid and 1.422–1.746× free. Illustrative prompt-level Student-t intervals are 1.12–1.84× and 1.19–2.05×. Three prompts cannot establish reliable population coverage.
- **Sequential replay:** Advancing by actual accepted length gives **1.429× paid, 1.580× free**, counting final overshoot. Skipping easy positions generally hurts here, although individual prompts can improve. Even clairvoyantly choosing size and depth within probability-ordered trees gives only 1.781×/1.939× over fixed 70-token windows. Unrestricted hindsight candidate selection reaches 2.195× paid.
- **Sensitivity:** Optimistically extending missing branches with probability-one continuations changed no selected trees. Nine rows, alternative orders and held-prompt probability calibration produced no material breakthrough; calibration yielded 1.495×/1.642×. Deeper extrapolation remains unverified.
- **Costs:** Rows 5–8 are optimistic extrapolations versus four-chat timings even after subtracting average drafting cost. Discarded lookahead is uncharged. At one-third incremental cost, independent positions reach 2.009× but sequential replay only 1.910×.
- **14-prompt chains:** Independently confirmed 1.128× measured ungated, 1.571× perfect filter and 1.667× with free drafts; all IDs match.

**Strongest wording:** No tested realistic policy approaches 2× on these prose traces. Reaching it likely requires substantially cheaper speculation or better predictions; neither necessity nor a population-level 95% exclusion is established.

CLAIM: SUPPORTED WITH CHANGES - estimates reproduce, but three prompts cannot justify the statistical exclusion or a universal cost threshold.
