# D04 fixed2gate validity correction

This amendment supersedes the proposed device stop threshold of 2.0 in FIXED2GATE.md (SHA-256 7778eecad76ddb4153a30dd1a00339501ab6d212de8278233f7c9a7f5ad23851). The incompatible proposal was rejected before implementation or testing. The source constraints are pinned by prepare.py.

At core/hy41_draft_check.hpp line 634 the native plan validator admits only finite limits from zero through one. The preparation path in core/hy41_draft_engine.hpp runs check_launch_plan before the current round's threshold is copied into the prepared launch. A post-check patch must still satisfy that contract. No launch or validation code will be relaxed.

Use the maximum legal threshold of **1.0** for the gated device slots and the native skipped-slot integrity check. Any slot-zero confidence below one stops computation after that slot. Exact FP32 saturation at one continues to the second slot and may also continue to the third. Keep and report this fallback. Only slot zero is offered to the two-row target, exactly as with fixed2. The host checks finite confidence in [0,1] and native token/marker consistency for every slot and every executed round. No confidence threshold applies to the target comparison of that one proposal. The existing card agreement and scratch reset checks remain unchanged.

On the exact fixed2 historical fixture (SHA-256 39f66bf46f96c544ec9e6b8fc3770a98146b6e6eeff2b2cc38b6c29b84b3ffaa), an independent FP32 bit check counted **one** saturation event in the tool span and none in code or English. The amended prediction is 444 slots for 443 eligible rounds, down from 1,329 computed slots, with exactly 98 wasted target rows before and after. The gate can skip two, one or zero slots on an eligible round. These are counts, and the unchanged work in prefill, launch preparation and verification prevents treating them as speed estimates.

All paired comparison, exact-output, failure and promotion criteria in FIXED2GATE.md still apply. The actual HIP stop and idle bodies require independent CPU emulation before any consideration of a private native trial.
