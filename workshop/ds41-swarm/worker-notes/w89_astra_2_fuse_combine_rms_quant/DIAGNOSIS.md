# Scope and rejected variants

The launch-count target assumes a producer/consumer edge that the verify lowering does not have. `core/vm_lower_ds41.cpp` emits `ac<$hc,$fpre` then `arq,ars<ac` inside the attention HC pre. The Q/KV projections consume that Q8 pair before the separate projection RMS. Dense prep is for raw input (e.g. WO-A → WO-B). The missing datum for a larger savings claim is an actual packet/VA trace identifying additional adjacent producers for those separate tensors, plus a silicon timing comparison.

Two discarded assembly-only staging experiments exceeded the 40-VGPR no-spill budget: two LDS slabs plus three register slabs spilled 18 VGPRs; two LDS slabs plus one register slab spilled 4. Neither variant is in the patch or HSACO. The delivered variant uses existing per-rank scratch and has no spills. A next experiment would schedule the collapsed row's two-pass RMS and emission separately from the dot epilogue to reduce live ranges. This is not a GPU benchmark.
