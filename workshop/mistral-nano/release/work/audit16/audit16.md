## Audit: `8a3dabe..0a61bce`

**P0 — None confirmed.** No wrong-output or hang regression found in the supplied binaries.

### Confirmed findings

**P1 — Compiler-gate coverage overstated.** `../work/irdyn.json:2–9` declares 3,456 bytes uniformly for GEMVs. Actual launches vary (`tools/m5n/vj_m5n_engine.cpp:912,940,956,1870`; `ops/gemv_q8_fused.hpp:41`).

- A one-row merged MoE down projection with 1,632 columns requests 1,836 dynamic bytes. Rerunning the gate gives `max_ds_end=2052 > 1900` including static LDS.
- Four rows of 3,072 columns require 13,824 bytes, not 3,456.
- Stage2 also receives dynamic LDS at engine line 1392, omitted from the declarations. Attention lanes' 24,576 bytes are correct.

The 2,048-offset store is guarded by column bounds (`vj_gemv_q8_body.hiph:230–235`), so this is a **real static-gate discrepancy, not demonstrated memory corruption**.

**P2 — Duplicate kernel.** `vj_m5n_lanes.hip:6–8` includes `vj_m5n_lanes_body.hiph:13` outside the partition guard. Both `lanes.co` and `lanes2.co` export the 19,592-byte `vj_m5n_stage1_lanes`. Engine line 472 loads only the former. The other splits match; nothing missing.

**P2 — Reservation documentation inaccurate.** `../work/irrec.py:2,16–17` records allocations without enforcing its stated four-register limit. Example: `attn_chunk` uses 62 VGPRs but reserves 88. Nevertheless, all 38 applicable records match the ELF, and none reduces modeled workgroup residency. No reservation hides a confirmed violation.

**P2 — MTP counting.** `../work/live/limit.py:11–21` imports verification costs from another run and omits six terminal zero-draft steps. Correcting with `sum(k_hist)` gives 1.5696×/1.6653×, unchanged rounded.

### Verification and theoretical risks

- `vj_m5n_fmv.hiph:29–46`: traced identical compiled multiply/FMAC dependency trees, accumulation and shuffle order across all three entry points, including set4.
- `vj_m5n_moe_body.hiph:289–387`: matching block indices, eight DOT4 operations per block, fused accumulation and reductions for ntok 1–4 and 32-row tails. The unused fourth activation for ntok=3 remains a theoretical uninitialized-read concern.
- `vj_m5n_ar.hiph:37–40,109–139`: all 15 affected kernels reload on loop backedges; 34 single-instruction cell loads and 24 flag loads retain `glc slc`, appropriate waits, and barrier ordering before payload reads. Future compiler behavior is not guaranteed by `VJ_OPAQUE` alone.
- Strict gate: 36/36 objects, zero waivers. Private static gate reproduced 133/133 under supplied declarations.

LOCAL USE: PASS  
COMPILER GATE: QUALIFIED — static contracts pass; launch-size coverage incomplete, speed unproved.  
MTP LIMIT: Estimates reproduced, not a universal ceiling. Different step starts, better draft selection, or cheaper verification could raise it; 2× is not disproved.
