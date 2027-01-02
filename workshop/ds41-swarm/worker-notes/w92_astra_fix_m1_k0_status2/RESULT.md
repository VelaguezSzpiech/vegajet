# M=1 k=0 — offline diagnosis and fix

**Confirmed fast status-2 path when PMC_KILL and LEAN_M2 are enabled.** Check the failed process's flags and loaded symbol/hash: these two flags were not specified in the brief. If it already selected down4, this particular defect does not explain that run. No GPU execution or live packet trace.

`core/ds41_dispatch_hot.cpp` used `M <= 2` for both lean selectors. The repository build's `vj_ds41_verify_pmc_down2.hsaco` (SHA256 1acd401536d8ed73ddbdbbccecbcb698909fd9619055b98b7b60a2b7023173e7) predates the M=1 header change. gfx906 disassembly: M at offset 0x50, `s_cmp_lg_u32 s8, 2` at 0x1884, branch at 0x1898 to 0x4028, immediate 2 at 0x4050 and `global_store_dword ... glc slc` to status at 0x4058. No wait needed. All ranks can reject locally; reporting rank 0 doesn't isolate the fault. The existing down4 checks unsigned M-1 <= 3. Rebuilt down2 checks M-1 <= 1.

`lane.patch` restricts lean GU/down2 to M=2; k=0 uses normal PMC GU/down4, already bound for M=4. No changes to BAR0, status, fences or timeouts. Rebuild host; ensure GU/down4 use M=1-capable objects. Optional fresh GU/down2 pair under `hsaco/` with 3-column SHA256SUMS; merge manifest entries, don't replace the full manifest. Invalidate cached dispatches on reload. Confirm M=1 symbols and rerun pos=21/token parity before promotion.

## Writer and collective audit

- `vj_ds41_verify_down_v5.hip:337,339` (including PMC) and `down_v4:294` store 2 directly on failed validation/invalid IDs. `down_v3:128,153` calls sticky_abort. GU prep/compute and verify_m mark 1, not 2.
- `hc_collapse_v2:82,259,409,494`, `macro_router:137`, `flat_hc:91`, `hc_split_m:128`, `hc_combined.hiph:31` OR 2 only on prior scratch tile failure. They do not time out independently.
- `ar_post_m` and variants use BAR0 publish/wait. `combine_v5[_opt]` lives in `ar_post_v5.hip`, not a separate file. Its MoE path rejects an already bad partial before polling. V5 optimized polling can fail on zero epoch, existing sticky bit or 200,000,000 ticks (2 s), not a 9 ms timer. WOB V6 shares V5 helpers.
- `core/vm_engine.cpp:23339-52` gates WOB AR V6 and MEGA to M=2..6 on **every** rank. HC/router prep fusion excludes M=1 (`core/ds41_verify_macro.hpp`); standalone M1 router does not enter the fused HC verdict path. Attention and FFN use common variant selection and dispatch-order epochs, not rank-0-specific symbols. Cold preflight at 24862 checks collective positions and epoch equality, not symbol identity. HOST_ZERO full hits can skip the full scan; per-rank optional symbol availability and actual replay bytes cannot be proved from 623 counts alone. No rank-specific M=1 BAR0 branch found.

## Evidence

- `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/lane.patch"`: passed.
- Extended `test_ds41_verify_lean_m2_cpu`: original host library fails new M=1 assertion (exit 1); patched translation unit passes (exit 0), including M=1 vs M=2/6 row-zero numerical replay. Not full-model token parity.
- TheRock 7.12 gfx906 strict gates with PMC ABI map passed (`gate.log`): GU2/down2 39 VGPR each, LDS 6912/3340 B, text 10988/10360 B, zero scratch and BFE64. Repository privacy audit PASS (`privacy.log`).
