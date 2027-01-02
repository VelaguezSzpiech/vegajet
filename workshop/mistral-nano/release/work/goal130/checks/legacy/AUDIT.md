# Historical Nano code-object audit

## Verdict

P0 count 0. Open P1 count 0. The fourteen mismatches in checks/compare.log are reproducible source differences inherited by the staged bank. All fourteen deployed code objects were reproduced byte for byte with gfx906 hipcc --genco on CPU. The independently rebuilt objects, the other 98 clean-build objects and the clean-build host match all 113 entries in n32fused/SHA256SUMS. No deployed object, production launcher or git source was modified in this audit.

## Source history and isolation

* All fourteen production objects also match the earlier work/long bank from 13:00 local time. Rebuilding the affected translation units with the ee9bc2d4 kernels alone recovered both standard GEMM objects and the MoE prefill object. It left eleven mismatches.
* Using the f2bb092f kernel directory plus the long-position lane headers from ee9bc2d4 matched all fourteen. The two headers are vj_m5n_lanes_abi.hpp and vj_m5n_lanes_rows.hiph. No historical host is necessary.
* The smaller successful build kept the release tree and overlaid only three files from f2bb092f0e195276e95dd8d73ca9286b3e029054 under ops/kernels/m5n. vj_m5n_attn_body.hiph accounts for the eleven stage code differences. vj_m5n_gemm_q8.hip supplies both default GEMM objects, including the wide variant. vj_m5n_moe_prefill.hip supplies the default MoE prefill object. Only the fourteen named translation units receive the extra include root, placed before the release include root. The packed N32, x-prefixed expert and r30 objects remain on current sources.
* The independent checker pins the three source digests in verify_legacy.py. The release manifest itself hashes to e65877c3b9bfb73899416a99171e9d88bfdb2351cdaf4e43a387fec2338990be. Checks compare entire ELF files. A clean build without the overlay mismatched exactly the fourteen original object names, which provides the negative control.

## Reachable changes

I compared ELF function bodies by symbol name, address, length and bytes. Across the fourteen objects, 31 exported functions had changed code. symbols.tsv records the old and new sizes and the first reference in the source, which can include a different module with the same symbol. The following dispatch analysis resolves the actual module.

* **vj_m5n_gemm_q8_wide_sk** is reachable during MTP prompt preparation. The long-swarm defaults select pre_gemm. The unblocked MTP eh_proj and kvik weights route to the baseline wide Split-K kernel. I extracted choose_sk from vj_m5n_engine.cpp and tested all 56 shape and row combinations at M5–32. At 3,072 × 6,144 it selects split 4. At 640 × 3,072 it selects split 8. The packed target uses pr32 and prwide. The other nine changed GEMM functions are bypassed under these defaults.
* **vj_m5n_stage1_quick** runs during scalar decode and the one-row tail. **vj_m5n_stage1_m** can handle two to four rows in a partial prefill chunk. The packed host keeps attn_waves at zero there and dispatches its packed KV writers separately. The legacy Q8-only attention writes remain guarded. The default router_quick1 setting bypasses the plain scalar stage1.
* The five changed short-lane stage functions in lanes, lanes2, split8 and wide are bypassed by M5N_TEN and the r30 kernels. The remaining non-lane fast stage functions in stage1_m and overlap_m depend on a path disabled by kCompact. The changed legacy stage2 and multi2 products are excluded by the packed projection, index-preparation and expert dispatches.
* The eight changed MoE functions in moe_prefill are unselected. The packed engine uses xpup and xpdn for these products. The router plan and reduction functions it still reads from the baseline module are byte-identical.
* I checked 1,926 profile records across step0, q8, repeat and turbo. None of the 31 changed symbols appeared in those verifier profiles. The profiles include 21,600 large Stage 1 and 4,320 large Stage 2 launches. These measurements do not sample every prompt-tail or draft path. The three reachable classifications above use the host dispatch logic.

## Reproduction and gates

Run the release builder in a fresh build directory with M5N_PACKED=1, M5N_FUSED_ROWS=1 and M5N_MATCH_N32BANK=1. The source checkout needs access to the pinned git commit. The matched build keeps the overlay limited to the named baseline kernels. Compare all files against the reference manifest before combining a host and bank.

The edited release builder completed a separate clean build in checks/matched. I independently verified all 113 files there against the production manifest, with zero mismatches. The build finished with 19 valid exchange polls and zero bad polls. Its 17 host compiler warnings were unrelated to this source selection.

Within this audit directory, python3 -B verify_legacy.py checks both the existing audit artifacts and the release manifest. Adding --compile regenerates the isolated fourteen using at most two CPU compiler processes. Both modes passed. vj_strict_gate.py --max-vgpr 48 passed all 56 kernels from the fourteen restored objects. The historical auxiliary SGPR reservation findings are separate from that result. The full staged bank passed the compiled exchange polling check with 19 polls and zero bad.

VERDICT: PASS
