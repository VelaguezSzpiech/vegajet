Parent 8c872fe2; apply A-01-direct.patch (d3f541f5), A-02-proof.patch (c4e4bdb3). Off by default. VJ_HY41_DIRECT=2 or 4 batches at most two or four scans; turn off or use A to roll back. Candidate A-direct-01 uses 4, isolated from other lanes. Replace vj_hy41_stripe_index.hsaco (not alongside original), rebuild engine and gate. No change to query ABI, allocations, prompt path, merge, cache format or overlay.

Source proof: core/hy41_far.hpp is_far at 2048, not 2047; core/hy41_attn_layout.hpp scan_part excludes own=floor(pos/4), splits [0,min(own,47616)) by floor(m*c/3), then card c owns 47616+c+3j. The first mirrored tile as well as the end may move on append. Direct handles only mirrored, one contiguous union (at most one pool closes in four rows), guards each row both ends before scoring. Each key read once from global into LDS for 16 heads and all rows. Same 128 FP32 FMAs/head, four groups of four weighted FMAs and same pairwise final adds. Ordered score bits, lower tile ties, emit ascending tile order. Local ranking skipped only n<=511, padded to 511. Global ranking NEVER skipped: at 2048 there are 512 historical candidates. Existing merge_lists<true> chooses global 511, lower pool ties, emits in card then local order (not generally sorted globally when striped), appends own. No persistent state across rejection. New buffers use existing tmp, reset sync[2*kSyncStep] of first row per batch; rows_plan rebuilds intervals and tags or remerges on shape change.

MEASURED baseline 8K drafts M4 plain 20.454 ms; stamped card0 scan groups 1851 us, 48 scans. SIMULATED synthetic fake HIP d6476e8ccf61 card 2 pos 8191 (us/layer M1-4): 37.97/66.82/104.91/138.16 -> 21.14/26.37/30.64/34.91. ESTIMATE 0.938 ms M4 saving after margin, not measured. M4 24K 149.08->70.13; M1 24K 38.03->39.33 (not recommended; follow-up cutoff). Direct 54 VGPR 32 SGPR 6696B vs scan 64 VGPR 22464B; 240 waves, zero spills/scratch, no hot mul_lo. 8K M4 card2 union 684*512=350208 key bytes/layer vs native 144*2732 screen bytes plus 576 per full rescore (>=2044 rescored); excludes queries, writes and cache effects. Direct changes 48 scans to 12 (24 for width=2), not 48 query or merge launches.

Reproduce in spa/src at c4e4bdb3:
```
O=/srv/dev-bulk/builds/hy41/s1227b/spa; export TMPDIR=$O/tmp
bash ../work/kernel.sh stripe_index; bash ../work/gate.sh
python3 -B tools/hy41_hazard_check.py $O/k/vj_hy41_stripe_index.hsaco:vj_hy41_far_direct
bash ../work/test.sh direct; bash ../work/test.sh direct_plan; VJ_HY41_DIRECT=2 $O/direct_plan; VJ_HY41_DIRECT=4 $O/direct_plan
bash ../work/sim.sh build; bash ../work/sim.sh 8191 4 2
bash ../work/obj.sh engine && bash ../work/link.sh
# mod symlinks to prod except stripe_index from k, local SHA256SUMS, pmod + code lists symlinks. Copy prod index_all.txt and append: vj_hy41_stripe_index.hsaco vj_hy41_far_direct 192 192
VJ_HY41_DIRECT=4 VJ_HY41_PATCH_CHECK=1 EXTRA='--cache q5' LIMIT=120 bash ../work/replay_all.sh $O/replay-new.log 1048576 sw-bnd:zeros=2047:12: sw-at-7936:zeros=8000:16:
python3 -B ../../card_gate.py spa hy41-direct4
```
PASS 312 merged card rows, junk, randomized, ties, crossing/rollback, local and both peer copies, 1080 plan cases, 195/195 module gate; Q5 replay rc0, 2075 patched equal plus 818 remerge per card/width. Logs spa/work/direct-{check,sim}.log. See requests/A-direct.md for D-only exact run. Simulation and CPU emulation are not device certification.
