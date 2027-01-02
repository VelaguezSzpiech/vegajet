# Independent Hy4 TP3 review — existing measurements only

Replay `python3 -B /srv/dev-bulk/builds/vj-independent-1213/verify.py`. Source: continuation24/neon/trials/hy4-direct-and-xray/{warm-arms.log,xray_raw.jsonl}, hashes pinned by verifier. No changes to controller, hardware, ownership or clearance.

## What the log supports

Two warm 48-token runs per arm, one nine-token prompt, all eight emitted sequences equal across arms, speculation off. From logged decode durations: parent 67.315 → META 64.632 → DIRECT-BOTH 63.933 → parent 66.954 ms/tok. DIRECT-BOTH 15.641 tok/s, +5.29% and +4.73%. This is screening, not promotion: two runs per arm, not an isolated three-burst A/B/A; no independent golden comparison or cold confirmation here. Preserve prior safety objections and all qualification requirements. No additional candidate is certified by this report.

## First experiment: give the value projection more parallel work

In r02/safe-A/ops/kernels/vj_universal_vm.hip:527–568 each attention head gets one workgroup, which also computes all 256 output rows with four waves. Samples show 240 workgroups dispatched per layer but just 32 or 64 heads. Doubling heads barely increases measured device time: 254.88 vs 261.92 µs on step 1 and 283.04 vs 291.36 on step 9. These are different layers, not a controlled scaling test. Do not expect simply dividing heads by three to divide latency by three.

Check surviving R3 variants first. Screen a descriptor-selected short-context variant using multiple workgroups per head with disjoint output-row stripes; preserve per-row FMA order, wave reduction and stable softmax order. Tradeoff: repeated score work per stripe. Compare against a variant computing the latent vector once and distributing only projection rows, accounting for scratch and synchronization cost. Negative controls: longer contexts, both head counts, fallback and exact emitted IDs. Compare full normal decode, not instrumented timing. Hypothesis only. No new GPU authorization.

## Second experiment: separate normalization from packing

`report/xray_brief.md:9` puts 12.911 ms in Norm/HC/Q. Three unfocused trace samples confirm that median. Do not assign all of it to HC. Attribute RMS, gate, packing and HC work separately before selecting a rewrite. `core/vm_lower_hy4.cpp:138–155` already combines multiple operations into one launch. The 17.358 ms outside-program estimate is not all launch overhead. Serialized MLA dispatch sums of 34.558/35.695 ms are diagnostic only and overlap these categories; never add them.

## Discrepancy to correct before using bandwidth estimates

`core/vm_lower_hy4.cpp:86,140–148` replicates the mixer and uses row slices. `core/vm_engine.cpp:1230–1258` accounts by whole name. On both sampled steps and all ranks 294 Q8 MLA descriptors sum to 4,711,440,384 logical bytes per rank vs 3,990,749,184 reported. Difference is exactly 720,691,200 bytes from slots 10,11,18,19 (KV-A and Q-B row slices). The accounting discrepancy is real; it is not measured DRAM traffic or an automatic speed gain. Resolve actual bound row spans for estimates, without changing execution. For structural sharding, count the extra exchange and preserve reduction order; benchmark against identical replicated controls. The 200–300 tok/s target remains unproven.
