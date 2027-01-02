# HY4.1 Flash on three MI50s • four independent coding sessions

29 December 2026 | Read-only evidence review and execution plan | No new GPU timings

## Decision

Keep the promoted solo hy41-brakefix-v3 profile and its 1,048,576 context intact. Build a separate four-slot profile in the unified VegaJet HY41 pack. Start from the certified private target-pass code, carry forward its correctness checks, and use the current stock weights. The fastest useful experiment is to isolate why the private four-slot pass takes so long. Do not download a checkpoint, rewrite the server or change cooling to run that experiment.

The first project milestone is 210 aggregate committed tokens/s with four balanced independent streams, equivalent to 52.5 each or 19.05 ms per full plain step. Treat 65 each (15.38 ms), 80 (12.50 ms) and 115 (8.70 ms) as increasingly ambitious budgets. From the 50.62 ms joint diagnostic, 80 requires removing 38.12 ms per step or delivering equivalent extra verified tokens. No credible full-depth speed range exists yet. Score occupied context, sustained decode, first-token delay and verified coding solves/hour separately.

## What the evidence says

* Installed hy41_serve.py lines 66 and 210 expose one active slot. P01/P02 already execute true joint target passes in a private TP3 service. Draft weights were loaded but speculation was disabled. The two processes used different cache placement. Both serialized prompt reads. The reported joint spans exclude prefill, partial-width steps and drain.
* The two-slot log has 22 full steps, median 14.982 ms. The four-slot log has 18, median 49.373 ms. Summed native intervals occupy 892.383 of 911.145 ms in the latter. The remaining 18.762 ms is about 1.04 ms per step. Even removing every gap between those intervals leaves about 20.2 tokens/s each. Start inside the native timer. It includes cache binding, possible execution-list invalidation, input preparation and pass(), including its host waits. It excludes subsequent HTTP events and trace publication. It is not a GPU-only timestamp.
* Two active rows in the four-slot process took 40.124 ms median on just four ramp/drain samples. They differ in placement, prompt, slot IDs and binding changes from the two-slot control. This is a lead, not causal evidence. The first full step of each four-slot wave took about 74 and 72 ms. Report transitions separately. The direct 61.4 ms observation uses a different first-to-last completion interval. Single-history four-row verification has different causal attention, histories, routing overlap, cache paths and checks.
* Four private allocations reserved 262,144 tokens each. Actual inputs were 2,177–3,497. The limiting device had 179.76 MiB beyond the 200 MiB reserve, with no evidence of active host spilling. The 1,358 MiB striped estimate describes a different layout. Slot zero is replicated and the other three rotate whole packed sparse layers. A gather fence exists at each sparse layer. Count bytes and exposed waits before blaming PCIe.
* 1,572 PREINTERVAL batches give median breathe 131.864 ms and wall 412.393 ms. Their ratio is 32%, while summed breathe divided by summed wall is 26.98%. Both describe prefill. The short joint probe reported no pauses. Keep 175 W and all existing safeguards. Only revisit physical cooling if a matched sustained run shows a decode problem. No higher-power assumption.
* The historical 1227 short code_drafts four-row card-0 stamped trace has about 4.00 ms expert gate/up plus down, 1.38 ms ffn_first plus ffn_in, 1.05 ms out, 0.81 ms ffn_out, 0.70 ms q_b+k_b+norm, 0.42 ms values and 0.153 ms engram_kv. These are historical component observations, not additive savings or a current four-client profile. Prioritize current critical-path time. Even eliminating the old engram_kv bucket entirely would barely move that trace.
* The register-tiled out/head idea is worth testing where reuse is missing. Neither repeated dense reads nor a uniform 4x tax has been established. Existing @once and P10 work already cover some expert reuse. The historical 6.18 ms floor extrapolates from different workloads and assumes constant bytes per unique expert, peak bandwidth and perfect reuse. It cannot certify a ceiling.
* The historical 1227 short gate/up ranges across layers in GB/s were IQ2_XXS 338–356, IQ2_S 400–411, IQ3_S 514–531 and IQ4_XS 640–670. IQ4_XS down was 485–502. Faster bytes/s can still cost more time for wider weights. Neither 207–357 across all formats nor an L1 bottleneck follows. Inspect actual load counts, instruction mix, occupancy, spills and stall counters where available.
* A previous four-session CPU prefix replay reduced remaining input IDs by 72.7%. That is a useful independent latency opportunity. G7 session caching showed mixed wall results with unequal pauses. Prefix reuse requires exact token identity, model/template/cache compatibility and authorized sharing. Count zero shared tokens in the guaranteed-capacity case.

## Memory and quantization audit

The local header scan counts 123 routed tensors, 148,579,024,896 routed weights occupying 59.818 GiB including alignment. The giant per_layer_token_embd table alone is 33.193 GiB on disk. All remaining tensors together are about 7.45 GiB. Keep the existing Engram path. Disk spans exclude runtime expansion, scratch, duplication, drafter and allocator costs. The four-slot log reports 68.79 GiB loaded and card 0 arena use rising from 26.803 to 27.551 GiB after draft loading. Do not treat 28.3 GiB as pure weights.

| Expert replacement only | Expert GiB | Ideal saving MiB/card | Replicated Q8 margin MiB/card |
|---|---:|---:|---:|
| Stock | 59.818 | 0 | –3,354 |
| 3 bits with no metadata, lower bound | 51.891 | 2,706 | –648 |
| 3 bits plus one FP16 scale per 128 | 54.053 | 1,968 | –1,386 |
| 4 bits plus one FP16 scale per 128 | 71.350 | –3,936 | –7,290 |

These are arithmetic scenarios with an even split and unchanged other allocations. Real scales, padding, compensation terms, TP slicing and load-time peaks must be measured. A uniform 3-bit replacement also expands some current 2-bit weights. The 24–32 GiB free claim is not a runtime budget.

For each 262,144-token slot the CPU model has 2,340,096,000 state bytes, including 1,853,964,288 packed bytes. Q5 changes a far record from 2,376 to 1,608 bytes. That saves 32.3% of the packed portion and 25.6% of modeled state. Across four replicated slots it saves 2,286 MiB/card, leaving **–1,068 MiB/card**. Combining the 3.125-bit scenario with Q5 gives about +900 MiB/card before new costs. This is a sensitivity test, not admission. Removing unused draft loading could reclaim around 0.75 GiB/card if the arena is actually resized. Q5 plus that alone still falls short. Native format_for currently chooses Q8 at 262K. The far record shares latent KV and rotary data, so a conventional separate K8/V4 switch is not directly applicable.

Uniform INT4 could exceed even the striped budget with current allocations. IQ4_XS is a nonlinear codebook format. Support for some kernels does not imply a compatible full checkpoint. Xylolabs' 97.3% top-1 is its own evaluation, unrelated to local kernel throughput. Check tensor names, shapes, all gate/up and down type pairs, Engram, tokenizer and per-rank peaks before downloading. Q01–Q06 document existing compatibility failures. Tencent INT4 is a candidate reference, not a proven drop-in. LLVM's v_dot8_i32_i4 takes two packed i4 operands. W4A8 needs unpacking, decomposition or another activation path. W3 requires explicit extraction. Compare against v_dot4_i32_i8 with the same activation treatment. FITQ and other-platform throughput are insufficient evidence to reject or adopt a format.

## Execution order and stop conditions

### 0. CPU preflight and launch limits

Run audit.py and transitions.py with python3 -B. The latter reconstructs ticket identities excluding position. Every partial-width step changes bindings. The four-slot grow medians are 48.195, 65.709 and 73.108 ms for two through four rows. The two one-row admissions are 23.412 and 24.462 ms. Drain medians are 55.835, 33.210 and 17.760 ms for three through one. Stable four is 48.338 ms over 16 steps. Stable two in the replicated host is 14.968 ms over 20. The apparent reversal compares cold transitions with reused lists.

In stream_cache.hpp a changed ticket map or width makes bind return true. In native_serve.inc that invalidates lists_k, k_seen and early plans. In hy41_engine_rows.inc build_now rebuilds per rank and row and rechecks merged descriptors. Even steady striped execution merges lists, routes descriptors, submits and waits across all three ranks at 12 publication fences. striped.hpp rotates ownership of slots 1–3. Ramp uses striped slots 3, 2, 1 before replicated slot 0 arrives. Drain keeps slot 0. Width, placement and list churn are confounded. Timestamps alone cannot attribute the residual stable cost.

Use the current stock target and a private plain four-slot host with no draft allocation or loading. Check actual bytes against a recalculated room plan. Retain the 200 MiB reserve, arena including public allocations at most 30.2 GiB/card, 1140 MHz MCLK, 175 W, zero UE and DE, existing Card 48 VrMem1, thermal, watcher and stop rules. Pause heavy offline CPU jobs for cold TP3 loads. Do not interrupt unrelated services. Pin inputs and use approved vj check and vj run with GPUQ verification and project clearance. No nested grants. Exit 75 stops the attempt.

### 1. One diagnostic, then stop

Use one coarse-instrumented four-slot invocation of the existing workload. Skip U3 regrading and new collector work for triage. Separate transitions from steady steps. Report host bind/list rebuild, descriptor checks, submit and waits, plus sparse gather/fence, dense/MoE and exchange intervals by device and slowest rank. Keep unmatched costs visible. Host waits overlap device work and must not be added twice. Distinguish mixed kernels and observer overhead. Preserve serial and safety checks. No kernel changes before diagnosis.

Immediately report the split and a plain M=4 critical-path projection at about 3K and 64K–256K occupied per slot. State assumptions and sensitivity to deep index and peer traffic. Stop for review even on a go. No-go if measured removable time cannot plausibly reach 22–25 ms, or the evidence is insufficient. That range gives 160–182 aggregate, short of 210 at 19.05 ms. Consider replicated two-slot Q8 at 262K, or Q5 far-cache. Two replicated 524K Q5 slots currently project −246.2 MiB/card and require new admission before certification.

Only after review, run unresolved comparisons from this list. Use A or B only if already built and compatible with draft-free admission. No mandatory AB sweep.

| Experiment | Hold fixed | Decision |
|---|---|---|
| Two rows in both hosts | Same two histories and slot identities, steady membership, same checks | Separate host configuration from width |
| Four rows replicated vs hybrid | Same reduced physical limit on both, same Q8, four distinct short histories | Isolate placement. Requires a newly admitted test-only build |
| Below 2048, 3K, 8K, 32K | Same width, matched serial outputs per case | Locate sparse boundary and mirror expiry |
| Stable vs changing slots | Same token work and placement | Measure rebuilds and cancellation overhead |
| Draft omission vs archived plan | Same target layout | Reconcile bytes without loading a draft |


### 2. Implement only the branch the trace supports

After the gate, enforce at most 40 VGPR, 12 KB LDS, 24 KiB .text and zero spills on any kernel edit. Keep stock weights and dense layers unchanged.

* If remote gathers dominate, first extend the validated local mirror within measured headroom. Then test owner-side compaction of selected records into contiguous peer transfers, preserving original order and duplicates. Compare transferred bytes and exposed time. Keep indices and recent pages local where justified. Distributed softmax is a later numerical experiment because reassociation can change outputs.
* If host waits dominate, cache immutable descriptors by rank, layout, width, slot generation and address lifetime. Invalidate correctly on cancellation, refill and changed membership. Batch submissions and overlap independent work. Preserve producer/consumer fences until equivalence is proven.
* If dense or expert compute dominates, replay real M=4 traces with independent rows. Start with the largest measured avoidable time. Test specialized single-use expert paths and grouped repeated experts. Inspect generated ISA and spills. Compare same-format exact kernels before changing activations. Shard Engram projections only if net of additional communication is positive.
* If exchanges dominate, test overlap and coalescing while preserving reduction order. Keep INT8 exchange on the quality-changing branch. Repeat end-to-end after every winner.

### 3. Deferred until steady plain four-slot decode is at most 25 ms

Revisit exact per-session prefix affinity first after Phases 1 and 2. Defer CoW development, prefill sweeps and the 100-request test until then.

Retain the private native scheduler. Integrate exact per-session prefix affinity and bounded fair refill through the shared VegaJet service. Test 32/64/128-row prefill slices against uninterrupted decode and the existing 128-row reader. Measure time to first token, p95 inter-token gaps for three existing streams when the fourth reads a repo, prompt rate, queue age, cancellations and starvation. Use at least 100 requests for queue p95. Avoid interleaving if it regresses the chosen latency and throughput objectives. Enable active_slots=4 in the router only after the backend passes real simultaneous use.

Reuse CPU page sizes 64/128/256 and copy-on-write tests. Start with private histories, then exact shared prefixes of 50% and 95%. Test divergent suffixes, page boundary writes, reuse after cancel, rollback, stale mappings, isolation, reserve exhaustion and four independent simultaneous writers. Paging saves unused capacity. It cannot compress four full private histories. Keep the proven hybrid allocation as fallback.

### 4. Separate quality changes and speculative work

1. Keep plain work draft-free from the start. Later only test dynamic K=0 or 1 per slot and suffix matching on editing slots. Never force uniform M=8–16. Test incremental suffix matching with target verification and charge construction, miss and rollback costs. D05 found a 229-return amortization case at 980K. A free row can be used at lower occupancy. At four active sessions all four native rows are occupied. Any extra simultaneous speculation needs wider verification or another pass. A full K=1 requires eight target rows. K=3 requires sixteen. Do not enable by configuration alone.
2. Capture actual routing and acceptance distributions. Uniform independent routing predicts 61, 115, 162 and 204 distinct experts for M=4/8/12/16. Correlated drafts can differ substantially. Enable a depth only if committed tokens divided by total draft, verification, rollback and scheduling time beats plain execution on held-out traces without starving peers.
3. Test native Q5 far records at 262K separately if memory or remote bandwidth binds. Keep full index refresh as control. Stride-2 and cross-layer selection reuse can miss relevant tokens. Test recall, retrieval, rank drift and end-to-end gains independently before combining. No assumed 50–75% speedup.
### 5. Release gate

Reserve at least 256 common steps per arm across each of three or more alternating blocks for verification and promotion only. Use fixed-length replay and separate natural EOS. Report cold and steady steps, median, p95, per-stream progress and total wall time. Screen for a reproducible 0.5 ms whole-step gain or demonstrated capacity or latency benefit beyond noise. Do not select on a single short trace.

Advance occupied histories from 3K to 8K, 32K, 64K and 258,048 input plus 4,096 reserved output per slot. Verify four distinct histories, simultaneous progress, end positions and clean drain. For 16K output, reduce input accordingly. Recheck solo 1M separately. Use both cold and warm starts, independent coding, tools, prose and copy-heavy edits. Report elapsed wall, joint throughput, minimum stream rate, token gaps, cache hits, energy, pauses, temperature maxima and per-rank peak space. Include a sustained heat-soak run and all pauses. Preserve existing trip rules.

Exact changes require serial token IDs, rank words, tile and selection parity, both serial orders, cancellation/refill isolation and clean hardware receipts. For numerical changes predeclare quality tolerances, run the current VegaJet verifier and paired English held-out routing, retrieval, tool and coding evaluations with identical budgets. Compare verified solves/hour and failures against a fresh matched control. The historical 56/60 pilot used a different cap. Re-run independent audits until zero P0/P1. Keep all winners reversible, publish the four-slot profile separately, and fall back to solo on failed parity, reserve, stability or service gates. No public push.

## Evidence map

Local paths relative to /srv/dev/projects/hy41-flash include long-context-plan/cert-1229/{HANDOFF.md,HARDWARE.md,findings.tsv,capacity-admission.csv}, COMMUNITY-1229.md, LEARNED.tsv and mri/1227/decode-{short,long}. Installed pack is /srv/dev/opt/vegajet-hy41/hy41-brakefix-v3.

Under /srv/dev-bulk/builds/hy41/cert-1229-1229 see slothttp{2,4}a1/server.log, sprint-1229/server_power175_v3.log, slots/admission/sweep.csv and slots/serve/full/fast/REPORT.md. In that fast directory see a2/source/tools/hy41/slots/{capacity.hpp,striped.hpp,stripe_roles.inc,serve/native_serve.inc,serve/stream_cache.hpp}. Far record sizes are in slots/serve/tag-host-b1/source/core/hy41_far.hpp relative to the bulk campaign.

External checks include [LLVM gfx906 instructions](https://releases.llvm.org/20.1.0/docs/AMDGPU/AMDGPUAsmGFX906.html), [Tencent INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4), [W4A8 deployment discussion](https://huggingface.co/tencent/Hy4.1-flash/discussions/1), [Xylolabs model sizes and accuracy](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF/blob/main/README.md) and [WarpGrid's DGX Spark report](https://forums.developer.nvidia.com/t/warpgrid-v0-12-1-runs-hy4-1-flash-220b-fitq-2-0-3-05-bpw-on-1x-dgx-spark-at-127-tok-s-c-4-and-1-447-tok-s-16k-prefill/393822). Neither third-party checkpoint compatibility nor its MI50 speed has been established.
