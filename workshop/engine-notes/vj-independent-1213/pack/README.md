# Independent Hy4 feasibility probes • offline only

No GPU run, worktree, host change, controller message or inference claim. The JSON is the actual run, including a failed kernel gate. Passing the test suite does not override that gate. No model contents are distributed.

## Replay on the same host

Unzip in a writable research directory. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B test_pack.py` and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B probe.py`. Requires Python 3, NumPy (tested 2.5.4), g++ C++20 and the original local artifacts. HY4_DIR defaults to `$AI_MODELS/tencent/hy4-flash-AD-IQ2`; VJ_TRIALS defaults to `$DEV_BULK/builds/vj-raw-1212-230606/continuation24/neon/trials`. The script reads both GGUF shards, trials, opt-wave3/src headers, and invokes the CPU-only gate at opt-wave3/build/vj_hsaco_gate on ../probes/v2/genesis_sb3_fixed.elf. It writes router and results.json only in its own directory. Use a fresh directory to preserve the original JSON. The model hashes identify headers only; router_input_digest covers all router test inputs. The plots and scores are not probabilities of success.

## Highest-value finding: sharding changes the arithmetic even if storage is exact

All 41 routers are exactly BF16-storable. Of 296,716,596 total FP32 bytes on disk, 131,582,976 could be saved by compacting only whole tensors that round-trip exactly; 128,974,848 of that is routers. This is not a measurement of active traffic. For 171 rows on the largest shard × 3072 × 41 × 2 bytes, payload is 43.076 MB, down 214.874 MB from 257.950 MB replicated F32 per card, before communication.

The `opt-wave7/vj_universal_vm.hip:123–165` fast GEMV chooses its summation by row count. At 240 workgroups, 512 rows take a single wave with paired elements; 171 or 170 rows switch to four waves with groups of four. `router.cpp` reproduces both on CPU. Inputs: actual matrices and biases, real GGUF routing scale/normalization, four normalized embedding rows (proxies, not recorded hidden states) and four seeded random vectors per layer. The CPU reference is VegaJet's `ops/kernels/vj_vm_router.hpp::router_sigmoid_topk`. The independent merger selects 16 per shard by sigmoid plus bias, then 16 globally with lower ID breaking ties, normalizes unbiased probabilities with the clamp and applies scale. Ties, saturation, omitted bias and a too-short shortlist exercise controls.

With original order, 328/328 cases matched IDs and weight bits. Under the alternative reduction, 137,812/167,936 logits changed bits, 0 ID lists changed but 187/328 router results changed bits. This is a risk for a future split, not attribution of an earlier token mismatch. A minimal exact experiment separates compact storage from splitting and keeps the original lane assignment for the split. Correctness requires matching mixing weights as well as IDs. No distributed timing was measured.

## Communication

41 actual routed-up Q8 matrices, 64 spread-out output rows each, synthetic partial vectors. Ordered concatenation with independent slices and post-reduction quantization matched 41/41 on CPU. Reducing locally projected partials instead failed 41/41. The quantizer here is a symmetric block-32 proxy. The existing 3,072-element receive capacity does not fit 4,608 elements. This is not a device synchronization test or a proposed buffer change.

## Precision screen — optional lossy research only

289 Q8 tensors, seven projection families, 32 spread-out rows per tensor and 16 deterministic synthetic vectors split 8/8. Plain and block-32 Hadamard transforms use symmetric round-to-nearest Q4/Q5/Q6 with FP32 scales in the error calculation. Payload models 2-byte scales, not a measured packed artifact. No rotations of live inputs, no downstream quality tests. JSON names H324/H325/H326 mean Hadamard width 32 at 4/5/6 bits. Median holdout relative output errors: plain 9.93/4.62/2.24%, rotated 9.71/4.57/2.21%. Lowest estimated byte count meeting 5% calibration error chose 282 Q5 and 7 Q6, estimated 35.1% fewer bytes for these tensors, but 17 missed that threshold on held-out vectors. This is not a quality guarantee. Q6 is a better control for a future real activation replay; Q4 is not an exact path.

## Evidence recheck

Wave 10 sampled steps 1 and 9: substituted every Q8 descriptor for its bucket count, never added both. Rank 0: 3,575,218,176 B, not 3,275,661,312 B. Logical payload, not a hardware counter. Wave 14: strict sequences all matched the 48-token reference; fast-mode first differences at 20,20,20,20,19,19 (one-based). Gate rejected the unclassified Super-Block 3 binary; no waiver applied. This test does not diagnose the first divergent internal calculation. Saved scalar trace summaries aren't full activation vectors.
