# HY4.1 committed-row diagnostics

The B01/B02 experiments compare cache-off greedy controls under the same runtime, allocation, KV format, prompt token IDs and generation budget. The [G replay](g/README.md) adds opt-in C01 checkpoints after the corrected baseline. Timing from these traced requests is unsuitable for a performance claim.

## Why the control failed

The old native best-value digest has three possible denominators. A short prompt passed in groups contributes teacher-forced rows. A complete prompt of 512 through 2048 tokens processed by the reader contributes no first-token row to the old digest. For a longer fresh prompt, the target recomputes the final prompt position and includes that commit. The reader's printed value precedes that recomputation. Comparing unaligned old hashes across these paths can obscure the first changed output.

The historical replay in **history.py** joins prompt lengths and request names before comparing records. All 13 pairs had equal output ID digests. Reader values and old best-value digests changed in six of them. Two were raw overlay boundary cases at 2633 and 3497, four were stock drafted coding turns. The changes occurred with prefix reuse disabled.

In the pinned reader, the last dispatch rounds up to 64 rows. A final tile with more than 64 live rows uses 128 rows. The packed far kernel writes only the live lanes of each pool. Its attention readers also evaluate padded lanes. Those lanes can therefore consume packed bytes retained from a predecessor. The expert planner sees padded choices in the same 64-row group as the real prompt. In the IQ4_XS path a change between one/two and four/eight token tiles changes the order of the low- and high-nibble partial sums. The down projection first uses this format at layer 19.

The host counterexample in **packed.cpp** and **router.cpp** invokes the original HIP pack, attention, route, planner and IQ4_XS arithmetic through repository CPU emulators. Its synthetic router logits take two values from padded attention. The real attention row remained zero while the predecessor moved its expert from tile 1 to 4. The resulting product changed from 0x3dcccccd to 0x3dccccd0 for both lengths and Q5/Q8. Tail initialization restored the earlier bits in all four cases. This demonstrates a path for contamination. These synthetic values cannot identify the particular expert in a real checkpoint.

## Change and scope

**raw.patch** applies only to the isolated, pinned host. The released kernel objects stay unchanged.

* **HY41_RESET_FAR_PADDING=1** clears every sparse layer's unused far records through the next multiple of 64 before the existing prefill fence. At most 16 records per layer per card are touched. This includes the one partial final pool, whose live columns the reader always rewrites. A 64-aligned retained prefix never overlaps the reset. A standalone change of computation order or cache precision is outside this experiment.
* **HY41_TRACE_COMMITTED=1** writes a begin record, an optional pre-recompute reader observation, committed predictions including absolute position and all three rank-local FP32 bit patterns plus IDs, and a terminal record. The original advanced proposal rows never count toward this stream. Prompt fingerprints are FNV-1a over little-endian uint32 IDs. The client also records a SHA-256 digest.
* **HY41_TRACE_COMMITTED=2** samples the last prompt row across all 42 layers and three ranks after the reader and after verification where applicable. Each sparse sample covers the full physical pool including any unwritten columns, the current raw ring row and the most recent complete key and screen on the owning ranks. The last sparse layer also emits the full ordered list of 512 selected pool IDs per rank. Hashes localize mismatches. Acceptance still requires the actual output trajectory and wider campaign gates.
* With both switches unset the extra copy and logging paths stay off. A production rollback selects the original pinned build. Do not mix existing cache state with a rebuilt host.

## Observations from the December 29 stock controls

Each process had one 262144-token Q8 allocation on TP3. One cold request and one warm repeat used the same deterministic input and 12 raw commits with prefix caching disabled. The reset process used the same binary and the one additional switch. **audit/forensics.py** independently reconstructed the existing BITS digest directly from the 36 logged FP32 bits and rank-local words per turn.

| Prompt | Control process | Control cold | Control warm | Reset process | Both reset turns | First changed sampled live window layer |
|---:|---|---|---|---|---|---:|
| 2633 | r2633a | eb31d64eaac45e94 | 4cee82605eb06aac | r2633b | eb31d64eaac45e94 | 23 |
| 3497 | r3497a | 80ee0e8acc7c85a6 | b5f647cb677bac0e | r3497b | 80ee0e8acc7c85a6 | 22 |

All twelve committed IDs matched at each length. In each uncorrected repeat all 36 rank values changed. Every sparse layer's physical pool differed from the cold sample. The first sampled live raw, complete key and screen differences were at layer 25. For the two prompts the preceding completed keys span positions 2628–2631 and 3492–3495. These precede the respective final real positions 2632 and 3496. The changed keys already exist in reader state and survive the final verification pass. Final selected pool IDs matched. All three replicas agreed within each sampled phase.

Both reset turns matched the corresponding uncorrected cold control on committed IDs, per-rank bits, the pre-recompute reader, 252 phase/layer/rank samples, and the final ordered selections. This is bounded evidence for these two stock inputs. It does not certify longer histories, the overlay, drafted generation, served concurrency or any throughput increase.

## Reproduction without an engine launch

Use the HY41 project wrappers. Set PROJECT to the historical campaign repository, NATIVE to the private thermal90 extraction, PACK to the authenticated installed pack, and OBS to a private run directory under the designated bulk build root. From this folder, run the following CPU checks.

~~~bash
HY41_PROOF_ROOT="$OBS" "$PROJECT/heavy.sh" bash prove.sh "$NATIVE" "$PROJECT" "$PACK"
"$PROJECT/light.sh" python3 -B audit/forensics.py \
  "$OBS/r2633a" "$OBS/r2633b" "$OBS/r3497a" "$OBS/r3497b"
~~~

The proof directory contains source and artifact hashes, synthetic trace fixtures, the 13-pair historical table, the kernel counterexample, and 402 replay descriptors across 29 process sequences. The descriptors contain no transcript text. The 402 entries are inputs for guarded trials. Their generation submits zero requests.

**compare.py** validates every trace event and supports explicit request names with --left-case and --right-case. Use --raw-off for two uncached greedy controls. It reports token, rank-bit and terminal equality separately from reader and physical-state agreement. A nonzero exit indicates drift or invalid evidence.

**canary.py** is an in-job diagnostic client only. It requires a verified project-approved TP3 job, checks a fresh server identity, completion and guard evidence, and forwards native completion failures to the outer crash guard. Only the first request in a process can be cold. All live services and timing measurements remain under the project gate and independent supervision.
