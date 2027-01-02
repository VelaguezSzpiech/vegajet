# Stock HY4.1 Flash pilot • 29 December 2026

**56/60 tasks passed, including 20/24 executable coding tasks.** The full mixed workload yielded **27.24 verified coding solves/hour** and **76.28 total solves/hour** from CPU setup through drain. The denominator includes noncoding work, all failures, loading, cooling, grading and queue time. This is one stock pilot. No held-out confirmation or comparative improvement is claimed.

[Per-task CSV](pilot-tasks.csv) · [Session breakdown](SESSION.md) · [Full hardware history](HARDWARE.md)

| Task family | Solved | Outputs | Highest task decode | Pooled decode | Task windows |
|---|---:|---:|---:|---:|---:|
| Code fixes | 9/12 | 19,319 | 210.95 | 77.61 | 287.28 s |
| Two-file features | 11/12 | 26,125 | 199.74 | 67.33 | 468.98 s |
| Tool workflows | 12/12 | 4,868 | 222.54 | 208.79 | 159.22 s |
| Reasoning | 12/12 | 3,850 | 227.99 | 206.47 | 67.58 s |
| Long documents | 12/12 | 8,463 | 167.59 | 64.83 | 1589.29 s |

Both decode columns count native IDs after the first token, including EOS where recorded, in tokens/s. A multi-turn task pools its own calls. The fastest single call was 258.01 tokens/s on `pilot-tool-08` (58 emitted IDs). Failed tasks remain in all timing denominators. No p95 is reported because fewer than 100 calls were measured.

## Time, speed and checks

* The supervised collection ran for 2640.221 s. Including CPU preparation the measurement spanned 2643.022 s (44.05 min), 2026-12-29T19:13:00+01:00 through 2026-12-29T19:57:03+01:00.
* 84 model calls processed 405,137 input IDs and emitted 62,625 IDs, including 60,419 reasoning IDs. Prompt processing took 1501.823 s for 269.76 input tokens/s. Median first-token latency was 1044.7 ms.
* Decode took 809.430 s for 77.37 native or 77.27 emitted post-first tokens/s. Emitted throughput across summed API calls was 27.04 tokens/s and across the full window was 23.69 tokens/s.
* 32,578 of 40,912 proposals were accepted (79.63%). There were 8,334 rejected proposals and 2.084 commits per round.
* Executable fixes and features used isolated SQL tests. There were 24 valid tool actions, 12 complete two-action workflows, 0 invalid tool outputs, 0 transport errors and 0 retries.
* Guard peaks were 68 °C HBM, 78 °C junction and Card 48 VrMem1 raw 122. The 17,526 checked guard pulses bounded pause coverage at 466.61–466.75 s. Time spent waiting for admission cooling was 252.08 s. These intervals can overlap and are already included in the observed times.
* The conditional 95% resampling intervals were 20.93–33.60 coding solves/hour and 66.23–86.80 total solves/hour. Ten thousand replicates drew task IDs within each family, keeping the observed non-task overhead fixed. This does not estimate variability across thermal trajectories, machines or fresh repositories.

## Failures retained

* `pilot-fix-03` — wrong, 2/11 checks credited, 1,856 emitted IDs.
* `pilot-fix-10` — length, 0/11 checks credited, 4,096 emitted IDs.
* `pilot-fix-11` — length, 0/11 checks credited, 4,096 emitted IDs.
* `pilot-feature-03` — length, 0/20 checks credited, 4,096 emitted IDs.

## Verification and identity

Stock TP3, one direct client, Q8 KV, 262144 allocated context, limit 4096 generated tokens per task, 600 seconds, two tool actions maximum. No case was retried. The direct standalone pilot is separate from the structural diagnostics and never consumes the fresh confirmation set.

Job `f6d68899bf4245ff8936aaa9ddbb7705` exited 0 and drained. The official collector regraded 60/60 tasks. The unpaired receipt remains `OBSERVATION_ONLY` with zero comparison pairs. The receipt, all retained file hashes, paired thermal witness, ordered IDs, counts, draft attribution and clock denominators were checked again. The reported work per hour is an absolute baseline. No alternate weight or reasoning setting is included.

The evidence directory is `/srv/dev-bulk/builds/hy41/cert-1229-1229`.

| Artifact | SHA-256 |
|---|---|
| NUM7R package | `d6f15984b240019dfa5300b7af6e8593879ed376c61d75a98711fa350ef5bbc9` |
| `num7r-primary-direct-01/live.json` | `17c9f2f49f5ae84640d0c54c061030cbab72115c6e4f3da2d0bf5aa8a56f0a41` |
| `final-1837/primary-summary-01.json` | `20f0d035325fad6d99ecd7eb11c0865a5af48e8355b18af122f2a027ca539d95` |
| `final-1837/rates-02.json` | `0c4ec2b20cbc5d093e055617a3bc160560c9c51f62a8997af5f79903b8c5b83c` |

The [official regrade](pilot-evidence/primary-summary-01.json), [timing breakdown](pilot-evidence/rates-02.json), [original receipt](pilot-evidence/num7r-primary-direct-01.receipt.sha256), [regression results](pilot-evidence/rate-regression-02.log) and [package restoration log](pilot-evidence/num7r-primary-restore.jsonl) are byte-for-byte copies. Check the original receipt from the bulk evidence directory. In the official regrade, `coding_solved_per_hour` uses only the coding windows. The complete workload rate is `verified_coding_per_inclusive_hour` in the timing breakdown.
