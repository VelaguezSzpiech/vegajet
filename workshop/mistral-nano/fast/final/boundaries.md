## How to use the results

Use `nano-fast` for Q8, `nano-fast-turbo` for INT8 exchange and `nano-fast-turbo-max` for INT8 with a 10% router mass budget. Each profile is a separate build. A `-concise` launcher starts that service with a 0.85 default. The base launchers start at zero. Pass `--concise-scale 0` to restore base behavior on a request to an already loaded Concise service. The per-request switch avoids a weight reload. The timing tests measure the remaining cost of running the adapter. See [the operating guide](SWARM.md) for paired launcher and client flags.

`nano-swarm` and `nano-swarm-turbo` retain the protected ten-slot implementation. The additive `nano-swarm-golden` alias and local tag refer to the preserved Q8 path and commit `3254e2a4`. `nano-swarm-stage`, `nano-swarm-stage-turbo`, `nano-swarm-turbo-max` and the swarm Concise aliases select experimental binaries. All profiles share port 8137. A matching server must own it first. Switching precision, slot families or model files requires a new lease.

### Scope of the measurements

- Compare per-chat speed within each workload. The broad 256-visible-token benchmark uses direct answers. The separate reasoning tests include the model’s hidden tokens and stop when an answer completes. The small counts in the time-to-answer columns matter. They exclude unmatched caps and cannot establish a typical gain for unseen queries.
- Context limits include the answer. Fast admits up to 1,048,576 positions per chat for one or two active readers, 524,288 at three, and 262,144 at four. The half-million growth check used one growing slot. Swarm limits each of ten private slots to 250,880.
- The frozen 16K index comparison is in `wave-j2/matched_quality.json` under `exact-batch-j2` and `batch-j2`. Earlier scalar and batched comparisons used different accumulation orders. The later 640/640 claim is for the same index and the same target.
- The single-active-chat diagnostic from the training test used the ten-slot bank. Its unmodified draft already differed from raw on that workload. One raw recall answer hit the cap. The Fast comparisons use the four-slot engine. They have their own replay evidence.
- The original weights remain the source of every rate in the table. Heretic is a separately pinned opt-in model. Compatibility checks cannot establish refusal behavior, accuracy or throughput for that variant.
