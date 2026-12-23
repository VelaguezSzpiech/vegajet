# VegaJet CLI reference (v0.1.0-alpha.1)

Every subcommand, flag, environment variable and exit code of the `vegajet` binary. `tests/test_cli_reference.py`
checks this file against the argument parsers in `cli/` and every `getenv` in `core/`, `models/` and `cli/`, in
both directions: a flag or variable added to the code without a row here fails the test, and so does a row here for
something the code no longer reads. It also checks that each subcommand's `--help` text lists its parsed flags.

```
vegajet <subcommand> [options]
vegajet --help | -h
vegajet --version | -v
```

| Subcommand | What it does | Needs a GPU build |
| :--- | :--- | :--- |
| `inspect` | Header-only GGUF report: metadata, tensor patterns, per-type sizes, projected footprints for TP=1..4 | no |
| `plan` | CPU shared-planner metadata estimate; legacy bench flags retain `bench --dry-run` | no |
| `autocut` | Shared-planner estimate/refusal with `--explain`; no pruning or offload execution | no |
| `bench` | `plan`, then the GPU bench (tg128 raw, pp512 / pp2048, speculative modes, parity, telemetry) | yes |
| `run` | Tokenize the prompt, plan, execute | yes |
| `qualify` | Write anonymized CPU qualification skeleton, not GPU evidence | no |
| `doctor` | Read-only host pre-flight (kernel, firmware, PCIe, power, RAS); optional live link check | no (`--live-link`, `--bench`: yes) |
| `soak` | HBM2 arena pattern soak and bandwidth audit; `--p2p` peer-to-peer variant | yes |
| `serve` | OpenAI-compatible HTTP server (chat completions, SSE, tools, reasoning, continuous batching) | yes (except `--mock`) |
| `top` | Live ANSI dashboard of a server's `GET /metrics` and the GPUs' sysfs telemetry (read-only) | no |
| `chat` | Interactive chat REPL against any OpenAI-compatible server (`/stats`, `/clear`, `/save`, `/load`) | no |
| `vk-smoke` | VJ-309 Vulkan kernels vs `ir/cpu.cpp` on generated fixtures; no model (`--backend vulkan --op` is the same path) | no (needs a Vulkan device) |
| `features` | Registered features and compute backends, with this machine's runtime availability (`--json`) | no |
| `prune` | **Not reachable.** `main.cpp` holds a `prune` branch (it would `execvp` `python3 tools/vegajet_prune.py`), but it sits after the dispatcher's unknown-subcommand gate, so `vegajet prune ...` prints `VJ-E0035 (Unknown CLI command): unknown subcommand: prune` and exits 2. Run `python3 tools/vegajet_prune.py` directly. | no |

On a `-DVEGAJET_CPU_ONLY=ON` build no subcommand opens a device node: `bench` and `run` plan, validate, report that
execution is unavailable and exit with the plan's status; `soak`, `--bench-ar`, `--bench-gemv` and
`serve <model-file>` exit 3; `plan`, `inspect`, `doctor` (read-only checks), `serve --mock`, `top` and `chat` are
complete.

## Global options

| Flag | Meaning |
| :--- | :--- |
| `--help`, `-h` | Top-level usage (exit 0). Each subcommand also takes `--help` / `-h`. |
| `--version`, `-v` | Prints `vegajet 0.1.0-alpha.1` (exit 0). |
| `--gpu SPEC` | GPU selection for `plan`, `bench`, `run`, `doctor`, `soak`, `serve`; see below. Also `--gpu=SPEC`. |
| `--config FILE` | Flat TOML common configuration; default `vegajet.toml` in the current directory. |
| `--backend NAME` | `kfd`, `cpu`, `vulkan` or `auto` for `plan`, `bench`, `run`, `soak`, `doctor`, `serve`; see the backend table under `vegajet features`. `vulkan` reaches only `vk-smoke` and `--op`. Also `--backend=NAME`. |
| `--log-level LEVEL` | debug/info/warn/error/off; default info. |
| `--host ADDR` | Server bind address; loopback by default. LAN requires explicit `--host 0.0.0.0`. |
| `--port N` | Server port, 0..65535; default 8080. |
| `--api-key KEY` | Optional server bearer key; prefer environment over process-list-visible arguments. |
| `--spec off\|suffix\|auto\|slimspec` | Speculative draft source for `serve`, default `off`; `VJ_SPEC` and the `spec` file key override it. `slimspec` validates the head named by `--spec-slimspec`. |
| `--role both\|prefill\|decode` | Node role in a disaggregated prefill/decode pair for `serve`, default `both`; `VJ_ROLE` and the `role` file key override it. |

Operational commands initialize common configuration before their own parsers.
Precedence is environment > CLI > file > defaults (GPU selection retains its
separate existing precedence below). Help/version are config-independent.
File fields: `host`, `port`, `api_key`, `log_level`, `spec`, `role`, `spec_slimspec_weights`, `cors_origins`; strings must be double quoted.
When a key is set every HTTP route requires `Authorization: Bearer KEY`; invalid,
missing or duplicate authorization headers receive a 401 JSON `VJ_UNAUTHORIZED`
error. Empty key disables auth. TLS must be provided separately on untrusted networks.
See `docs/archive/plan/TECH_PHASE_A_INFRA.md` for the supported TOML subset and error codes.

### GPU selection (`--gpu`, `VJ_GPU_DEVICES`)

`SPEC` is `all` (the default), a list of indices and ranges such as `0`, `1`, `0,1`, `0-1`, or `list`. Indices are
positions in the gfx906 enumeration: KFD topology nodes with `gfx_target_version 90006`, ordered by PCI location,
the same order the runtime uses. Duplicates, reversed ranges, indices above 63 and anything else are usage errors
(exit 2), as is an index beyond the GPUs present (the message names the source and the valid range).

* Precedence: `--gpu` beats `VJ_GPU_DEVICES`, which beats `all`. The CLI exports the resolved selection as
  `VJ_GPU_DEVICES` (canonical form) so the KFD runtime and child processes see the same set.
* `--gpu list` prints the enumeration (index, node, render minor, CUs, VRAM, selected) and the active selection with
  its source, then exits 0. It reads sysfs only.
* One independent `N=1` worker per MI50 (for `tools/swarm_router.py`): `vegajet serve <model-file> --gpu 0 --port 8081`
  and `vegajet serve <model-file> --gpu 1 --port 8082`, or the same with `VJ_GPU_DEVICES=0` / `VJ_GPU_DEVICES=1`.

## `vegajet inspect`

`vegajet inspect <model-file> [--all-keys]`. Reads the GGUF header only.

| Flag | Meaning |
| :--- | :--- |
| `--all-keys` | Print every metadata key, not only the summary. |

Exit codes: 0 report printed, 1 file unreadable or not GGUF, 2 missing model argument.

## `vegajet plan`

`vegajet plan <model-file> [--cards mi50-32:3] [--json] [--context N]` calls the CPU shared planner.
Without `--cards` it uses the calibrated `hw_profile.json` when present, else the read-only GPU-family probe,
and falls back to the estimated `mi50-32:3` inventory only when no card is visible; it never opens a device.
It reads GGUF metadata/table only, uses standard full-attention FP16 KV geometry, and refuses missing geometry,
hybrid/MLA KV or uncalibrated source types rather than claiming exact budgets. JSON labels quality as unmeasured,
placement as not ready and the model identity as metadata/table only (not a content digest).
Context, batch and KV dtype default through the auto-defaults planner (card count for TP, the largest fitting
context tier, q8_0/q4_0 by VRAM headroom) and one `value -- why` line per field is printed unless `--json`;
`--context`, `--batch`, `--kv-type` and `VEGAJET_TP/CTX/BATCH/KV/SPEC` override it. It does not write or consume
cache entries yet.

`--sub4 q3|q2-capacity` adds the VJQ3_DOT8 / VJQ2_DOT8 fallback for routed-expert tensors when the
source-byte placement overflows: the plan then prints the per-tensor choice, the repacked byte sizes and
the new card totals, and refuses (exit 1, reason printed) when a class cannot be packed. `q2-capacity`
is the only way to get the 2-bit format and prints `capacity mode`; `--json` carries the same data under
`sub4`. Nothing is repacked while the source layout fits. Layout: `docs/specs/VJQ_SUB4.md`.

For compatibility, explicit legacy bench flags without CPU-planner flags retain the older path:
`vegajet plan <model-file> [bench options] [--json-out FILE] [--gpu SPEC]`. Identical to `vegajet bench --dry-run`:
takes every `bench` option, plans and validates, and never constructs the KFD runtime (on any build). With
`--json-out` it writes a `vegajet.bench.v1` scorecard with `meta.command = "plan"`, `meta.executed = false` and the
plan status; throughput fields stay `null`.

**Rig estimator.** With `--gpus`, `--vram` or `--matrix`, `plan` instead reads the GGUF header only (no tensor data,
no device, any build) and estimates a rig: `vegajet plan <model-file> --gpus N --vram 16|32 [--ctx T] [--kv-bits 16|8]
[--cu 60|64] [--matrix]`. It prints the repacking decision per disk type (the core/quant_registry target, applied
only when the crossover law `bw_new / bw_old > bpw_new / bpw_old` holds and the budget allows; lossless re-layouts
always), the per-GPU VRAM breakdown for TP=N (dense, routed experts, embedding / head, norms, KV, recurrent state,
2 GiB reserve), the largest context that fits, and whether routed MoE experts must be offloaded to host RAM.
`--matrix` prints one line per standard rig (1x16, 2x16, 2x32, 3x32, 4x32, 8x32 GiB). Rig options: `--gpus` 1..8
(default 1), `--vram` 16 or 32 GiB (default 32), `--ctx` tokens (default 8192), `--kv-bits` 16 or 8 (default 16),
`--cu` 60 or 64 (default 60). Exit codes as below; a plan that fits with MoE offload exits 0.

Exit codes: 0 plan fits and code objects validate, 1 model unreadable, plan does not fit, tokenizer or code-object
validation failure, 2 usage error.

## `vegajet autocut`

`vegajet autocut --explain [<model-file> | --model catalog-key] [--cards mi50-32:3] [--score FILE] [--json] [--context N]`.
Calls the same C++ reference solver as `plan`. Without a model, prints the labelled
`ornith-122b` catalog example; this is not a measurement of a local model. Requires
`--explain` or `--score`; no router modification, quantization, pruning or expert offload is enabled.
Common configuration is handled by the existing loader.

| Flag | Meaning |
| :--- | :--- |
| `--score FILE` | Read a complete VJ-206 `vegajet.vjscore.v1` `.vjscore` file. Its monotone `quality_curve.fit.knots` replaces the estimated pruning-retention polynomial; quantization quality, speed and memory remain estimates. |
| `--explain` | Identify measured/estimate retention and show the requested-floor result, quality-first (speed floor waived) and speed-first (quality floor waived) counterfactuals or refusals. Counterfactuals never replace the requested result. |
| `--json` | Emit `autocut.quality_source` (`measured` or `estimate`), `autocut.model_id` provenance, explanation and separate `quality_first`/`speed_first` plans alongside the original `plan`. |

Sparse curve points are linearly interpolated, never extrapolated. Without `--score`,
the existing reference estimate is unchanged. An explicitly supplied invalid/unreadable
score is an error, never a fallback: unsupported schema/metric, partial or missing
points, non-monotone fitted retention, duplicate/unordered p and p outside [0,100]
are rejected. Raw noisy observations may rise if the fitted curve is monotone.
`chosen_p` is not a forced cut decision. Model ID is provenance only, not a
content/quant/calibration identity check; KLD/per-task gates are unverified.
`quality_measured` and `placement_ready` remain false even with measured retention.

Exit codes: 0 estimated targets met, 1 planner refusal or model I/O error, 2 usage,
unsupported metadata or invalid/unreadable score.

## `vegajet bench` and `vegajet run`

`vegajet bench <model-file> [options]` and `vegajet run <model-file> --prompt TEXT [options]` share one parser.

| Flag | Meaning |
| :--- | :--- |
| `--tp N` | Tensor-parallel degree (GPUs per model instance). |
| `--cards SPEC` | Explicit GPU selection alias for `bench` / `run` (same syntax as `--gpu`). |
| `--hw-profile FILE` | Pin a deterministic hardware profile JSON, bypassing live bandwidth probing and failing closed if invalid or unreadable. |
| `--vram-gib G` | VRAM budget per GPU for the planner (default 32). |
| `--bw-gbs B[,B...]` | Per-GPU HBM2 bandwidth for the roofline estimate. |
| `--ctx T` | Context length to plan for (default 32768; the GPU bench caps at 8192). |
| `--reuse R` | Expected expert-reuse factor for the planner. |
| `--draft FILE`, `--draft-model FILE` | Draft model (MTP head or DFlash2 drafter). |
| `--mask-embedding FILE` | Mask-token embedding for the DFlash2 drafter. |
| `--hsaco FILE` | Extra code object to validate / load (repeatable). |
| `--hsaco-dir DIR` | Code-object directory (overrides `VEGAJET_HSACO_DIR`). |
| `--prompt TEXT` | Prompt to tokenize (required for `run`). |
| `--n-predict N`, `-n N` | Tokens to decode (default 32). |
| `--dry-run` | Plan and validate only (what `plan` does). |
| `--json-out FILE` | Write the `vegajet.bench.v1` scorecard; merges into an existing file of the same model and commit. Not with `--interactive`, `--interactive-fifo` or `--sweep` (a scorecard records one configuration; exit 2). |
| `--report FILE` | Write the same `vegajet.bench.v1` scorecard plus a human summary on stdout. Not with `--json-out` (exit 2). |
| `--compare GOLDEN CANDIDATE` | CPU-only comparison of two scorecards (no model, no device): throughput drop, KLD, TMem, spill, parity, first divergence, RAS. Exit 0 pass, 1 regression. |
| `--max-drop PCT` | `--compare`: allowed throughput drop, default 2%. |
| `--kld-max X` | `--compare`: maximum `kld.dot8_prefill_kld`, default 0.02. |
| `--tmem-max C` | `--compare`: maximum TMem, default 75 C. |
| `--ar-wire fp16\|int8` | All-reduce wire format. |
| `--fuse-router`, `--no-fuse-router` | Fused MoE router kernel (default on). |
| `--gdn-splitv`, `--no-gdn-splitv` | Split-V GatedDeltaNet decode (default on). |
| `--gdn-splitv8`, `--no-gdn-splitv8` | Opt in or out of the ordered Split-V=8 GDN pair (off by default). |
| `--no-dot8-fwht` | Disable the FWHT weight and activation rotation. |
| `--pf-moe-iq-lds N`, `--pf-moe-iq-lds32 N` | Routed IQ prefill: 0 off, 1 Gate+Up, 2 also Down. First selects 64 rows, second the 32-row diagnostic. |
| `--pf-moe-iq-lds-layer N` | Restrict the IQ prefill candidate to layer N. |
| `--fuse-back`, `--no-fuse-back` | Fused MoE down/combine back end (default on). |
| `--back-wgs N` | Workgroups for the fused back end, 1..240. |
| `--gu-dot8-layers N` | Gate+Up layers promoted to DOT8, 0..48 (0 = automatic). |
| `--spec-flash` | Flash-attention path inside speculative verify. |
| `--prefill-chunk N` | Prefill chunk, 128, 256, 512 or 1024 (default 1024 since `a6ab3bb`; 512 before). |
| `--down-grp-prefill N` | Down-projection grouping in prefill: 0 per-token, 1 grouped exact, 2 grouped fast, 3 LDS-tiled. |
| `--down-grp-verify N` | Down-projection grouping in verify: 0, 1 or 2. |
| `--pf-fa2`, `--pf-fa2-fp16` | FlashAttention-2 prefill (fp32 / fp16 accumulate). |
| `--pf-gemm N` | Prefill GEMM tile, 0, 64 or 128. |
| `--pf-gdn N` | Prefill GatedDeltaNet variant, 0, 1 or 2. |
| `--pf-gu-tiled` | Tiled Gate+Up prefill. |
| `--prefill-ar-int8` | int8 all-reduce in prefill. |
| `--no-fast-prefill` | Disable every fast-prefill option (chunk 128, no FA2 / GEMM / GDN / tiling). |
| `--prefill-dot8` | DOT8 prefill path (scorecard `pp*_dot8_tok_s` and `dot8_prefill_kld`). |
| `--dot8-fwht` | With `--prefill-dot8`: block-64 orthonormal FWHT tile on the dense attention/GDN projections (rotated VJ_Q4_A8 weight copies + rotated INT4 activations; still lossy W4A4, extra ~1.3 GiB VRAM/GPU). Default off. |
| `--dot8-fwht-layers N` | With `--dot8-fwht`: rotate only layers `0..N-1` (0 = all 48; `N=1` isolates one layer for an A/B). |
| `--prefill-dot8 --dot8-fwht` (measured) | Two 150 W MI50s, 48 layers: pp512/pp2048 1,413.86/1,493.45 tok/s; first tokens 314/9338. Mean KL(W4A8 ∥ W4A4) 0.000939 on four 256-token prompts. Lossy, opt-in. |
| `--dot8-clip A` | DOT8 activation clip. |
| `--dot8-scope N` | DOT8 scope: 0 all, 1 dense only, 2 MoE Gate+Up only. |
| `--suffix-decode` | Suffix-tree speculative decoding. |
| `--suffix-max-draft N` | Suffix draft length, 1..15. |
| `--spec-gdn` | Speculative GatedDeltaNet state handling. |
| `--zero-tax-catchup` / `--no-zero-tax-catchup` | Deferred draft catch-up, **default on since v0.1.1** (TP=3 Hybrid tg128 code: 338.90 -> 367.24-368.89 tok/s, tg512 323.09 -> 361.36-361.89, 129/129 lossless). Earlier opt-in measurement: On the two-card 150 W Hybrid tg128 code benchmark: 290.21 / **311.87** / 290.00 tok/s (off/on/off), all 129/129 tokens matched. Not a prose parity or general serving claim. |
| `--fr-spec N` | FR-Spec LM-head shortlist size: 0 or a multiple of 512 up to 131072. |
| `--mtp-k N` | MTP draft length, 1..6. |
| `--gu-grp-verify` | Grouped Gate+Up in verify. |
| `--spec-force-reject` | Reject every draft (speculation overhead A/B). |
| `--dflash-k N` | DFlash2 block, 1..15. |
| `--dflash-p-min P` | DFlash2 acceptance threshold. |
| `--profile-stages` | Per-stage decode timing. |
| `--pp-stages` | Per-stage prefill timing. |
| `--ar-timeline` | All-reduce timeline. |
| `--dot8-ab` | DOT8 vs baseline A/B. |
| `--pack FILE` | Serve the VJ-201 pre-packed per-rank weight planes from a `.vjpack` (written by `vj_pack_write` at the same `--tp` and bandwidth split) instead of repacking them from the GGUF; the pack is bound to this load's tp, per-rank row splits and model digest, and a mismatch is exit 1 naming both sides. Default off; a SUB4 / TCC-xor / `--dot8-ab` load bypasses the pack. |
| `VJ_PROMPT_IDS=ID[,ID...]` (environment, converted pack directory only) | Exact prompt token ids (comma and / or blank separated) instead of `--prompt`: no tokenizer, no BOS added. Used to replay the ids of a reference capture. A non-number, an empty list or an id outside the vocabulary is exit 2; `--dry-run` validates it without a device. |
| `--ab-no-prepush` | A/B: disable the epilogue BAR0 prepush. |
| `--dump-hidden FILE` | Dump hidden states. |
| `--dump-logits FILE` | Dump logits. |
| `--dump-tokens FILE` | Write the generated greedy token ids (one per line after a `#` header) for `tools/token_compare.py`; a write failure fails the run. Not with `--interactive`, `--interactive-fifo` or `--sweep` (exit 2). |
| `--gdn-state-dump FILE` | Dump GatedDeltaNet state. |
| `--prefill-seq` | Sequential (non-chunked) prefill reference. |
| `--interactive` | Keep the model resident and read commands (run, parity, reload of a code object) from stdin (GPU builds). |
| `--interactive-fifo PATH` | Same, reading commands from a named pipe (`tools/vj_bench_warm.sh` drives it). |
| `--sweep "A ; B"` | Run several variants in one warm process; each variant is a flag list and/or `VAR=value` settings, separated by `;`. |
| `--dump-golden-layers DIR` | Capture the golden layer fixture (layer 0 GDN + layer 3 GQA) for `vegajet_layer_test` / `tools/vj_dev.sh` into DIR. |
| `--bench-ar` | All-reduce micro-bench only (GPU builds). |
| `--bench-gemv` | GEMV A/B micro-bench only (GPU builds). |
| `--backend kfd\|cpu\|vulkan\|auto` | Compute backend, resolved against `vegajet features`; default `auto`, the same resolution order `vegajet features` lists. See the backend table under `vegajet features`. |
| `--op REGISTER` | With `--backend vulkan`: one VJ-309 register (`gemv_f32`, `gemv_q8_0`, `gemv_q4`, `rmsnorm`, `swiglu`, `softmax`) from generated fixtures; the same path as `vegajet vk-smoke --op`. Without `--backend vulkan` it is a usage error. |

Before the Ornith GPU runner reserves its per-GPU arenas (2 GPUs, about 30 GiB each), `bench` and `run` check the
selected GPUs (`--gpu` / `VJ_GPU_DEVICES`) against the runner's GPU count, its arena and the planned weights + KV +
state per GPU, and stop with exit 1 and a message stating what is needed and what was found (alpha portability
patch).

Exit codes: 0 success, 1 model unreadable, plan does not fit, the selected GPUs cannot hold the model, tokenizer or
code-object validation failure, 2 usage error, 3 no GPU backend (`--bench-ar`, `--bench-gemv`), runtime open, code-object load or execution failure.

## `vegajet run --universal` and `vegajet serve --universal`

One-command front ends for the universal engine: they keep the parser above (or `vegajet serve`'s) and change only
where the token path comes from. Instead of the per-architecture engine registry, the artifact is opened through
`universal::open_executor` and the universal VM engine is attached as its engine factory, with the tensor-parallel
width, the code-object directory and the configuration the flags below name. What the artifact contains decides the
model: there is no model-name branch on this path, and an artifact the support gate refuses is reported with the
tensor, the op and the shape before anything is allocated.

The tokenizer, the chat template and the end-of-sequence token all come from the GGUF itself: the prompt is rendered
with the file's own template (the same path `serve` uses), encoded with the file's byte-level BPE vocabulary, and the
generated ids are printed as the bytes they stand for.

| Flag | Meaning |
| :--- | :--- |
| `--universal` | Attach the universal VM engine through `open_executor` instead of the engine registry. `run` and `serve` only; every other subcommand keeps its own path. |
| `--tp N` | Tensor-parallel ranks for the engine (default 1). Each rank holds its row-split share of every projection. |
| `--ctx T` | Context length handed to the executor; 0 (the default) keeps the artifact's own default. |
| `--hsaco-dir DIR` | Code-object directory the backend loads; `VEGAJET_HSACO_DIR` is used when the flag is absent. |
| `-m FILE`, `--model FILE` | `run` only: the GGUF to run (the first positional argument also works). |
| `-p TEXT`, `--prompt TEXT` | `run` only: the prompt, rendered as a single user turn. Required. |
| `-n N`, `--n-predict N` | `run` only: tokens to decode, 1..4096 (default 16). |
| `--sweep N` | `run` only: N runs of the same prompt in one process, 1..64. Weights are loaded and uploaded once; per-sequence device state is re-zeroed at the start of every run. Prints the load time once, then per run the prefill / decode times and ms per token, and whether the tokens equal run 0's. Exit 0 only when every run is token-identical to run 0. |

`run --universal` takes `--dp N` (data-parallel replicas, 1..8, default 1) and `--batch N` (streams per replica,
1..11, default 1); see `vegajet run --universal --help`.

`serve --universal` also takes `--dp N` (1..8), but not with the semantics of plain `serve`:

- `--tp` defaults to 1. It is not derived from the selected GPUs divided by `--dp`, and `--tp` x `--dp` is not checked
  against `--gpu`.
- `--slots` is split across replicas: per replica = clamp(ceil(slots / dp), 1, 11) (`--slots` unset counts as `dp`),
  total slots = dp x per replica, and the server runs that many workers. The 1..64 `--slots` range of the plain
  `serve` table does not apply as written.
- With `--dp > 1` each replica keeps its own continuous batching (plain `serve --dp > 1` does not).

Exit codes: 0 success or clean shutdown, 1 the artifact or its tokenizer cannot be read or the support gate refused
it, 2 usage error, 3 the VM engine could not attach (CPU-only build, `VJ_ALLOW_GPU` unset, no GPU, no hardware
profile to settle the weight budget) or generation failed.

## `vegajet features`

`vegajet features [--json]`. Lists every registered feature (ID, name, category, wiring status, the CLI flag that
reaches it) and every compute backend with its availability on **this** machine. `--json` prints the
`vegajet.features.v1` schema (`backends` and `features` arrays). Nothing touches a device except the Vulkan probe
described below: it opens the Vulkan loader and the device `VJ_VK_DEVICE` selects, then destroys it.

| Flag | Meaning |
| :--- | :--- |
| `--json` | Machine-readable registry (`vegajet.features.v1`). |

Backends:

| Name | Availability | Scope (what `--backend <name>` reaches) |
| :--- | :--- | :--- |
| `kfd` | `VEGAJET_CPU_ONLY=OFF` build | full: the Ornith GPU runner (`bench`, `run`, `soak`, `serve`) |
| `cpu` | always | full: planning and the CPU reference paths |
| `vulkan` | `-DVEGAJET_VULKAN=ON` build **and** a Vulkan loader, a device passing `VJ_VK_DEVICE`, and embedded SPIR-V (see `vegajet vk-smoke` below) | `vk-smoke` and `bench/run --backend vulkan --op <REGISTER>`; no model runner yet (C309-6/-7) |

Availability of `vulkan` is detected at run time, not fixed at configure time: `features`, and every explicit
`--backend vulkan`, probe the loader, the selected device and the SPIR-V and report the first step that failed (a
`VEGAJET_VULKAN=ON` build on a host with no ICD reports "no Vulkan ICD"). `--gpu` does not apply to the Vulkan probe:
on a mixed machine `VJ_VK_DEVICE` (`index | name substring | substring#N`) picks the device, and a value that
matches nothing is an error, never a fallback to another device.

## `vegajet vk-smoke`

`vegajet vk-smoke [--op REGISTER] [--repeat N]`. The VJ-309 Vulkan backend on generated fixtures: no model file, no
plan, no `--gpu` selection, nothing opened except the selected Vulkan device. Each register is dispatched, compared
with the `ir/cpu.cpp` interpreter, dispatched a second time on the same buffers and required to be bitwise identical
(a backend that answered without running a shader fails here). The printed time is the median dispatch time of a
small fixture: launch latency, not a throughput claim.

| Flag | Meaning |
| :--- | :--- |
| `--op REGISTER` | One register instead of all six: `gemv_f32`, `gemv_q8_0`, `gemv_q4`, `rmsnorm`, `swiglu`, `softmax`. |
| `--repeat N` | Dispatches per timed sample, 1..100000 (default 8). |

`vegajet bench --backend vulkan --op REGISTER` (or `run`, same path) is the same run; without `--op` both run every
register. Exit codes: 0 every register matched, 1 a mismatch or dispatch failure (the message names the register and
the element), 2 usage error, 77 skipped (no Vulkan device, no embedded SPIR-V, or a build without
`-DVEGAJET_VULKAN=ON`; `ctest` treats 77 as SKIP for `test_vk_ops`, `test_vk_dense` and `test_vk_cli_smoke`).

`--backend vulkan` is fail-closed: a model file, `--prompt`, `--bench-ar`, `--bench-gemv` and `--dry-run --op` are
usage errors naming this path, an unavailable backend exits 3 naming the detection step that failed, and an unknown
`--op` lists the six registers. It never falls back to the KFD runtime. `VEGAJET_BACKEND` in the environment has no
effect: only the flag selects a backend, so a queued rig job cannot pick Vulkan by accident.

## `vegajet doctor`

`vegajet doctor [--json] [--bench] [--dry-run] [--gsf12] [--os [--root DIR]] [--fix [--yes] [--allow-root] [--root DIR]] [--live-link [--seconds N]] [--gpu SPEC]`. Read-only unless `--fix --yes` writes user-level files or `--fix --allow-root` runs confirmed root-level fixes.

Rig-specific properties are reported as WARN, not FAIL, so other hosts get an informative report: a BAR0 smaller than
32 GiB or above the 44-bit ceiling, fewer KFD P2P links than N-1, a single GPU, and a power cap above the reference
PSU budget (200 W per GPU for N <= 3, 150 W for N >= 4). Device access is checked with `stat()` only (no device node
is opened): a missing `/dev/kfd` or render node, or one the user cannot read and write, FAILs with the owning group and
the `usermod` line that fixes it. ECC errors, HBM temperature and unsafe kernel flags still FAIL. `--gsf12` keeps the
reference rig's strict rule set.

| Flag | Meaning |
| :--- | :--- |
| `--json` | Machine-readable legacy report. |
| `--report` | Versioned anonymized family inventory on stdout; no GPU selection, device opens or measurements. Only combines with `--root`. |
| `--bench` | Calibrate and save the hardware roofline profile (`$HOME/.config/vegajet/hw_profile.json`; GPU). |
| `--dry-run` | Accepted for symmetry; doctor never writes hardware state. |
| `--gsf12` | G-SF-12 preflight: zero GPU jobs, guard / fan services stopped. |
| `--os` | Rules-only OS report: Linux >= 7.0, `amdgpu` `vm_block_size` / `vm_size` / `noretry` on `/proc/cmdline`, and stat-only `/dev/kfd` access; never opens a device node. |
| `--fix` | Print the safe fix for every failed doctor rule with its `VJ-E` code. Dry run by default; `--yes` applies only user-level files (config, cache directory, systemd user unit). Root-level fixes (groups, module load, udev rule) are printed as `run as root: ...` and never executed without `--allow-root`. The kernel command line, VBIOS, power caps, `pp_table`, `amdgpu` module parameters and reboots are never touched. |
| `--yes` | With `--fix`, apply user-level fixes (and with `--allow-root`, confirm root fixes without an interactive prompt). Without `--fix` it is a usage error. |
| `--allow-root` | With `--fix`, display the exact root-level commands and prompt `Apply root fixes? [y/N]: ` on an interactive TTY before running them; defaults to No on empty, invalid, or non-TTY input unless `--yes` is also passed. Without `--fix` it is a usage error. |
| `--root DIR` | With `--os`, `--fix` or `--report`: evaluate against a fixture filesystem root instead of `/`. |
| `--live-link` | Sample the PCIe host link while a GPU kernel runs (idle downclock vs a stuck 2.5 GT/s). |
| `--seconds N` | Live-link sampling window (default 10, at most 3600). |

Exit codes: 0 no failing check and nothing left to fix, 1 a check failed or a fix is still pending / could not be written, 2 unknown option.

## `vegajet qualify`

`vegajet qualify [--root DIR] [--model FILE] [--hsaco-dir DIR] [--soak-seconds N]
[--soak-gib GiB] [--tp N] [--out FILE] [--validate FILE]` writes one anonymised qualification
report, or checks an existing one. Nothing is uploaded; publishing is an explicit
user action, and existing destinations (including symlinks) are refused, never
overwritten. New reports use owner-only permissions.

With a KFD device node under `--root` and a `--model`, three real commands run and
their evidence is recorded. Children are pinned to the measured card through
`VJ_GPU_DEVICES`; the measured card is the first card of the `--gpu` /
`VJ_GPU_DEVICES` selection (index 0 by default), and `card_index` names it.

- `parity`: `vegajet bench --suffix-decode` for the reference Ornith model
  (GGUF `general.architecture` `ornith`, `qwen35moe` or `qwen3_5_moe`): the
  32/32 greedy code capture and the 129/129 speculative capture must both match
  the built-in Tier-1 references. Any other model runs one deterministic prompt
  twice and requires byte-identical greedy token dumps (self-consistency).
  The bench child runs at `--tp N` on the first N cards of the selection, so a
  reference model that does not fit one 32 GiB card can still be checked
  (`VJ_GPU_DEVICES=0,2 vegajet qualify --tp 2 ...`); the soak and the RAS delta
  stay on the measured card. When the engine refuses the plan for want of
  per-card VRAM (`... needs X GiB > Y GiB VRAM`), the step is `skip` with
  reason `Reference model does not fit the qualification layout; parity is not
  applicable`, the two numbers go into `metrics` (`needs_gib`, `vram_gib`), and
  a warning is appended: that is a capacity statement, not a card failure, and
  such a report never reaches `qualified`.
- `soak-600s`: `vegajet soak --seconds 600 --gib 12`; every reported pass must
  have zero data-pattern mismatches and the process must exit 0.
- `ecc-delta`: `ras/*_err_count` under the card's DRM device read before and after
  the run; CE, UE and DE deltas must all be zero. A card that exposes no RAS
  counter block is `skip`, which cannot qualify.

`verdict` is `qualified` only when every step passed, `needs-rig` when there is no
KFD node or no `--model` (nothing is executed), and `unqualified` otherwise. Step
`status` is one of `pass`, `fail`, `skip`, `needs-rig`, `not-run`; each step also
carries `duration_s` (wall seconds) and step-specific `metrics`. Child output is
parsed for numbers and never copied into the report.

| Flag | Meaning |
| :--- | :--- |
| `--root DIR` | Filesystem root for KFD/DRM inventory, kernel release, the RAS counters and the existence check for `/dev/kfd`; default `/`. |
| `--model FILE` | Model file for the parity step. Without it no GPU step is executed. |
| `--hsaco-dir DIR` | Code-object directory passed to the soak child. |
| `--soak-seconds N` | Requested soak duration in seconds (default 600). Anything below 600 fails the step instead of passing it. |
| `--soak-gib GiB` | Soak arena size per card, 1–30 (default 12, which fits a 16 GiB SKU). |
| `--tp N` | Cards the parity bench runs on, 1–8 (default 1), taken from the front of the `VJ_GPU_DEVICES` selection; the soak and the RAS delta stay on the measured card. |
| `--out FILE` | Destination JSON; default `qualification.json` in the current directory. |
| `--validate FILE` | Check an existing report against the schema and the anonymity gate instead of running steps. |

Exit codes: 0 report written or report valid, 1 write error or report rejected by the anonymity gate, 2 usage error.

### Inventory report schema (version 1)

`doctor --report` emits one JSON object with `schema_version: 1`, `host.kernel`
(the root's kernel release, or `unknown`), `cards[]` and human-readable `warnings[]`.
Cards contain `family` (`unknown` when identity is ambiguous), `gfx_target`
(`gfx906`, `gfx908` or `unknown`), `cu` (actual SIMD count / 4; zero if unknown),
`vram_bytes` (sum of local banks; zero if unknown) and `nominal` (null if unknown).
Nominal fields are `source` (always `SKU estimate, not measured`), `vram_gib`
(binary GiB), `hbm_gbs` (decimal GB/s peak), `cu`, `pcie_gen` (supported generation,
not trained), `xgmi_capable`, `large_bar_expected` and `default_power_cap_w` (watts,
not configured). No UID, node number, bus address, hostname, serial, firmware ID
or machine path is serialized. Missing inventory is an empty array plus warnings,
not evidence of support or a successful qualification. Report generation exits 0;
usage errors exit 2 and stdout write errors exit 1.

### Qualification report schema (version 2)

`qualify` emits `schema: "vegajet.qualify.v1"`, `schema_version: 2`,
`generated_utc`, `verdict`, `qualified` (true exactly when `verdict` is
`qualified`), `card_index` (0–63), `sku`, `cards[]` (the same inventory objects as
`doctor --report`), `gpu_steps[]` (`name`, `status`, `duration_s`, `metrics`,
`reason`), `throughput` (`parity_tok_s`, `soak_host_wall_gbs`) and `warnings[]`.
`hashed_id` is present only when the card exposes a KFD `unique_id` and a random
salt was available: it is `sha256:` plus the hex SHA-256 of a per-report random
salt and the id, and the salt is never stored, so two reports about one card
cannot be linked. An unsalted hash is never written. No hostname, serial, PCI
address, model path, machine path or raw identifier is serialized; `reason` is
fixed process text, never child output.

The JSON Schema is `docs/schemas/qualify-report.schema.json`; the same anonymity
gate is enforced by `qualify --validate` and by `tools/qualify_aggregate.py`, which
counts distinct qualified reports per SKU and marks a SKU community-verified at
three or more. Mixed-ISA inventories are warned, never converted into one TP
profile.

## `vegajet soak`

`vegajet soak [--seconds 60] [--gib 28.5] [--chunk-mib 512] [--hsaco-dir DIR]` or `vegajet soak --p2p [--gib 4]`.

| Flag | Meaning |
| :--- | :--- |
| `--seconds N` | Soak duration (default 60). |
| `--gib G` | Arena size per GPU (default 28.5; for `--p2p`: payload size, default 4). |
| `--chunk-mib N` | Fill / verify chunk. |
| `--p2p` | Peer-to-peer copy soak between the GPUs. |
| `--hsaco-dir DIR` | Code-object directory. |

Exit codes: 0 soak passed, 1 data-pattern errors found, 2 usage error, 3 no GPU backend, runtime, allocation,
dispatch or verify failure.

## `vegajet serve`

`vegajet serve <model-file> [--gpu SPEC] [--tp N] [--ctx T] [--slots N] [--hsaco-dir DIR] [--dry-run] [common]` or
`vegajet serve --mock [--gguf TOKENIZER-FILE] [--slots N] [common]`. On GPU builds, `serve <model-file>` serves the
Ornith-122B (`qwen35moe` / `qwen3_5_moe` / `ornith`) backend live on 2× 32 GB gfx906 (single-slot greedy GPU argmax);
`--slots > 1` continuous batching is active on `--mock`. Endpoints: `GET /health`, `GET /v1/models`,
`POST /v1/chat/completions` (JSON or SSE, `tools` / `tool_choice`, `reasoning_content`), `POST /v1/messages`
(Anthropic Messages API on the same queue and generator: JSON or SSE events, `tool_use` / `tool_result` / `thinking`
blocks, `stop_sequences`, Anthropic error bodies), and `GET /metrics` (Prometheus text exposition).
The embedded web UI at `GET /` reads four JSON data routes on the same API key: `GET /vj/v1/rig` (the
`doctor --report` inventory for `VJ_SYSFS_ROOT`, plus the served model id), `GET /vj/v1/plan?cards=mi50-32:3`
(the CPU planner over the served model's GGUF metadata plus the metadata-only placement; 404 on a `--mock`
server, 422 when the metadata is outside the reference solver) and `POST /vj/v1/plan` for the same object with an
explicit, validated body — `{"cards":"mi50-32:3","context":8192,"tp":3}`, every field optional, unknown fields a
400 (`goal` and `kv_bits` are not accepted yet), bodies over 4096 bytes a 413, `tp` must equal the card count of
`cards` — `GET /vj/v1/advisor?cards=mi50-32:3&ctx=8192&limit=20` (the built-in `planner/catalog.cpp` reference
list ranked by the same CPU planner, one explanation per entry, refused entries kept with their reason; every
number is an estimate, the VJ-214 signed catalog is still the authority for measured scores) — an optional
`goal=SUBSTRING` narrows the ranking to model ids or family names that contain it (an unseen goal is a 400) —
`GET|POST /vj/v1/advisor/jobs` and `GET|DELETE /vj/v1/advisor/jobs/<id>` (the bounded 64-job history: `plan`,
`pull`, `bench`; a `pull` reaches the terminal `served` state only when the download really happened, otherwise
the job fails and names `vegajet models pull`) and
`GET /vj/v1/logs?since=SEQ&limit=N` (the in-memory log tail, 512 records, with `Bearer` tokens and
`api_key`/`token`/`secret`/`password` values redacted). CORS is off by default (same-origin UI, no
`Access-Control-Allow-Origin` header); `--cors-origin` / `VEGAJET_CORS_ORIGINS` / `cors_origins` allow exact
origins, one list, flag > env > file, and only a listed origin gets the header (preflights are answered before the
API-key check). See `docs/api/openapi.yaml`.
The model path is a positional argument or `--model`. For GGUF, the tokenizer and chat template come from the
model file; `--mock` answers with a canned reply and needs no model (a GGUF given with `--gguf` supplies the tokenizer).

For a converted DeepSeek V4.1 pack, use `vegajet serve <pack-directory> --tp 3`. The VM uses the pack manifest and
checkpoint metadata; `tokenizer.json` comes from the pack directory or the resolved checkpoint source. Chat uses
DeepSeek V4.1 role markers and DSML, including tool-result turns. If the pack uses Engram, the matching
`engram_hash_tables.bin` must be beside the pack or in its source directory (or selected via `VJ_ENGRAM_HASH_TABLES`).
`--dry-run` validates the plan and tokenizer without opening a device and reports a missing hash-table image.
Pack serving currently uses one request slot, with greedy generation and the native chat format. The DS4.1 promoted
settings apply automatically; explicit environment settings still win and fast prefill remains opt-in.

A model file starts the engine registered for its architecture on the selected GPUs, with `--tp` equal to the number
of GPUs selected. This release registers no streaming GPU engine: `serve <model-file>` validates the file, the GPU
selection and `--tp`, then exits 3 naming the architecture (a CPU-only build says it was built with
`VEGAJET_CPU_ONLY=ON`). `--mock` is complete on every build.

| Flag | Meaning |
| :--- | :--- |
| `--model FILE` | Model file (instead of the positional argument). |
| `--dry-run` | Print the auto-chosen tp/ctx/batch/kv/spec with one reason line each, never read the tokenizer or open a device; exits 0. |
| `--mock` | CPU mock engine (no model, no GPU). |
| `--gguf FILE` | Tokenizer / chat-template source for `--mock`. |
| `--host ADDR` | Bind address (default 127.0.0.1); LAN requires explicit `--host 0.0.0.0`. |
| `--config FILE` | Shared flat TOML configuration (environment > CLI > file). |
| `--api-key KEY` | Optional bearer key for every HTTP route; prefer `VEGAJET_API_KEY`. |
| `--log-level LEVEL` | Shared stderr threshold: debug/info/warn/error/off. |
| `--port N` | Port, 0..65535 (default 8080; 0 picks a free port, printed in the listening line). |
| `--model-id NAME` | Model name reported by `/v1/models` and in responses. |
| `--slots N` | Concurrent sequences, 1..64 (continuous batching; needs an engine with a batch path, e.g. `--mock`). |
| `--max-queue N` | Queued requests before 503, 1..4096 (default 16). |
| `--max-body-mib N` | HTTP request body cap in MiB, 1..256 (default 64). Set `8` for the previous limit. Oversize requests return 413. Independent of `--ctx` and the JSON value limit. Incomplete uploads over 1 MiB share a 256 MiB budget (including headers; exhaustion returns 503). Allow for queued prompts when sizing host memory. |
| `--tp N` | Tensor-parallel degree, 1..8; `--tp` x `--dp` must equal the number of selected GPUs. |
| `--dp N` | Data-parallel replicas, 1..8 (default 1): one engine per group of `--tp` selected GPUs, loaded in turn. Without `--tp`, `--tp` defaults to the selected GPU count divided by `--dp` (integer division), so a count that is not divisible exits 2; any `--tp` x `--dp` that differs from the selected GPU count exits 2 as well. Exit 3 only when a replica cannot be created. With `--dp > 1` the batch path is off: `--slots > 1` is reduced to 1 with a note, `--role` and `--spec` lose the batch path, each replica serves one request at a time from a first-free pool, workers = `--dp`, and `--max-queue` is raised to at least 4 x `--dp`. Ignored with `--mock`; `--dry-run` does not validate it (it prints TP only, "one per selected GPU" when `--tp` is unset). `serve --universal` differs, see the `--universal` section. |
| `--max-tokens-cap N` | Upper bound on `max_tokens` for every request, 1..1048576, itself capped at the context length (default: the context length). |
| `--ctx T` | Context length, 256..1048576. |
| `--hsaco-dir DIR` | Code-object directory for the engine. |
| `--chat-format F` | `auto` (from the GGUF template), `chatml`, `qwen25`, `qwen3` or `ornith`. |
| `--enable-thinking` | Leave reasoning on in the chat template. |
| `--reasoning-format F` | `auto` (split `<think>` into `reasoning_content`) or `none`. |
| `--request-log FILE` | Append one JSON line per request (`ts`, `id`, `status`, `finish`, token counts, `ttft_ms`, `tpot_ms`, `e2e_ms`, `cancelled`); never prompt or reply text. File created 0600. |
| `--metrics-hw` | Add read-only GPU sysfs telemetry to `GET /metrics`: edge / junction / memory temperature, power, RAS UE / CE counts of umc, sdma, gfx, mmhub, pcie_bif, hdp. |
| `--spec MODE` | Speculative draft source: `off` (default), `suffix` (always draft from the request's suffix tree and the shared cross-request tree), `auto` (the per-step governor decides), `slimspec` (the SlimSpec draft head, a low-rank F16 sidecar run on the IR CPU interpreter). Needs `--slots > 1` on a batch path; the target verifies every draft, so output tokens are identical to `off`. `VJ_SPEC` / `spec` override. `slimspec` also needs the head file below and, to propose anything, the frozen engine's hidden-state draft hook. |
| `--spec-slimspec FILE` | SlimSpec head sidecar (magic `VJSLIMH1`, F16 `w1`/`w2`/`u`); resolved per field as flag > `VJ_SLIMSPEC_WEIGHTS` > the `spec_slimspec_weights` config key. Absent: `--spec slimspec` exits 2. Unreadable or inconsistent: exit 1. Only `slimspec` uses it. |
| `--role ROLE` | Node role: `both` (default: prefill and decode locally), `prefill` (prefill the prompt, sample its first token, hand the KV to a decode node) or `decode` (never prefill: wait for a shipped prefix, then decode). Needs `--slots > 1` on a batch path; without one the server notes it and runs as `both`. `VJ_ROLE` / `role` override. |
| `--cors-origin ORIGIN` | Allow one exact browser origin (`https://host:port`, no path, no wildcard) to call this server cross-origin; repeat the flag for more. Resolved as flag > `VEGAJET_CORS_ORIGINS` > the `cors_origins` config key, and the first layer that names a list wins as a whole. Default (empty): same-origin only, no `Access-Control-Allow-Origin` header is sent. An invalid entry (wildcard, path, non-http scheme) is exit 2. |
| `--model-dir DIR` | Where a downloaded model would land. The Advisor's download row reports it; `--mock` simulates a pull into it and writes nothing. Default `$HOME/.cache/vegajet/models`. |

`GET /metrics` (always on) serves the Prometheus text format: request / failure / cancellation and token counters,
TTFT, TPOT and end-to-end histograms, active batch and queue gauges, prefix-cache and MoE LRU hit rates,
speculative `mean_accept`, and the HTTP front end's counters (`vegajet_http_*`).

Exit codes: 0 clean shutdown (SIGINT / SIGTERM), 1 model, tokenizer or request-log file unreadable, 2 usage error (bad flag,
GPU selection, `--tp` mismatch, `--mock` with a model), 3 no engine for the architecture, engine start failure or
bind failure.

## `vegajet top`

`vegajet top [--url http://127.0.0.1:8080] [--sysfs] [--sysfs-root DIR] [--interval S] [--frames N] [--once]`.
A zero-dependency ANSI dashboard: requests and rates, generated tok/s, TTFT / TPOT p50 and p95 (from the histogram
buckets), batch and queue, prefix-cache and MoE LRU hit rates, speculative `mean_accept`, and a GPU table (edge /
junction / memory temperature, power, RAS UE / CE per block; `UE!` marks uncorrectable errors). It only sends HTTP GETs
and reads sysfs files: it never writes hardware state.

| Flag | Meaning |
| :--- | :--- |
| `--url URL` | Server whose `GET /metrics` is shown (default `http://127.0.0.1:8080`; `http://` only). |
| `--sysfs` | Read the local GPUs' telemetry from sysfs directly (read-only); works without a server. |
| `--sysfs-root DIR` | sysfs mount point for `--sysfs` (default `/sys`; implies `--sysfs`). |
| `--interval S` | Seconds between frames, 0.1..60 (default 1). |
| `--frames N` | Stop after N frames (default: until Ctrl-C). |
| `--once` | One plain frame (no screen clearing, no colors), then exit. |

Exit codes: 0 ok, 1 nothing could be read (`--once` with the server unreachable and no sysfs data), 2 usage error.

## `vegajet chat`

`vegajet chat [--url http://127.0.0.1:8080] [--model NAME] [--system TEXT] [--max-tokens N] [--temperature T]
[--no-stream]`. Reads lines from stdin; replies stream as they are generated (reasoning dimmed on a terminal).
Commands: `/stats` (turns, prompt / completion tokens, last time-to-first-token and tok/s), `/clear` (forget the
conversation, keep the system prompt), `/save FILE` / `/load FILE` (the conversation as JSON, file created 0600),
`/system TEXT`, `/help`, `/quit` (also `/exit`, Ctrl-D).

| Flag | Meaning |
| :--- | :--- |
| `--url URL` | OpenAI-compatible server: `vegajet serve`, the swarm router, ... (default `http://127.0.0.1:8080`). |
| `--model NAME` | Model name sent with each request (default: the server's). |
| `--system TEXT` | System prompt. |
| `--max-tokens N` | Tokens per reply, 1..1000000 (default 512). |
| `--temperature T` | Sampling temperature, 0..2 (default: the server's). |
| `--no-stream` | Wait for whole replies instead of streaming them. |

Exit codes: 0 ok (end of input or `/quit`), 1 server unreachable (`GET /health` fails at start), 2 usage error.

## `vj_promoter_trace` (CPU experiment)

Standalone trace replay, **not** a `vegajet bench`/`serve` option and not GPU throughput evidence.
The AutoCut CPU embedding API in `ir/promoter.hpp` uses the same mode resolver. Both default to `off`;
explicit flag beats environment, which beats file, which beats the default (unlike shared server config).

| Flag | Meaning |
| :--- | :--- |
| `--trace FILE` | Required text input, one unsigned `step expert` row per line; steps strictly increase and IDs are original semantic IDs. |
| `--promoter auto\|off` | Enable the CPU policy/cache adapter or retain static placement. |
| `--config FILE` | Mode-only file containing exactly `promoter auto` or `promoter off`; malformed files fail even when a higher-priority mode is present. |
| `--experts N` | Expert count, default 256. |
| `--slots N` | One-layer slot count, default 16; initially holds experts `[0,N)`. |
| `--expert-bytes N` | Payload bytes per expert, default 64; trace payloads are synthetic. |
| `--budget-bytes N` | Resident **plus pending** byte cap, default slots times expert bytes. |
| `--help` | Usage without reading config or trace. |

Prints actual replay route/hit/promotion counts and a checked budget/ledger verdict. No model or device access.
AutoCut CPU integration instead caches copies of the real gate/up/down F32 expert banks, maintains original IDs
after structural cuts, and uses the existing terminal-wait cold backend on misses. Its supplied byte budget is
separate from the immutable CPU model bindings; it is not a bound on total host RAM. The stage also accepts
VJ-400 `WeightLoader` demand rows, copying a borrowed row before another loader mutation.
GPU decode/serving integration, asynchronous DMA/repack, calibrated slack and performance qualification remain pending.

Exit codes: 0 replay/help passed, 1 malformed arguments/config/trace, I/O error or invariant failure.

## `vj_pp_stage` (CPU IR pipeline experiment)

Pipeline-parallel (VJ-311) driver, **not** a `vegajet` subcommand and not GPU throughput evidence. It builds a
deterministic synthetic Dense or MoE model, lowers it to the schema-2 IR graph, cuts the graph at layer
boundaries (`split_ir_graph`), and runs one stage per thread on the CPU interpreter (`ir/cpu.cpp`). Stages are
joined by `pp::Link`: in-memory loopback, or 127.0.0.1 sockets, shipping the boundary hidden states as `Hidden`
frames. The frozen engine (`models/ornith/ornith_gpu.cpp`) is not involved.

| Flag | Meaning |
| :--- | :--- |
| `--fixture dense\|moe` | Synthetic family: `llama` (dense SwiGLU) or `qwen3_moe` (top-2 of 4 experts), default `dense`. |
| `--layers N` | Transformer layers in the synthetic model, default 2. |
| `--stages N` | Pipeline stages as contiguous layer blocks, default 2; `1 <= N <= layers`, split evenly, lower stages get the remainder. |
| `--sequence N` | Tokens per request, default 4. |
| `--requests N` | Micro-batches in one run, default 4. |
| `--transport loopback\|tcp` | Link under test: the in-memory pair (default) or 127.0.0.1 TCP sockets. |
| `--slots N` | Micro-batches in flight (link ring depth `1..64`), default 2. |
| `--sweep` | Run slots 1, 2 and 4 and print throughput for each (the `B ∈ {1,2,4}` measurement). |
| `--seed N` | Synthetic weight seed, default 1234. |
| `--help` | Usage without building a model. |

It prints the stage layer split, one `[pp] slots=.. requests=.. wall=.. throughput=..` line per slot count, the
`[pp] hop_us p50=.. p99=.. max=.. frames=..` line (submit to visible at the peer, both links), per-stage compute
time, and a `verdict:` line stating whether every request's logits are bit-exact against a single-graph CPU run.
The linked emulation is one-way 50 µs plus 10 Gbit/s serialization, so the printed `hop_us` is the CPU-side
emulated hop, not a measured 10GbE switch.

Exit codes: 0 bit-exact and every hop sampled, 1 pipeline failure or a logits mismatch, 2 usage error.

## Environment variables

| Variable | Read by | Meaning |
| :--- | :--- | :--- |
| `VEGAJET_PROMOTER` | CPU AutoCut runtime / `vj_promoter_trace` only | `auto` or `off`, default `off`; explicit CPU mode flag > this environment value > mode-file setting. Unknown values fail closed unless overridden by a valid flag. Frozen GPU decode and serving do not consume it. |
| `VEGAJET_CACHE_DIR` | CPU pack-cache API | Optional cache directory override; CLI planning does not publish cache files. |
| `VEGAJET_PREFIX_CACHE` | DS4.1 engine (`run`, `serve`) | Prompt-prefix KV cache, on by default (128-token chunks, SWA replay, DSpark-safe). `0`/`off` disables it. Off for embedded MTP. |
| `VEGAJET_PREFIX_CACHE_GIB` | DS4.1 engine | Prefix-cache host-RAM request in GiB (default 12). The joint host-cache budget still caps it: ≤ 12 GiB and ≤ 60 % of the host-cache total. |
| `VEGAJET_PREFIX_CACHE_SPILL` | DS4.1 engine | Persistent spill: unset = the default directory; `0`/`off` = RAM only; `1`/`on`/`auto` = default directory; any other value = that directory. |
| `VJ_PREFIX_CACHE_DIR` | DS4.1 engine | Spill directory; takes precedence over `VEGAJET_PREFIX_CACHE_SPILL`. Records are checksummed, reloaded on restart and kept 16 GiB below the volume's free space. |
| `VJ_PREFIX_CACHE_NAMESPACE` | DS4.1 engine | Extra salt for the spill namespace. Set it, or clear the directory, after local kernel edits on an unchanged commit. |
| `VEGAJET_PREFIX_CACHE_DECODE` | DS4.1 engine | `1` also stores anchors captured during decode (late anchors). Default off: only exact 128-token prompt anchors are stored. |
| `VJ_DS41_TTFT_ZERO_COPY` | DS4.1 prefix restore | Experimental, default off. `1` enables batched restore and readback. A verified greedy checkpoint can supply the next ID; `VJ_DS41_MTP_PHRASE_SLOTS=1` separately opts into five-slot proposals on eligible linear DSpark requests. Proposals still require full verification. |
| `VJ_DS41_SHARED_COMBINE_FUSED` | DS4.1 grouped FITQ | Experimental, default off. `1` fuses shared activation packing and gate/up and selects the shared-down combine for eligible non-EP3 batches. |
| `VJ_DS41_LMHEAD_SHORTLIST_FAST` | DS4.1 target head | Experimental, default off. `1` selects the wide-grid head. Target verification always uses the full shard, not a draft shortlist. |
| `VJ_DS41_MLA_DECODE_FUSED` | DS4.1 verify | Experimental, default off. `1` selects eligible short and split-KV attention folds with the macro path. |
| `VJ_DS41_DENSE_TRUNK_FUSED` | DS4.1 M12 verify | Experimental, default off. `1` requests dual projection/RMS and WoA/quant fusion where producers and scratch match. Not device-qualified. |
| `VJ_DS41_BAR0_AR_OVERLAP` | DS4.1 TP3 verify | Experimental, default off. `1` requests split publish/consume for eligible cached collectives. A fused shared combine owns its MoE site. Not device-qualified. |
| `VJ_DS41_MULTISLOT_BATCH_OPT` | DS4.1 multi-slot decode | Experimental, default off. `1` requests slot-aware attention and indexer packets for independent committed roots with `VJ_DS41_MULTI_SLOT=1` and 2–8 slots. |
| `VJ_DS41_ENGRAM_PREFETCH_DEPTH` | DS4.1 Engram | `VJ_DS41_ENGRAM_DEEP_PREFETCH=1` opts into multi-ticket reads and staged DMA (default off). Read depth: 2–4, default 3. |
| `VJ_DS41_ENGRAM_HOT_L1_ROWS` | DS4.1 Engram | Row capacity of the optional deep-prefetch hot cache. |
| `VJ_DS41_ENGRAM_LRU_GIB` | DS4.1 engine | Explicit Engram row-LRU size in GiB (0.0625–12). Unset: from the joint host-cache budget (8 GiB on a 62 GiB host). |
| `VJ_DS41_ENGRAM_HIT_UNIFIED` | DS4.1 engine (M=1 decode) | `0` restores the split Engram submit when every row is an LRU hit. Default: one unified step. |
| `VJ_DS41_ENGRAM_SPLIT_SUBMIT` | DS4.1 Engram T0 | Defaults on under `VJ_DS41_VERIFY_ZERO_HOST` unless `VJ_DS41_VERIFY_ENGRAM_FAST` is enabled. On multi-token misses in both sources, the io_uring helper waits for first-source completions before submitting the second. `0` restores one submission; `1` forces prioritization on eligible batches. |
| `VJ_DS41_VERIFY_EN_HIT_UNIFIED` | DS4.1 engine (verify) | `0` restores the always-split Engram staging under `VJ_DS41_VERIFY_ZERO_HOST`. Default: a ready batch goes out as one submission. |
| `VJ_DSPARK_TEMPLATE_CACHE` | KFD runtime (DSpark proposal) | `0` re-bakes the DSpark proposal every step (legacy). Default: cached proposal template (reuse=1). |
| `VJ_AQL_TEMPLATE_SLOTS` | KFD runtime | Kernarg template-region slots per queue (1 KiB each; default 14336, max 63488). `0` = legacy 2048-slot pool. |
| `VEGAJET_EQ3_GDN_TREE` | Universal VM engine (`run --universal`) | `1` arms the Eq3 differential GDN tree (`ops/kernels/vj_vm_spec_ops.hsaco`); default unset/`0` keeps the shipped GDN path byte-identical. The arm still requires the conv-ring and raw-row producers, so it is inert on today's builds even when set. |
| `VEGAJET_BATCH_PREFILL_OFF` | Universal VM engine | Any value, including empty, disables the batched M-row prefill path (otherwise used for prompts of 4+ tokens on batch-eligible engines). Unset: enabled. |
| `VEGAJET_BATCH_SLOTS` | Universal VM engine | Physical batch slots when the engine options leave `max_batch_slots` at 1 or less: parsed with `strtol` without an end check (`4x` reads as 4); a value outside `1..11` is ignored. |
| `VEGAJET_BATCH_VERIFY_OFF` | Universal VM engine | Any value, including empty, disables batched speculative verification (and the tree-speculation arm). Unset: enabled. |
| `VEGAJET_DENSE_W4` | Universal VM engine, support gate | `1` selects the VJ_Q4_DOT8 dense format and the `vj_vm_verify_w4` / `vj_vm_straight_w4` code objects instead of VJ_Q8_DP4A and the Q8 objects. Anything else, or unset: Q8 dense. |
| `VEGAJET_MOE_W4_DOT8` | Universal VM engine (bailingmoe3 / Ling-3.2-Air routed experts, requires `VEGAJET_DENSE_W4=1`) | `1` repacks the trunk Q4_K routed expert tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) at load into the native VJ_Q4_DOT8 image (4.5 bpw XOR-8, nibble plane then FP16 per-32 scales) and decodes them with the routed VJ_Q4_DOT8 paths of the W4 `vj_ling_ffn_pre_gu_w4` / `vj_ling_ffn_post_kq_w4` kernels. Q6_K experts stay on the lossless in-place K-quant path. Unset or any other value: default OFF, Q4_K experts stay lossless VJ_IQ_PACKED. |
| `VEGAJET_HEAD_W4` | Universal VM engine (bailingmoe3 / Ling-3.2-Air LM head) | `1` uploads the LM head `output.weight` as VJ_Q4_DOT8 and dispatches `vj_ling_head_straight_w4` on its own (raw M=1). Default: follows `VEGAJET_DENSE_W4=1` (head W4 ON); `0` forces Q8 only when dense W4 is off (under `VEGAJET_DENSE_W4=1` the head stays coherent with the W4 code objects). |
| `VEGAJET_DEP_RATIO` | Universal VM engine | Float, read at four sites. (1) Engine creation: clamped to 0..0.99 and passed to the VM backend's cache policy as `round(ratio*255)` (bits 16..23). (2) Batched verify launch descriptors, (3) the M=1 straight-line MoE router flags and (4) the MTP-layer straight-line MoE router flags (bits 24..31): used only when the string is non-empty and the value is > 0, as `round(ratio*255)` capped at 252, with no 0.99 clamp. Unset: not passed. |
| `VEGAJET_EQ2_MOE_UNION` | EQ2 MoE expert-union path | `1` enables the expert-union path for routed MoE; any other value, empty or unset keeps the per-slot path. Resolved once per process. |
| `VEGAJET_EQ2_STAGGER` | EQ2 MoE expert-union path | `1` turns on the per-workgroup K-tile `k_start` rotation (TCC stagger) of the union pass. Any other value or unset: off. Resolved once per process. |
| `VEGAJET_EQ2_M1` | EQ2 MoE expert-union path | `1` lets a single-token (M = 1) batch use the union path, for parity or experiments only; otherwise the M=1 super-kernel keeps that shape. Resolved once per process. |
| `VEGAJET_FAST_DOT8` | Universal VM engine, support gate | `1` selects fast DP4A/DOT8 kernels and tier promotion. `run --universal` and `serve --universal` export `1` unless the variable is already set; `run --universal` exports `0` with `--strict-f32`. |
| `VEGAJET_FORCE_Q2_DOT8` | Universal support gate | `1` forces the uniform Q2 DOT8 requant for IQ-typed routed experts when it fits the arena, even if the lossless IQ-packed layout would fit. Default off. |
| `VEGAJET_LING_VERIFY` | Universal VM engine (bailingmoe3 / Ling-3.2-Air, KFD backend) | `2`..`4`: verify the root token and its drafts as one batched pass of up to this many rows. Needs `max_batch_slots` 1; a plan, backend or receive buffer that cannot take it prints a reason and keeps the serial verify. Unset, `0` or out of range: serial verify, nothing allocated or loaded. |
| `VEGAJET_DS41_VERIFY` | Universal VM engine (DeepSeek-V4.1-Flash-1214 / DS41, KFD backend) | `2`..`6`: verify the root token and its drafts as one batched pass of up to this many rows, expanding the DS41 standalone dispatches per token and replacing the k=7 MoE FFN with `vj_ds41_verify_m4` (M<=4, <=12 KiB LDS) or `vj_ds41_verify_m6` (M=5..6, <16.1 KiB LDS, BAR0 64-slot guard). Needs `max_batch_slots` 1; a plan, backend, receive buffer or fused layout that cannot take it prints a reason and keeps the serial verify. Unset, `0` or out of range: serial verify, nothing allocated or loaded. |
| `VJ_DS41_VERIFY_COPRUNE` | DS41 batched speculative verify | `1` enables lossy CoPrune on interior layers with paired gate/up and down verify kernels. Default `0`: full experts. `VJ_DS41_COPRUNE_MAX_UNIQUE` caps residual admission (the per-token core always wins); `0` leaves the cap unconstrained. |
| `VJ_DS41_VERIFY_DRIFTGUARD` | DS41 CoPrune verify only | Experimental, default `0`: no effect on existing behavior. `1` checks both draft and verifier token IDs for protected pieces and uses a request-local ledger. Protected tokens, tool requests, exhausted budget or failed mismatch evidence use unpruned verification. No change to raw M=1 or prompt prefill. The full-logit head can probe probability/rank on mismatches at TP=1 or when sharded across every rank. An unsharded TP head and the Q2-screen head replay those mismatches unpruned; the fused scalar head uses serial verify. `VJ_SPEC_PROF` reports pruned, rejected, and bypassed windows plus relaxed tokens. |
| `VJ_DS41_DRIFTGUARD_BUDGET` | DS41 DriftGuard | Default `0.05`, capped at `0.05`; `0` uses unpruned verification throughout. Bounds only extra draft accepts that disagree with the active verifier, not CoPrune's own token drift, accumulated differences in model state, or task accuracy. The latter require live A/B validation. |
| `VJ_DS41_ADAPTIVE_COPRUNE` | DS41 CoPrune verify only | Default `0`; `1` adds up to two experts to the configured residual-admission cap based on window width and layer depth. Without a fixed cap, the base is `top_k + k_min`. The per-token core and boundary protections remain unchanged. |
| `VJ_DS41_FAST_VERIFY` | DS41 speculative verify | `1` enables native row batching for compatible M=2..6 standalone launches and the existing verify AQL replay path. Default off. Every rank must have compatible row bindings; ring/attention and peer collectives stay ordered. Rebuild the DS41 objects with the host. With `VJ_DS41_VERIFY_REG_TILE=1`, fast verify uses separate 256-thread `vj_ds41_verify_fast_dense_tile_m4` / `_m6` objects. With fast verify off, register tiling still uses the original 64-thread objects. |
| `VJ_DS41_VERIFY_BATCH_ATTN_LONG` | DS41 speculative verify | `1` extends `VJ_DS41_VERIFY_BATCH_ATTN=1` to M=2..6 windows crossing or beyond position 128 when `VJ_DS41_CSA_SPLITKV=1`. Each eligible layer batches RoPE/ring (including undo snapshots), Split-KV partials, and reduction in three dispatches. Requires `vj_ds41_verify_csa_splitkv_m.hsaco` and rank-local scratch; all ranks keep the original schedule if any rank cannot bind the cut. Works with `VJ_DS41_VERIFY_HOST_FAST`. Unset or `0`: no new object probe, load, or scratch. |
| `VJ_DS41_VERIFY_HOST_FAST` | DS41 speculative verify | `1` overlaps a batched M=2..6 Engram prefetch with embedding decode, expansion and other input uploads. Unsupported batch sizes keep the serial lookup; unavailable T0 uses the streamer. Reuses rank-local standalone dispatch templates with fresh positions, epochs, undo addresses and CoPrune fields. VM descriptors and wide-argument runs are expanded as before. BAR0 preflight stays enabled. Default off. |
| `VJ_DS41_VERIFY_GU_COMPACT` | DS41 TP=3 batched K7 verify | `1` selects compact, heavy-owner-first gate/up scheduling ahead of v6/v5. Uses the v3 scratch layout and 256-thread persistent workgroups. Default off unless the routed Q2 mode below is selected. |
| `VJ_DS41_Q2_MOE_LAYERS` | DS41 TP=3 K7 decode and verify | Comma-separated backbone layer indices or inclusive ranges, e.g. `0,2-3,39`. Enables K7 and compact verify. Eligible selected layers convert routed Q3 gate/up banks to Q2 at upload, keep shared W4 and use signed Q8 activations. Takes precedence over the legacy hybrid setting on overlapping layers. Lossy; default empty. |
| `VJ_DS41_Q2_DOWN` | DS41 TP=3 K7 decode and verify | `1` also converts the selected routed down banks to Q2 and enables split v4 verify down. Default off; ignored without `VJ_DS41_Q2_MOE_LAYERS`. |
| `VJ_DS41_VERIFY_DOWN_V3` | DS41 TP=3 batched k7 verify | `1` replaces standalone batched MoE down (including hybrid Q2 gate/up) with 32-row weight-major GEMV tiles and the shared split FP16-wire BAR0 AR/post kernel. Uses the rank-local verify v3 workspace and dedicated verify receive banks; works with `VJ_DS41_VERIFY_HOST_FAST` and CoPrune. The AR object is loaded automatically; the HC boundary split need not be enabled. Use matching rebuilt code objects, including `vj_ds41_verify_ar_post_m.hsaco` with MoE output support. Default off: no down-v3 object probes or loads. |
| `VJ_DS41_VERIFY_DOWN_V4` | DS41 TP=3 batched k7 verify | `1` selects the experimental v4 M=4/6 GEMV code objects over v3, reusing the v3 split ABI, scratch, and selected AR/post object. Does not require the v3 flag. Default off pending device qualification. |
| `VJ_DS41_VERIFY_AR_POST_SPLIT` | DS41 batched speculative verify | `1` replaces compatible TP=3 Mega HC boundaries for M=2..6 with one SYSTEM FP16-wire BAR0 AllReduce + HC post, then two AGENT-only HC passes. Requires the three split code objects and a valid receive/row layout on every rank; incompatible cuts stay per-token on all ranks. Takes precedence over the HC part of `VJ_DS41_VERIFY_BATCH_BOUNDARY` (its router batching is independent) and works with `VJ_DS41_VERIFY_HOST_FAST`. Default off: no split objects opened. |
| `VJ_DS41_VERIFY_MRI` | DS41 speculative verify diagnostics | `1` reports host phase timings and per-rank KFD verify replay outcomes. Samples the emitted rank-0 symbol histogram and interleaves `s_memrealtime` stamps for the first M=4 and M=6 windows below and at/above position 128 (25 MHz timebase on gfx906). No per-kernel host waits. Sampled windows may use extra ring slices; GPU deltas include stamp overhead but exclude waits between slices. Use unstamped windows for host/replay comparisons. Default off. |
| `VJ_DS41_VERIFY_DENSE_V2` | DS41 speculative verify | `1` enables weight-once dense trunk projections for M=2..6 with 256 threads and eight rows per workgroup. Overrides `VJ_DS41_VERIFY_REG_TILE` independently of fast verify. Supports W4A4, Q8 and W4A8 including compatible dual trunk GEMVs. An incompatible binding on any rank leaves that launch scalar on every rank. Default off: `vj_ds41_verify_dense_v2.hsaco` is not loaded. |
| `VJ_DS41_VERIFY_SOL_V2` | DS41 speculative verify | Experimental, default off. Exact `1` enables M=2..6 dense v5 (v4 fallback), compact down v5 plus ordered combine, and vectorized combined HC at eligible boundaries. With verify enabled it selects the dual QKV descriptor instead of decode-only QKV+RMS. Requires the three SOL code objects, staged WoA v3 and split-AR dependencies. GPU parity and speed are not certified. |
| `VJ_DS41_VERIFY_DENSE_V6` | DS41 speculative verify | Default on whenever `VJ_DS41_VERIFY_SOL_V2` is on; exact `0` reverts to dense v5. Routes the M=5..6 W4A8 dual (wq_a+wkv) and W4A4 (wo_b) trunk GEMVs whose K fits the v6 contract (`vjdv6::supported`) to the barrier-once `vj_ds41_verify_dense_v6.hsaco`; Engram, Q8 and Q-B (macro-chain fold) stay on v5. Bit-exact with v5 on CPU; GPU speed not yet certified. |
| `VJ_DS41_VERIFY_WOA_V4` | DS41 speculative verify | Default on whenever a v3 wo_a path is armed (`VJ_DS41_VERIFY_SOL_V2`, `VJ_DS41_VERIFY_GU_WOA_V3` or `VJ_DS41_VERIFY_WOA_CSA_V2`); exact `0` keeps `vj_woa_w4_verify_v3`. Replaces the M=2..6 wo_a compute kernel by the LDS-staged `vj_woa_w4_verify_v4` (same kernarg and prep, dg <= 4096); bit-exact with v3 on CPU; GPU speed not yet certified. |
| `VJ_DS41_VERIFY_DENSE_V4` | DS41 speculative verify | `1` selects workgroup-shared activation staging for M=2..6, overriding dense v3/v2. Uses 128 threads for narrow projections and 256 for wide ones. The optional QKV dual switch still applies. Default off; requires `vj_ds41_verify_dense_v4.hsaco`. |
| `VJ_DS41_VERIFY_DENSE_V3` | DS41 speculative verify | `1` selects pipelined weight-once W4A4, W4A8 and Q8 trunk projections for M=2..6 (one Wave64 and eight rows per workgroup). Takes precedence over dense v2 and the legacy register tile. A declined binding on any rank leaves the launch scalar on every rank. Default off: `vj_ds41_verify_dense_v3.hsaco` is not probed or loaded. |
| `VJ_DS41_VERIFY_REG_TILE` | DS41 batched verify (`VEGAJET_DS41_VERIFY`) | Opt-in (`1`/`on`/`true`/`yes`, default off): replace per-token dense trunk GEMV launches (`wq_b`, `wo_b`, `wq_a`, `wkv`, fused dual Q8 pair, W4A8 umbrella roles) with the 2D register-tiled weight-once `vj_ds41_verify_dense_tile_m4` (M<=4, <=12 KiB LDS) / `_m6` (M=5..6, <16.1 KiB LDS) kernels; formats W4A4/Q8/W4A8 and the fused raw-fp32 prologue are supported. Unset or any other value: the per-token M=1 path stays byte-identical. |
| `VEGAJET_MTP_EXPERT_Q8` | Universal VM engine | Any value, including empty, gives the embedded MTP layers' routed experts the dense format (Q8_0, or Q4_DOT8 when `VEGAJET_DENSE_W4=1`) instead of the expert native format. Unset: native format. |
| `VEGAJET_MTP_K` | Universal VM engine | Fixes the MTP draft depth to this integer, clamped to `0..11`. Unset: the live acceptance governor starts at 3 and adapts. |
| `VEGAJET_NO_RMSNORM_ABSORB` | Universal VM engine | Any value, including empty, disables absorbing RMSNorm gammas into weights at upload. Unset: absorbed. |
| `VEGAJET_NO_ROUTER_BF16` | Universal VM engine | A nonzero integer stops the straight-line MoE verify path from taking the BF16 router form (unless `VEGAJET_ROUTER_F16` is set). Unset or `0`: BF16 router allowed. |
| `VEGAJET_PREFILL_W4A4` | Universal VM engine | Any value, including empty, allows the W4A4 LDS GEMM for prefill batches with M >= 32 and a column count divisible by 32 when the code object is present. Unset: not used. |
| `VEGAJET_REPLICATE_HEAD` | Universal VM engine | Any value, including empty, keeps `output.weight` replicated on every rank instead of row-sharding it at TP > 1. Unset: sharded when each rank's share is large enough. |
| `VEGAJET_REPLICATE_MIXER` | Universal VM engine | `1` forces the replicated token mixer (KV/GDN state and mixer weights on every rank) at TP > 1, even when the head/group geometry could be sharded. Otherwise replication is chosen only when the geometry cannot be sharded. |
| `VEGAJET_ROUTER_F16` | Universal VM engine | A nonzero integer makes the straight-line MoE verify path use the router weights as FP16 rather than the exact BF16 form; `1` is also what the X-Ray meta record reports. Unset or `0`: off. |
| `VEGAJET_ROUTER_Q8` | Universal VM engine (bailingmoe3 / Ling-3.2-Air M = 1 LingFfnPre) | `1` uploads the trunk FFN router `ffn_gate_inp.weight` as a VJ_Q8_DP4A image (int8 codes + FP16 block scales) and runs the Q8 router path in `vj_ling_ffn_pre_*` against the staged Q8_1 activation with v_dot4_i32_i8 (64 router WGs + the freed shared-expert WGs). Unset or any other value: the F32/BF16 router image and the original router geometry are unchanged. |
| `VEGAJET_SWEEP_PP` | `run --universal --sweep` | Positive integer N: after the sweep, run one prefill-only request of N copies of the word ` token` and print prompt tokens, prefill ms and tok/s. Unset or non-positive: skipped. |
| `VEGAJET_TREE_SPEC` | Universal VM engine | `1`: 3-node top-2 tree speculation (fan in one MTP call); `2`: 5-node depth-2 tree (three MTP calls); other values clamp to `0..2`; `0` or unset: off. Also needs the MTP, verify and snapshot prerequisites and is skipped when `VEGAJET_BATCH_VERIFY_OFF` or `VEGAJET_VERIFY_SUPER_OFF` is set. |
| `VEGAJET_VERIFY_SUPER_OFF` | Universal VM engine | Any value, including empty, disables the persistent verify super-kernel for M <= 12. Unset: used when the engine is eligible. |
| `VJ_LING_STRAIGHT` | Universal VM engine (bailingmoe3 / Ling-3.2-Air M = 1 token path) | `0` keeps the exact bytecode plan of the KDA / FFN dense-projection phases (the A/B reference for bit parity). Unset or any other value: enabled, one standalone dispatch per phase (`vj_ling_kda_pre_q8`, `vj_ling_kda_post_q8`, `vj_ling_ffn_pre_q8`, `vj_ling_ffn_post_q8`). |
| `VJ_LING_STRAIGHT_KDA` | Universal VM engine (with `VJ_LING_STRAIGHT` on) | `0` keeps the KDA pre-projection and attn_output phases in bytecode and fuses only the FFN phase. Unset or any other value: both KDA phases fused. |
| `VJ_LING_FUSE_KDA_FULL` | Universal VM engine (with both KDA phases of `VJ_LING_STRAIGHT` on, TP > 1) | `1` runs each KDA block (input projections, recurrence, attn_output, AllReduce, residual) as one dispatch, `vj_ling_kda_full_q8`, or `vj_ling_kda_full_w4` with `VEGAJET_DENSE_W4=1`: one launch less per KDA block than `VJ_LING_FUSE_KDA_POST=1`, which it implies. Unset or any other value: off. |
| `VJ_LING_STRAIGHT_FFN` | Universal VM engine (with `VJ_LING_STRAIGHT` on) | `0` keeps the FFN norm + router + shared-expert phase and the MoE FFN tail (SwiGLU, shared down, expert combine, AllReduce) in bytecode and fuses only the KDA phases. Unset or any other value: both FFN phases are fused too, so a routed-expert block spends no bytecode launch on its FFN at all. |
| `VJ_LING_STRAIGHT_HEAD` | Universal VM engine (bailingmoe3 plans, KFD backend) | `0` keeps the bytecode LM head launch (`ArResRmsQ8` output_norm, `GemvQ8Dp4a` output.weight, `ReduceArgmax`) and the host-side merge of the per-rank argmax. Unset or any other value: the launch keeps only its `ArResRmsQ8` prefix and `vj_vm_head_straight_b32` streams this rank's output.weight rows and reduces top-1 over BAR0 across the TP ranks (no logits written). It is wired only with `VEGAJET_FAST_DOT8=1`, whose bytecode GEMV order it reproduces bit for bit; otherwise the bytecode head stays. |
| `VJ_LING_FUSE_FFN_PRE_GU` | Universal VM engine (with `VJ_LING_STRAIGHT_FFN` and `VJ_LING_FUSE_ROUTER` on) | `1`: the routed experts' gate / up launch of every K-quant MoE block runs inside the FFN pre launch (`vj_ling_ffn_pre_gu_<gate><up>`, needs `vj_ling_ffn_pre_gu.hsaco`), one launch less per block, same bits. With `VEGAJET_DENSE_W4=1` the shared-expert gate / up planes decode as `VJ_Q4_DOT8` through the `vj_ling_ffn_pre_gu_w4_<gate><up>` twins in the same object. Unset or any other value: off. |
| `VJ_LING_STRAIGHT_DEBUG` | Universal VM engine (with `VJ_LING_STRAIGHT` on) | Any value, including empty, prints the rewritten plan launch by launch (kernel, layer, and every op with its io). Diagnostics only. |
| `VJ_LING_VERIFY_FUSED` | Universal VM engine (with `VEGAJET_LING_VERIFY=2..4`) | `0` runs the batched verify through the generic `vj_vm_*` batch kernels and the interpreter, routed experts once per token (the A/B reference). Unset or any other value: the M-token kernels of `vj_ling_verify_m.hsaco` where they are built, for Q8 and `VEGAJET_DENSE_W4=1` dense planes. With `VJ_LING_FUSE_DOWN=1` the routed down projection and the FFN tail stay one launch per MoE block. |
| `VJ_NO_MTP_FUSE` | Universal VM engine | Any value, including empty, disables fusing the MTP KV sync with the next draft step into one batched call. Unset: fused. |
| `VJ_NO_MTP_STRAIGHT` | Universal VM engine | Any value, including empty, disables the straight-line MTP kernels (M <= 12). Unset: used when ready. |
| `VJ_PARITY_TRACE` | Universal VM engine | `1` records launch outputs at one decode position (see `VJ_PARITY_INDEX`) for parity comparison, as `VJ_VM_TRACE` does. Diagnostics only. |
| `VJ_PARITY_INDEX` | Universal VM engine (with `VJ_PARITY_TRACE=1`) | Decoded-token index to trace, accepted when below 48 (default 0); the position is the last prompt token plus this index. |
| `VJ_PLAN_AUDIT_JSON` | Universal VM engine | Path. Writes the plan audit report there. When set and non-empty it also routes `vegajet plan` into the plan-audit path (as `--audit-json` does). If the path equals the model artifact, the engine prints `plan audit output must not be the model artifact` and writes no report. Empty or unset: no report. |
| `VJ_SPEC_PROF` | Universal VM engine | Any value, including empty, times the speculative cycle stages. Diagnostics only. |
| `VJ_SPEC_TRACE` | Universal VM engine | Any value, including empty, prints the first three verify cycles' MTP trace lines to stderr. Diagnostics only. |
| `VJ_VERIFY_PROF` | Universal VM engine | Any value, including empty, times speculative verify. Diagnostics only. |
| `VJ_VERIFY_SUBPROF` | Universal VM engine | Any value, including empty, enables the verify sub-stage profile (like `VJ_XRAY_JSON` for the profiling hooks). Diagnostics only. |
| `VJ_VM_BATCH_SYNC` | Universal VM engine | Any value, including empty: the first prefill chunk of 16+ rows (position 0) waits on every dispatch, so stalls name their dispatch. Slow; diagnostics only. |
| `VJ_VM_FORCE_FLUSH_L1` | Universal VM engine | Any value, including empty, forces an L1 flush between launches. Experiment only; the source records that it was not shown to fix anything and must not be a default. |
| `VJ_VM_NO_STRAIGHT` | Universal VM engine | Any value, including empty, disables the straight-line launch kernels (bytecode path instead). Unset: enabled. |
| `VJ_VM_NO_STRAIGHT_MOE` | Universal VM engine | Any value, including empty, disables the straight-line MoE FFN kernels at M=1. Unset: enabled. |
| `VJ_VM_NO_VERIFY_STRAIGHT` | Universal VM engine | Any value, including empty, disables the straight-line verify kernels. Unset: enabled when the code objects are present. |
| `VJ_VM_OP_PROFILE` | Universal VM engine | Any value, including empty, sets the per-op profile bit in the VM cache policy. Diagnostics only. |
| `VJ_VM_PROFILE` | Universal VM engine | Any value, including empty, prints per-step host/GPU timing for decode positions 0-2, 7 and 8 and a line per prefill chunk that starts at position 0 or has 16+ rows. Diagnostics only. |
| `VJ_VM_SUBPROF` | Universal VM engine | Any value, including empty, stamps per-stage times in the batched path and selects the `vj_vm_straight_prof` code object. Diagnostics only. |
| `VJ_VS_MASK` | Universal VM engine | Unsigned integer (base 0), bitmask of straight-line verify stages to use (default 15, all four: MoE, GDN, GQA, head). Diagnostics. |
| `VJ_XRAY_JSON` | Universal VM engine | Path. Writes the X-Ray byte-model and per-step records there as JSON lines; never read by execution. Used by `tools/vj_xray.py`. |
| `VJ_XRAY_SHAPES` | Universal VM engine (with `VJ_XRAY_JSON`) | Any value, including empty, samples launch shapes into the X-Ray records for the first 64 steps. |
| `VEGAJET_PREFILL_W4A8` | KFD loader (`core/kfd_runtime.cpp`) | `1` loads the standalone double-buffered W4A8 prefill GEMM (`vj_prefill_w4a8.hsaco`); default unset/`0` leaves the code object out. The Ornith dispatch site is oracle-frozen, so the loader gate is the non-frozen half of the lever. |
| `VEGAJET_PLE_PREGATHER` | Universal VM engine (PLE host step) | `1` gathers the PLE n-gram rows with the one-shot OpenMP gather for F32/F16/Q8_0 tables; default unset/`0` keeps the per-row decode. Any other format or a bad row falls back to the reference loop. |
| `VEGAJET_DUAL_SPLITK` | Prefill launch planner | `1` lets `plan_prefill_dual_splitk()` split K when `ceil(N_out / 64) < 240` (skinny hc_* / TP=3 projections); default unset/`0` keeps the plain 1-D grid. |
| `XDG_CACHE_HOME` | CPU pack-cache API, `doctor --fix` | Cache base; uses `vegajet/packs` below it. Otherwise uses the user cache directory derived from `HOME`. Explicit API directory takes priority over both variables. `doctor --fix` creates `vegajet/` below it. |
| `XDG_CONFIG_HOME` | `doctor --fix`, `vegajet setup` | Config base; `doctor --fix` writes `vegajet/vegajet.toml` and `systemd/user/vegajet.service` below it. Unset: `HOME/.config`. |
| `VEGAJET_HOST` | Shared configuration / server | Bind address; non-loopback still requires explicit CLI LAN opt-in. |
| `VEGAJET_PORT` | Shared configuration / server | Port 0..65535; overrides CLI and file. |
| `VEGAJET_API_KEY` | Shared configuration / server | Bearer key; empty disables auth; overrides CLI and file. |
| `VEGAJET_LOG_LEVEL` | Shared configuration | debug/info/warn/error/off; overrides CLI and file. |
| `VJ_SPEC` | Shared configuration / `serve` | Speculative draft source `off` / `suffix` / `auto` / `slimspec`; overrides `--spec` and the `spec` file key. |
| `VJ_AUTOCUT_P` | Ornith GPU engine | AutoCut routed-expert route mask percentage `0..90` (`0` or unset = off); masks lowest router-norm experts per layer before top-8 routing while preserving softmax renormalization over kept experts. |
| `VEGAJET_TRACE_DIR` | Ornith GPU engine | Output directory for default-off full-layer boundary trace dumps (`step_XXXX/` with pre/post mixer and MoE tensors plus `step_manifest.txt`); unset or empty disables tracing. |
| `VJ_ROLE` | Shared configuration / `serve` | Node role `both` / `prefill` / `decode`; overrides `--role` and the `role` file key. |
| `VEGAJET_PACK` | Ornith GPU engine | Optional `.vjpack` path: same as `--pack FILE` (the flag wins); unset or empty repacks every weight from the GGUF. |
| `VEGAJET_TP` | `plan` / `bench` / `run` auto defaults | Tensor-parallel degree when `--tp` is absent; overrides the card-count default. |
| `VEGAJET_HW_PROFILE` | `bench` / `run` / hardware profile loader | Path to a pinned hardware profile JSON; bypasses live bandwidth probing and fails closed on calibration/load errors. |
| `VEGAJET_DRM_ROOT` | universal executor VRAM fallback | Directory scanned instead of `/sys/class/drm` when no profile carries per-GPU VRAM: the smallest gfx906 `card*/device/mem_info_vram_total` minus 2 GiB becomes the per-GPU budget. Tests point it at a fake tree. |
| `VJ_SLIMSPEC_WEIGHTS` | `serve --spec slimspec` | SlimSpec head sidecar path; overrides the `spec_slimspec_weights` config key and loses to `--spec-slimspec`. |
| `VEGAJET_CORS_ORIGINS` | `serve` (web UI routes) | Comma-separated CORS origin allow-list (`https://host:port`), e.g. `https://ui.example:8443`. Overrides the `cors_origins` config key and loses to `--cors-origin`; unset everywhere means same-origin only, with no `Access-Control-Allow-Origin` header. |
| `VEGAJET_CATALOG_PATH` | `serve` (`/vj/v1/advisor`) | Optional path to a `VJ-214` model catalog JSON file (and optional `<path>.sha256` manifest); unset or unreadable falls back to the built-in reference catalog (`catalog_source: "builtin"`). |
| `VJ_SLIMSPEC_MODE` | `serve --spec slimspec` | Draft loop policy `slim` (default; one parallel pass), `slim_dspark` (parallel backbone + sequential tail) or `slim_dloop` (a second pass when the cycle cost model pays). Unknown values are a usage error. |
| `VEGAJET_CTX` | `plan` / `bench` / `run` auto defaults | Context tokens when `--ctx` is absent; overrides the planner tier. |
| `VEGAJET_BATCH` | `plan` / `bench` / `run` auto defaults | Prefill chunk when `--prefill-chunk` is absent. |
| `VEGAJET_KV` | `plan` / `bench` / `run` auto defaults | `f16`, `q8_0` or `q4_0`; overrides the KV dtype recommendation (advisory in this alpha). |
| `VEGAJET_SPEC` | `plan` / `bench` / `run` auto defaults | `off`, `suffix` or `auto`; overrides the measured-acceptance speculation choice. |
| `VEGAJET_LOGITS_DUMP` | CPU sampler | Optional debug per-position logprob dump file; unset disables it. |
| `VEGAJET_LOGITS_DUMP_TOPK` | CPU sampler | Debug dump top-k, clamped to 1..20; default 20. |
| `VEGAJET_LOGITS_DUMP_ID` | CPU sampler | Debug dump position label; default `pos`. |
| `VJ_ALLOW_SPILLS` | Code-object loader | `1` waives only nonzero scratch/spill counts, never malformed or missing metadata; default off. Never use for qualification. |
| `VJ_GPU_DEVICES` | CLI, KFD runtime | GPU selection, same syntax as `--gpu` (`--gpu` wins). |
| `VJ_SYSFS_ROOT` | `--gpu list`, GPU selection | Alternative root for the KFD topology scan (tests use a synthetic tree). |
| `VJ_IO_URING` | table prefetch | `0` forces the thread-pool `preadv` backend instead of io_uring. |
| `VJ_Q4REF_TRACE` | `vj_qwen4exp_ref` (Qwen4Exp CPU reference) | Path of a trace file: per named layer point (llama.cpp `cb()` names) the sum over all tokens plus the first/last three values per token, for comparison with `llama-eval-callback` via `tools/qwen4exp_trace_compare.py`. Unset (default) off. |
| `VJ_Q4_PROFILE` | `vj_qwen4exp_gpu` (Qwen4Exp gfx906 runner) | Any value: serialise every dispatch and print per-kernel call counts and wall time at exit (debug; slows the run). |
| `VJ_Q4_NANCHECK` | `vj_qwen4exp_gpu` | Any value: after every layer check the residual rows are finite; on the first non-finite value print the layer, position and per-buffer non-finite counts, then stop (debug). |
| `VJ_Q4_DIAG` | `vj_qwen4exp_gpu` | With `--check-ref`: print every step whose max \|GPU - CPU reference\| logit difference exceeds this value (debug). |
| `VJ_Q4_FUSED` | `vj_qwen4exp_gpu` | `1` enables the experimental fused VJ_Q8_DP4A GEMV (`vj_gemv_q8_fused`: in-LDS activation quantization, up to 4 matrices per dispatch). Bit-identical to the default path; slower on gfx906 decode today. |
| `VJ_Q4_GEMV_ITERS` | `vj_qwen4exp_gpu` | q8 GEMV lanes-per-row policy: pick the fewest lanes per row (64/32/16) that give each lane at least this many 16-byte weight loads (more memory-level parallelism). `0`/unset = legacy policy. |
| `VJ_Q4_TIMELINE` | `vj_qwen4exp_gpu` | `1`: GPU-clock stamp after every dispatch; prints per-kernel GPU time (incl. launch gap), host phase times and the calibrated stamp clock at exit (profiling; adds ~2 us per dispatch). |
| `VJ_Q4_HCFUSE` | `vj_qwen4exp_gpu` | `0` runs the hyper-connection mixer unfused (rms, quant, down GEMV, scale/SiLU, quant, up GEMV, mix-out: 7 dispatches) instead of the fused `vj_q4x_hc_rmsq` + `vj_q4x_hc_down` + `vj_q4x_hc_post` chain (A/B; outputs are bit-identical). |
| `VJ_Q4_POISON` | `vj_qwen4exp_gpu` | `nan`, `zero` or `one`: fill every VRAM allocation with that pattern before use (debug: detects reads of never-written memory; slow load). |
| `VJ_Q4_ARGMAX1` | `vj_qwen4exp_gpu` | `1` uses the old single-workgroup argmax instead of the two-stage one (A/B; both pick the lowest index on ties). |
| `VJ_HBM_PROBE_GIB` | `vj_qwen4exp_gpu --hbm-probe` | KFD arena per GPU for the HBM2 read probe in GiB (default 26; the full-span test reads arena - 1 GiB). |
| `VEGAJET_MILO` | SUB4 load / offline API | `0` (default) off; `1` fits rank-16 INT3 residual factors at load, only when SUB4 is on. Adds V*x and y+=U*tmp GPU launches for M=1..8 using original Q8 activations. Offline fit_milo also supports rank32 and FP16 storage. Lossy; potentially expensive load-time CPU fit. |
| `VEGAJET_SUB4_DOT8` | Ornith load / standalone dense dispatch | Unset (default) off; `q3` / `q2` decode source Q4_K to float via DecoderRegistry and pack VJ_Q3_DOT8 / VJ_Q2_DOT8, group64. M=1..8 uses non-FWHT Q8-to-Q4 activations. Forces the existing VEGAJET_ENABLE_SUPER=0 behavior and disables peer epilogue prepush. Loses persistent fusion; Q4 fallback remains for larger batches and fused consumers, so sidecars increase arena VRAM (reported per matrix). Load-time option: reload engine to change. |
| `VEGAJET_TCC_XOR` | Ornith load / standalone GEMV | `0` (default) off; `1` stores/reads physical block = logical block XOR (row & 15), on both weight and scale planes. Requires K multiple of512; Q4 K=512 keeps its original W16 kernel; other unsupported shapes use original layout. Standalone Q4 M=1 or SUB4 M=1..8; forces VEGAJET_ENABLE_SUPER=0 behavior. SUB4 metadata expands to one word/block32. Logical FP32 accumulation order unchanged; Q4 fallback copy retained for larger batches/fused consumers. Load-time option: reload engine to change. |
| `VEGAJET_BENCH_CONTEXT` | Warm Ornith `--bench-mode raw` | Decimal prompt token count; unset/`0` preserves the short prompt. Repeats the code prompt to exactly this length, prefills normally, then times decode only. Requires context + timed decode steps <= `max_ctx`; invalid counts fail before the raw measurement. Use `16384` or `32640` for 16K / near-32K with default tg128 and `max_ctx=32768`. Short golden parity remains unchanged; raw `vs_base` is scoped to context and generation length. Default off. |
| `VEGAJET_KV_QUANT` | Ornith GPU executor, Lever 4 | `q8_0` (default, existing layout/launches), `q4_0`, or `turbo3`. Compressed tiers append prepared FP32 KV directly, then grouped attention + LSE merge for all main-model rows. Disables persistent M=1/ring super paths; extra dispatches and slower prefill are expected. Unknown values (including `fp16`) fail. Process/cache lifetime selection; MTP draft stays Q8. |
| `VEGAJET_SPLIT_KV` | Ornith GPU executor, Lever 4 | `1` enables sealed Q8 Split-KV with one padded 16-slot tile per local KV group, including TP straddling. All main-model row counts are handled as M=1 launches. Lossless KV wire copy, lossy Q8 query quantization. Default off. Compressed KV takes priority if both toggles are set; incompatible with `VEGAJET_WIRE_ATTN`. |
| `VEGAJET_KV_CHRONOLOGICAL` | Ornith Lever 4 attention | `1` forces S=1 chronological processing in either opt-in path. Otherwise S=1 below 1920 tokens; above that grouped KVQ uses ceil(60/local KV heads), and sealed per-group launches use S=60, giving at least 240 launched waves per rank/partition. Default off. Does not remove quantization error. |
| `VEGAJET_SPEC_HOBBIT` | `1` enables `MoeOffload::fetch_spec` selection of an already staged lower-precision expert table for cold draft rows (rank > 0). Row 0, hot experts and top-1 use Full; absent low data falls back to Full, never Skip. Default off. Caller supplies low-format table and interprets returned precision using the selected table's `expert_bytes()`. In-place Ornith IQ2_S→DOT8 promotion retains one copy; resident Ornith currently prints a limitation and keeps its exact path. IQ2_S and DOT8 recodings in the TP=2 LRU are mathematically equivalent, not distinct precision levels. |
| `VEGAJET_OFFLOAD_L3_CPU` | `1` enables AVX2 (scalar fallback) expert miss GEMV in `ExpertExecutor` and experimental Ornith routed Down offload; default off. |
| `VEGAJET_OFFLOAD_L2_CUDA` | `1` enables the existing dlopen CUDA worker on NVIDIA device 0 for expert misses, with a fixed bounded matrix-session pool and CPU fallback when enabled; default off. |
| `VEGAJET_ENGRAM_IOURING` | `1` selects io_uring registered O_DIRECT table reads in `TableExecutor`; default off; preadv/buffered fallback when unavailable. Ornith has no Engram table and does not issue table reads. |
| `VEGAJET_BORROWED_KV` | `1` enables fixed-capacity expert hot-set ranking with decay and refresh every eight steps in `ExpertExecutor`; default off. The GPU hot callback and actual KV-space leases remain caller-owned; Ornith does not borrow its KV allocation. |
| `VEGAJET_ENABLE_SUPER` | Ornith GPU bench | Ornith M=1 super-kernels. On by default since `950c137`; `0` turns them off. At `b74f820` and earlier they were opt-in with `1`. |
| `VEGAJET_DECODE_FABRIC` | Ornith GPU engine | `1`: at engine init print read-only host fabric warnings (PCIe link below max or 2.5 GT/s, ACS ReqRedir on upstream bridges, Relaxed Ordering off, MaxPayload < 256, DPM clock latched <= 859 MHz under `high`, single NUMA node on a multi-die CPU). Checks needing root-only config space report `unknown`. |
| `VEGAJET_DISPATCH_CPUS` | Ornith GPU engine | Linux cpulist (for example `0-7,16-23`): pin the host dispatch thread to these CPUs at engine init (unprivileged `sched_setaffinity`). With `VEGAJET_DECODE_FABRIC=1` and no list, the thread is pinned to the NUMA node shared by all GPUs; on a single-node (UMA) host affinity is left unchanged. |
| `VEGAJET_GEMV_STAGGER` | Ornith GPU bench | `1` (opt-in, not bit-identical): standalone M=1 W32 GEMVs rotate each workgroup's starting 32-block tile (k_start = blockIdx*16 mod tiles) for TCC anti-camping. Super-kernel paths are unaffected. |
| `VEGAJET_HSACO_DIR` | KFD runtime | Code-object directory when `--hsaco-dir` is not given. |
| `VJ_ALLOW_GPU` | universal VM engine, `vj_sub4_parity` | Must be `1` before the universal engine's KFD backend or the sub4 parity harness opens `/dev/kfd`; unset, both refuse (ctest never sets it). |
| `VEGAJET_QUEUE_USERPTR` | KFD runtime | `1` (A/B only): AQL / SDMA queue rings, pointer pages and the kernarg ring as anonymous USERPTR memory instead of kernel-owned GTT BOs. The universal engine refuses to start with it set. |
| `VEGAJET_DISPATCH_LOG` | KFD runtime | Appends one line per kernel dispatch to this file. |
| `VEGAJET_VRAM_QUARANTINE` | KFD runtime | `<gpu>:<offset_mib>+<len_mib>[,...]` VRAM ranges the allocator never hands out. |
| `VEGAJET_TELEM_MS` | Ornith GPU bench | Telemetry sampling period in ms; `0` disables sampling. |
| `VEGAJET_MOE_LRU` | Ornith GPU bench | Requested maximum hot-expert slots per layer, capped at 21 and at both measured card budgets. Draft/MTP bytes already in arena use consume the 1.1 GiB reserve once; only its remainder stays free. The 2.70 GiB envelope remains a ceiling. Startup reports the actual grant, which may be lower or zero. |
| `VEGAJET_NO_AUTO_DOT8` | Ornith GPU bench | `1` disables automatic Gate+Up DOT8 promotion. |
| `VEGAJET_EVICT_ADAPT` | Ornith GPU bench | `1` enables the adaptive draft-length / eviction controller. |
| `VEGAJET_ROUTER_S240` | Ornith GPU bench | Select the 240-WG router front on the nonsuper path. |
| `VEGAJET_ROUTER_S240_SPLIT` | Ornith GPU bench | Deterministic Split-K factor, 1–8. |
| `VEGAJET_ROUTER_S240_XOR` | One-layer fixture | Repack router and/or Gate+Up planes with matching XOR masks (0–3); production shared planes stay natural. |
| `VEGAJET_EVICT_TRACE` | Ornith GPU bench | `1` enables verified-prefix and route provenance tracing. |
| `VEGAJET_EVICT_ROUTE_IDS` | Ornith GPU bench | `0` disables route-ID capture for overhead comparison. |
| `VEGAJET_V12_SPEC_GOV` | Ornith GPU bench | `1`: drive the draft depth from the measured per-M verify time (`t_ver[M]`) and the live accepted length. Default off (off = unchanged behaviour). |
| `VEGAJET_V12_BATCH_CATCHUP` | Ornith GPU bench | `1`: ingest consecutive MTP drafter prompt and catch-up rows in one M-row forward (`M <= 16`) across all TP ranks instead of per-token M=1 forwards. Default off. |
| `VEGAJET_SPEC_CASCADE` | speculative cascade router | `1`: route a draft cycle to the suffix-trie draft when it has enough confident tokens, else to the neural drafter (verification unchanged, lossless). `0` or unset: off. |
| `VEGAJET_SPEC_CASCADE_MIN` | speculative cascade router | Confident suffix tokens needed for a suffix-only draft, 1..64 (default 4; other values ignored). |
| `VEGAJET_SPEC_CASCADE_MAX` | speculative cascade router | Maximum suffix draft tokens in one cycle, 1..64. Default `verify_max - 1` (`5` with `VEGAJET_LING_VERIFY=6`); always clamped to the one-verify row budget. |
| `VEGAJET_SPEC_MIN_MATCH` | speculative cascade router | Minimum suffix match length for a suffix-only draft or a hybrid neural+suffix extension, 1..64 (default 4; other values ignored). |
| `VEGAJET_MTP_P_MIN` | Ling embedded MTP drafter | Adaptive neural K confidence floor in `(0, 1]` (0 disables). The straight LM-head kernels publish top-1/top-2 logits; `p = sigmoid(top1 - top2)` below the floor stops the blk.42 chain before that token, while a confident chain extends to `K=3` even when `VEGAJET_MTP_K=2` fixed the base. Default `0.75` while the cascade is enabled. |
| `VEGAJET_DSPARK_P_MIN` | DS41 DSpark drafter | Cumulative draft survival floor in `(0, 1]` (`0`/off disables). The DSpark confidence head (`vj_dspark_confidence_batch`) emits raw logits converted on the host to `p_i = sigmoid(conf_i)`; keep draft slots while `prod_{j<=i} p_j >= p_min`, truncating the tail to `K = K_min..5` (`M = K_min+1..6`). Default `0.20` when dynamic depth is active; legacy explicit values keep `K_min=1`. Also accepts `--dspark-p-min P` on `vegajet bench`/`run` (explicit `0` disables). |
| `VJ_DS41_DSPARK_DYN_DEPTH` | DS41 DSpark drafter | `1`: enable confidence-gated dynamic draft depth (`K_min..5`, `M=3..6`); default ON when `VJ_DS41_DSPARK=1`. `0` is a hard kill switch that disables confidence truncation even when a promoted `VEGAJET_DSPARK_P_MIN` default is present. Verification stays greedy and lossless. |
| `VJ_DS41_DSPARK_K_MIN` | DS41 DSpark drafter | Minimum draft slots kept by dynamic depth, `1..5` (default `2` with dynamic depth => `M >= 3`; legacy default `1`). Clamped to available slots/verify width. |
| `VEGAJET_MTP_SUFFIX_MIN4` | Ornith GPU bench | `1`: require up to four continuation tokens (bounded by MTP depth) before a suffix replaces the neural draft. Unset or any other value preserves the alpha threshold: one continuation token normally, up to four in `--zero-tax-catchup`. Default off; target verification is unchanged. |
| `VEGAJET_PREFILL_CODEX_FA2` | Ornith GPU bench | `1`: use the 53-VGPR Codex GQA FlashAttention-2 prefill kernel (`vj_prefill_gqa_fa2`) on `M >= 16` prefill batches (default off). |
| `VEGAJET_PREFILL_CODEX_GDN` | Ornith GPU bench | `1`: use the 128-WG Codex WY/Neumann GDN prefill pair (`vj_prefill_gdn_128wg` + `vj_prefill_gdn_128wg_normq`) on `M >= 16` prefill batches (default off). |
| `VEGAJET_PREFILL_C2` | Ornith GPU bench | C2 macro-batch prefill: `256` or `512` (dense + MoE macro batch M), optionally `:16` or `:32` (planned GDN sub-chunk C, default 32). Runtime GDN still consumes the whole macro batch; sub-chunk device dispatch and MTP/DFlash2 prefill scheduling are not integrated or qualified. Shapes whose scratch does not fit the rows allocated for `--prefill-chunk` keep the current path. Unset, `0` or `off`: current path (default). |
| `VEGAJET_AB_W64` | Ornith GPU bench | `1`: A/B wave64 GEMV variant. |
| `VEGAJET_AB_NO_SPLITKV` | Ornith GPU bench | `1`: A/B without split-KV attention. |
| `VEGAJET_AB_NO_FUSED_ATTN` | Ornith GPU bench | A/B control: `1` disables fused M=1 prep+flash on the nonsuper path. Default off. |
| `VEGAJET_WIRE_ATTN` | Ornith GPU engine | Opt-in normal decode/verify sealed attention. `1` selects Q8; `q4` selects lossy Q4. Unset or `0`: unchanged production path (including default-on super). Selecting wire attention disables super/fused/automatic split/spec-flash attention for that arm; M >= 16 prefill stays on FlashAttention-2. Q8 also quantizes Q: model parity is not established. |
| `VEGAJET_WIRE_ATTN_Q4` | Ornith GPU engine | `1` allows lossy Q4 wire format when wire attention is selected; default off. |
| `VEGAJET_WIRE_ATTN_STRICT` | Ornith GPU engine | `1` aborts on a requested decode/verify fallback, including unsupported batch widths. Default off. Only fully enqueued producer/partition/merge/epilogue sequences count as engaged, not fallbacks or device parity. |
| `VEGAJET_WIRE_ATTN_EXERCISE` | Ornith GPU engine | `1` relaxes the production short-context split floor for explicit diagnostic exercise. Default off. |
| `VEGAJET_WIRE_ATTN_MAX_SPLITS` | Ornith GPU engine | Split ceiling for selected wire attention, 2..64 (default 64). |
| `VEGAJET_TREEWY` | Ornith GPU engine | `1` opts into the sealed GDN tree-WY verifier with `--spec-gdn` for ring verification widths 5, 8 or 12 (context token included). Default off; unset, empty, `0`, `off`, `false` or `no` disables it. Requires both shards' verify/commit, existing norm/quant and independent GDN input-pack modules. Missing modules or unsupported cycles retain sequential verification; a selected-cycle enqueue/commit failure is fatal. CPU/ISA qualification is not device parity or speed acceptance. |
| `VEGAJET_TREEWY_FORCE_WIDTH` | Ornith GPU engine | Diagnostic only: 5, 8 or 12 pads/truncates the draft to width minus one with `--spec-gdn`. Default 0 (no override). Applies to both sequential and TreeWY arms, even with `VEGAJET_TREEWY=0`; omit for natural-use measurements. |
| `VEGAJET_TREEWY_FORCE_ACCEPT` | Ornith GPU engine | Diagnostic only with `--spec-gdn`: `natural` (default), `reject` (zero accepted drafts, context still committed), or `prefix:N` (at most N naturally accepted drafts). `full` is a compatibility alias for natural, never forced acceptance. Applies to both arms and never changes target predictions; omit for parity/timing. |
| `VEGAJET_TREEWY_VERBOSE` | Ornith GPU engine | `1` prints TreeWY configuration, cycle/fallback and acceptance-clamp diagnostics; default off. Final counters describe host dispatch, not verified device execution. |
| `VEGAJET_AB_F2_FRONT` | Ornith GPU bench | `1`: A/B fused front-end variant. |
| `VEGAJET_AB_B2_BACK` | Ornith GPU bench | `1`: A/B fused back-end variant. |
| `VEGAJET_DFLASH2_GPU0` | Ornith GPU bench | Run the DFlash2 drafter on GPU 0 instead of GPU 1. |
| `VEGAJET_DFLASH2_TAP_SHIFT` | Ornith GPU bench | Integer shift of the drafter's target-layer taps (diagnostic). |
| `VEGAJET_DFLASH2_NO_SEL` | Ornith GPU bench | Skip the DFlash2 selector walk (diagnostic). |
| `VEGAJET_DFLASH2_DEBUG` | Ornith GPU bench | Verbose DFlash2 draft / accept logging. |
| `VEGAJET_DFLASH2_BLOCK_MASK` | Ornith GPU bench | DFlash2 drafter block mask. `bidir` or unset: the shipped mask, a bidirectional block on every drafter layer. `zlab`: the reference's per-layer mask (causal block on the `sliding_attention` layers, bidirectional on the full-attention layer) as an opt-in short-context arm; `causal`: causal block on every layer (control). Both arms apply only while `s_pos + B <= attention.sliding_window` (the global window, never a per-layer ring) and refuse to start (`zlab`/`causal`) when the draft GGUF has no `dflash.attention.sliding_window_pattern`; any other value is refused. |
| `VEGAJET_DF_FULL_VOCAB` | Ornith GPU bench | DFlash2 LM head over the full vocabulary instead of the FR-Spec shortlist. |
| `VEGAJET_FR_SPEC_ROWS` | FR-Spec draft head | Draft-vocabulary rows: `32k`, `64k`, `<n>k` or a row count, rounded up to 256 rows per rank and clamped to the vocabulary. `0`, `off` or unset: full vocabulary. Not wired into a runner yet. |
| `VJ_DS41_DSPARK_HEAD_Q2` | DS41 DSpark draft head | Opt-in (`1`/`on`/`true`/`yes`, default off): at load time pack a separate zero-LUT `VJ_Q2_DOT8` (g=64, no FWHT) copy of this rank's full global head shard (~43,094 rows, ~68 MB/rank) for the DSpark draft head only (`vj_ds41_head_q2.hsaco`); the target verify head stays on its original lossless full-precision image. |
| `VJ_DS41_DSPARK_W4_MTP` | DS41 DSpark MTP layers | Opt-in (`1`/`on`/`true`/`yes`, default off): transcode the `mtp.0/1/2` verbatim FP8 `wq_a`, `wkv`, `wo_a` and `mtp.0.main_proj` to the two-plane `VJ_Q4_DOT8` image at upload time and drop the source FP8 buffers. Default off leaves Recipe D unchanged. |
| `VEGAJET_DSPARK_MAX_EXPERTS` | DS41 DSpark drafter | Default `3` (full top-3). Value `1..3` caps routed experts strictly inside the `mtp.0/1/2` draft stages: the trailing slot is emitted as `expert_id=-1` / `weight=0` and kept weights are renormalised to `route_scale`; backbone layers `0..39` are untouched. |
| `VJ_DS41_K7_ULTRA` | DS41 Q3/W4 k=7 decode | Experimental opt-in (`1`, default off). On eligible `VJ_DS41_K7_MOE=1` layers, selects the alternate fused Q8 gate/up and standalone down kernels from `vj_ds41_k7_ultra.hsaco`. Does not replace hybrid Q2 or fused FFN→attention boundary down kernels. |
| `VJ_DS41_K7_V3` | DS41 Q3/W4 k=7 decode | Experimental opt-in (`1`, default off; object not loaded). On eligible `VJ_DS41_K7_MOE=1` layers, selects the paired Q8-fused gate/up and slim-LDS FP16-wire BAR0 down from `vj_ds41_k7_v3.hsaco`. Takes precedence over `K7_ULTRA` on those layers, preserves `K7_HC_POST`, and leaves hybrid Q2 and fused FFN→attention boundary pairs unchanged. |
| `VJ_DS41_DSPARK_Q2_EXPERTS` | DS41 DSpark drafter | Opt-in (`1`/`on`/`true`/`yes`, default off): at upload time transcode the `mtp.0/1/2` routed experts (`w1/w2/w3`) from Recipe D `VJ_Q3_DOT8` to zero-LUT `VJ_Q2_DOT8` (group 64, no FWHT, freeing Q3 bytes) and dispatch the gated 38-VGPR `vj_ds41_k7_q2` path strictly for `mtp.0/1/2`; backbone layers `0..39` and the target verify head stay lossless. |
| `VJ_FAST_LOAD_THREADS` | CPU loader | For DS41 hybrid/DSpark Q3-to-Q2 expert transcodes, unset defaults to 8 workers, limited by hardware concurrency. An explicit count ≥4 overrides the default (up to 16 and no more than hardware concurrency); `off` or `0` runs the same transcode serially. The independent general fast-load policy is unchanged. |
| `VEGAJET_DSPARK_SHORTLIST` | DS41 DSpark draft head | Path to a balanced 32K draft-head shortlist (binary `DSPK` image or the FR-Spec v1 text table `ds41_fr_spec_32k.bin`). The 32,768 rows are striped across all 3 ranks (`10944/10944/10880`), never a Rank-0-only head; only the draft proposer uses it, while the full 3-GPU sharded LM head (`vj_ds41_head`) stays lossless on verify. Aliases: `VJ_DS41_DSPARK_SHORTLIST`, `VJ_DS41_SHORTLIST`. When MTP is armed (`VJ_DS41_DSPARK=1` / `VJ_DS41_DSPARK_FAST_DRAFT=1`) and the env is unset, auto-discovers a pack-relative `ds41_fr_spec_32k.bin` or the shared `lanes/s0f-frspec-ds41-table/ds41_fr_spec_32k.bin` table. Explicit `0`/`off` disables; Raw M=1 never consults it. |
| `VEGAJET_DF_SWEEP` | Ornith GPU bench | Sweep DFlash2 (k, p_min) settings after the bench. |
| `VEGAJET_VA_CLUSTER` | KFD runtime | `1`: map the always-read (HOT) tensors into the first arena chunks (default 5 x 512 MiB) for TLB locality. Off by default. |
| `VEGAJET_VA_HOT_MIB` | KFD runtime | HOT-tier size in MiB with `VEGAJET_VA_CLUSTER` (overrides the default 2560); `0` turns clustering off. |
| `VEGAJET_VOCAB_MUBUF` | Ornith GPU bench | `1`: M=1 greedy vocab argmax through the MUBUF kernel variant. Off by default. |
| `VEGAJET_HEAD_Q4` | Ornith GPU bench, serve | `1`: greedy argmax (all M, so speculative verify agrees with plain steps) through a Q4 copy of the LM head (lossy, full-vocab KL 0.011 vs Q8; raw decode ~+2.5 %, speculative throughput unchanged; ~+1 GiB/GPU). Off by default. |
| `VEGAJET_MEGA` | Ornith M=1 GPU decode | `1` enables the Wave 2 persistent Q3 megakernels at TP=3 (default off). Requires the normal super path, 240 WGs, 60+ CUs/rank, MoE local FF 384/320/320, Q3 GU and sub32 Down on every layer. Incompatible super experiments (`VEGAJET_DN_K4=1`, `VEGAJET_GU_PAIR=1`, forced AR tile tags), route capture, and other unsupported configurations retain the existing path. Three GDN+MoE layers and one GQA+MoE layer use two dispatches per four layers; final AR is folded into layer 47. Embedding, initial RMS and per-rank LM head stay separate: 100 → 27 dispatches/token with logits. Intended lossless; GPU token parity must be checked against the default path. Reserves 4 KiB barrier scratch and a disjoint diagnostic region (20 KiB total/rank). Local Top8 removes 48 full-grid barriers/token; lane-zero generation updates remove one WG barrier per grid handoff. The ordinary super stage replay is suppressed; use `VEGAJET_MEGA_PROFILE=1` for fused stage endpoints and unprofiled A/B for throughput. Warm-switchable. Measured in v0.1.1: raw 151.6 vs 174.4 tok/s (-13%), parity 129/129. |
| `VEGAJET_MEGA_PROFILE` | Ornith raw benchmark diagnostic | `1` with `VEGAJET_MEGA=1` enables critical-path `s_memrealtime` endpoints for one additional fused decode token after the throughput measurement (default `0`, off). Replays the same prompt and the first half of the generated tokens, then profiles the middle context position. Uses 97 disjoint 17-u64 records at scratch offset 4096, the `VEGAJET_SUPER_PROFILE=2` slot ordering, max over all 240 WGs per endpoint, and a separate final-AR record. Prints per-rank GDN/GQA/MoE buckets, record coverage and stage sum; timestamp/barrier/atomic overhead perturbs the diagnostic, which is excluded from tok/s. Ordinary super profiling now uses the same middle context position for comparisons. Unsupported mega configurations print a fallback notice. Warm-switchable; requires the rebuilt host binary and mega module. |
| `VEGAJET_SUPER_WGS` | Ornith GPU bench | Workgroups per M=1 super-kernel launch, 192..240 (default 240; other values ignored). |
| `VEGAJET_SPEC_GATE` | Ornith GPU bench | `0` disables the DFlash2/Hybrid acceptance gate (core/spec_gate.hpp), which runs exact raw single steps while speculation emits fewer tokens per ms than raw. On by default; lossless. |
| `VEGAJET_MOE_Q3_FAST` | Ornith GPU bench | `0` turns off the dedicated Q3 MoE super-kernel. On by default; it is used only at 240 workgroups on layers whose Gate+Up is in the VJ_Q3_IQ2S layout (`VEGAJET_GU_Q3`). |
| `VEGAJET_VERIFY_PROFILE` | Ornith GPU speculative verify | `1`: timestamp the first eligible ring verify for each M (2..16) with queue-boundary `kfd_stamp_clock_u64` on every rank; print stage ms and rank-0 per-layer expert union/pair counts. Default off. Disable between warm runs to re-arm; excluded from `--pp-stages`. Instrumentation adds dispatches and serializes overlapping stage boundaries; use unprofiled A/B for throughput. |
| `VEGAJET_VERIFY_FAST` | Ornith GPU TP=3 speculative verify | `1`: Q3 Gate+Up pairs consecutive routes to each expert, sharing weight loads between two rows with unchanged per-row arithmetic order. **Default on** since 2026-11-27 (W11: Hybrid tg128 378.4 -> 389.6, tg512 371.5 -> 383.0, 129/129); `0` disables. M=2..16 ring only; missing optional `vj_verify_moe.hsaco` or non-Q3 layers retain existing kernels. CPU oracle/gates only; GPU parity and performance pending. |
| `VEGAJET_VERIFY_N3` | Ornith standalone MoE front | `1`: allow N-agnostic F2 and s240 router/shared-GU kernels at TP=3 after checking all ranks. Default off. Existing F2/s240 selectors still required; these are M=1 standalone paths, so this does not change persistent M=1 or M>1 verify. Single-peer AR and fixed-512 Down guards remain. GPU parity pending. Measured in v0.1.1: MTP K=4 drops from 153 to 92 tok/s; Hybrid unchanged. |
| `VEGAJET_SUPER_PROFILE` | Ornith GPU bench | `1`: WG0 stage profile after the raw bench. `2`: select all four `_x` super-kernels even with feature bits clear; additionally print `[SUPER-PROFILE critical-path ...]`, using per-dispatch maximum stage-end `s_memrealtime` over WGs and WG0 start (diagnostic overhead included). Off by default. |
| `VEGAJET_TOP8_WG0` | Ornith M=1 GPU bench | `1`: experimental MoE `_x` kernels compute Top-8 only in WG0 and publish the existing 64-byte ids/weights slot through the existing router rendezvous (opaque entry bit 24). No extra grid barrier or LDS allocation. Default off; same arithmetic. Measured in v0.1.1: raw 172.4 vs 174.3 tok/s (-1.1%), parity 129/129. Compare critical-path `Rtr+ShGU` plus `Top8` and TOTAL: the router stamp moves before the fused rendezvous. Applies to the Q3 MoE super kernel (the decode default) in decode and SUPER_PROFILE; compiled out of the standard MoE `_x` kernel for the code-size cap; other paths unchanged. |
| `VEGAJET_GDN_VSHARD` | Ornith load-time | Unset/empty/`0`: existing BW-proportional GDN split. `a,b,c` (one count per TP rank) overrides V-head counts: positive multiples of model V/K, sum exactly V, no empty K shards. `auto` minimizes max(K-groups/rank bandwidth), retaining the existing split on ties. K groups, physical V-head maps, weight rows and recurrent states follow the same plan. Rejects splits exceeding the persistent Split-V grid. Needs an engine restart; FIFO `run` cannot repartition loaded weights. Boundaries change local projection/AR rounding; require 129/129 code and 32/32 parity. Default off. |
| `VEGAJET_RAW_TOKEN_REFERENCE` | Ornith warm raw bench | `save:PATH` writes the raw code token IDs (129 for tg128); `check:PATH` checks against that file across engine restarts. Missing/malformed references fail the variant, and token mismatches fail parity. Off when unset; otherwise replaces the process-local `vs_base` oracle, retaining the 32-token golden check. Save only from the baseline, then use check for all variants. |
| `VEGAJET_RAW_TG512` | Ornith GPU bench | `1`: also measure raw M=1 over 512 tokens after tg128. |
| `VEGAJET_TP3_EP` | Ornith GPU bench | `0` turns off the TP=3 speculative-verify (M = 2..16) epilogue prepush: the GDN / GQA out-projection GEMMs and the sub32 MoE Down then leave the FP16 peer push to the N-way AllReduce. On by default. |
| `VEGAJET_GU_STREAM` | Ornith GPU bench | `1`: Q3 MoE super-kernel Gate+Up uses MUBUF magnitude/sign/scale loads with uniform descriptors and immediate batch offsets (opaque bit 26 in `vj_ornith_super_x`). Keeps single-tile workgroups and the original FMA/reduction order; intended bit-identical output. Selects only the Q3 experimental kernel in decode and SUPER_PROFILE. Off by default. |
| `VEGAJET_GU_PAIR` | Ornith GPU bench | `1` (TP >= 3): the Q3 MoE super-kernel Gate+Up stage runs in pair mode (one workgroup computes both 16-row tiles of a 32-row quant block and quantizes from LDS: no `mid_f32` round trip, no `pair_cnt` atomic) using the `vj_ornith_super_x` kernels; bit-identical `mid_q8` / `mid_d`. Off by default. |
| `VEGAJET_DN_K4` | Ornith GPU bench | `1` (TP >= 3): the `_x` Q3 MoE Down stage (sub-32 layers) balances 3072 rows over 240 WGs (192 x 13 + 48 x 12), replacing the 8-slot prefetch experiment. A grid handoff preserves aligned 8-row FP16 prepush packets and tags; same slot order 0..7 and FMA chain, bit-identical output expected. Off by default. |
| `VEGAJET_AR_FUSED` | Ornith GPU bench | `1` (default off): TP >= 3, M=1 `_x` super-kernels use per-dword FP16 + 16-bit epoch wire readiness (opaque bit 25), final AR mode 4; doubles wire bytes, skips grid-counted flag/fences. Takes precedence over AR_TILE_PIPE and disables MEGA. Entire steps fall back to flags when epoch + 96 >= 65536 to prevent tag alias. Measured in v0.1.1: raw M=1 107.7 vs 174.3 tok/s (-38%), parity 129/129; stays off. |
| `VEGAJET_AR_TILE_PIPE` | Ornith GPU bench | `force` (TP >= 3, M=1 super-kernel path, A/B only): super-kernel epilogues post one ready tag per 16-byte FP16 packet and consumers wait per chunk instead of on the grid-counted peer flag; uses the `vj_ornith_super_x` kernels. Measured slower at M=1 (-5.9 %, 6 KiB payload, no producer skew), and the multi-row paths do not use super-kernels, so `1` is ignored (one-time note) and the flag path stays. |
| `VEGAJET_TRUST_HW_PROFILE` | Ornith GPU bench | `1`: on TP >= 3, skip the ~3 ms live HBM bandwidth probe and shard from the cached hardware profile (deterministic split). |
| `VEGAJET_BYTES_BREAKDOWN` | Ornith GPU bench | `1`: with the raw benchmark's HBM accounting, print the modelled bytes per token per GPU split by stage (GDN weights, GDN state, GQA weights, router, shared expert, routed Gate+Up, routed Down, LM head). Diagnostic only; no effect on execution. |
| `VEGAJET_MOE_PREFETCH` | Ornith M=1 GPU decode | Bitmask, default off. **Measured slower (W16): `1` 154 tok/s, `2` 138, `3` 132 vs 174 off; diagnostic only.** `1`: the `_x` Q3 MoE super kernel warms L2 with the Stage-1 router and shared Gate+Up weights while workgroup 0 waits for the incoming AllReduce. `2`: it also warms the first four experts' routed-Down weights before Stage 4. `3`: both. Same arithmetic (bit-exact); selects the `_x` Q3 kernel. With `VEGAJET_SUPER_PROFILE=2` the `_x` Q3 kernel also reports MoE sub-stage offsets (`MoE x-sub`). |
| `VEGAJET_PROFILE_DUMP` | Ornith M=1 GPU decode | Path. With `VEGAJET_SUPER_PROFILE=2`, also stamps every workgroup's stage end and workgroup 0's AllReduce wait window (`_x` kernels, critical mode only) and writes them as a binary file (`VJPD` header, per GPU: stage stamps, critical ends, per-workgroup ends, AR wait windows; then 48 layer-type bytes). Enlarges the super scratch by 3.3 MB per GPU. Parse with `scripts/w16_telemetry.py`. |
| `VEGAJET_VERIFY_GEMM_X` | Ornith M>1 verify | Default `1`: the dense M=9..12 Q4A8 verify GEMM uses `ornith_gemm_q4a8_m12_x_kernel`. One 1024-thread workgroup per CU stages the whole activation in LDS once and walks 32-row chunks; bit-identical to the 8-row kernels. Applies when `cols % 32 == 0` and `cols <= 4096`. **Default on** since W18 (Hybrid 390 -> 417 tok/s tg128, 384 -> 411 tg512, 129/129); `0` restores the 8-row kernel. `2` also routes M<=8 (investigation only: W19 showed it is NOT bit-identical for MTP prose, 21/129 -> 19/129). |
| `VEGAJET_SUPER_X` | Ornith M=1 GPU decode | Default `1` (since W21: raw 174.0 -> 175.6 tok/s mean, 129/129): the four M=1 super-kernels come from the lean module `vj_ornith_super_l` (same source as `_x`, every experimental bit compiled out). That module adds the TP=3 AllReduce fast path: both peers' fp16 packets are loaded together, and the RMS weights are L2-touched during the flag spin. It also replaces the post-AllReduce grid barrier with a WG0 broadcast flag. Bit-exact. `0` restores the pristine `vj_ornith_super` kernels. Ignored when an `_x` feature (AR_FUSED, AR_TILE_PIPE=force, DN_K4, GU_PAIR, GU_STREAM, TOP8_WG0, MOE_PREFETCH, SUPER_PROFILE=2) is on. |
| `VEGAJET_GDN_VERIFY` | Ornith GPU engine | Load-time GDN speculative-verify mode: `lumotree` = single-write Split-V verify with recompute-on-reject (same as `--spec-gdn`; **default** since 2026-11-27 unless `VEGAJET_GPU_BATCH>=2` is set at load: Hybrid +3.3 %, lossless, ~783 MiB/GPU less state), `treewy` = that plus the sealed tree-WY verifier (`VEGAJET_TREEWY=1`, TP=2 only), `ring` = per-token ring states (opt-out; required for independent batch rows). |
| `VEGAJET_SPEC_CASCADE` | Ornith GPU engine | `1`/`0` forces the zero-tax suffix cascade on/off (same as `--zero-tax-catchup` / `--no-zero-tax-catchup`): the neural drafter is skipped while the CPU suffix trie returns at least `VEGAJET_SPEC_MIN_MATCH` confident tokens (up to `VEGAJET_SPEC_CASCADE_MAX`, default verify_max-1 = 5 at `VEGAJET_LING_VERIFY=6`). When the neural drafter does run, a matching tail appends up to `verify_max-1-K` free suffix tokens into the same verify batch; verification is unchanged and lossless. |
| `VEGAJET_SPEC_EVICT` | Ornith GPU engine | `1` turns on lossless EVICT expert-union adaptation for DFlash2 drafting (sets `VEGAJET_EVICT_ADAPT=1` unless already set). |
| `VEGAJET_SPEC_ACCEPTMOE` | Ornith GPU engine | `1` (opt-in, lossy): speculative verify uses historical union-biased routing. Default off. Eligible ring-super batches (M=2..8) retain exact routing in both modes, as before agent F; only standalone verify batches use AcceptMoE. Prefill and independent batch rows are unchanged. |
| `VEGAJET_ACCEPTMOE_MODE` | Ornith GPU engine | `plain` (default) or `commit` (explicit experiment). Plain uses the pre-F kernel and ignores acceptance/recency controls. Commit enables commitment weighting and cold-expert pruning on standalone verify batches. `ACCEPTANCE=1` plus `COLD_PENALTY=1` or `LRU_WINDOW=0` dispatches the identical plain kernel. Re-read every warm step; unknown values fall back to plain. |
| `VEGAJET_ACCEPTMOE_LEGACY_PREFILL` | Ornith GPU engine | `1` (default off): plain or plain-equivalent commit also biases prompt prefill, reproducing the pre-F scope. Diagnostic only: the benchmark raw reference then shares lossy prompt state, so its parity counter is not parity against AcceptMoE-off decoding. Independent batch rows remain exact. |
| `VEGAJET_ACCEPTMOE_KEEP` | Ornith GPU engine | Own top experts kept per draft token, 1..8 (default 2). |
| `VEGAJET_ACCEPTMOE_PENALTY` | Ornith GPU engine | Nonunion multiplier, 0..1 (default 0.25). In commit mode position m uses `1 - acceptance^m * (1 - penalty)`. Ranking bias never becomes an output weight. |
| `VEGAJET_ACCEPTMOE_ACCEPTANCE` | Ornith GPU engine | Commit mode only: conditional acceptance estimate, 0..1 (default 0.75); position m has commitment `acceptance^m`. One restores plain union preference. Zero disables union preference but does not disable cold bias. This is a model parameter, not measured acceptance. |
| `VEGAJET_ACCEPTMOE_COLD_PENALTY` | Ornith GPU engine | Commit mode only: cold-expert multiplier on unprotected ranks, 0..1 (default 0.5); one disables pruning. Own top-KEEP and row 0 are protected. |
| `VEGAJET_ACCEPTMOE_LRU_WINDOW` | Ornith GPU engine | Commit mode only: recency horizon in verify cycles (default 8); zero disables pruning. Frozen per-layer/per-rank metadata resets per request and records the entire proposed union, including rejected drafts. Never-seen experts start cold. No HBM eviction or weight deletion. |
| `VEGAJET_GPU_BATCH` | Ornith bench and serve | `1..8`, unset/`1` keeps single-slot serving. `2..8` enables the request scheduler and fixed physical slots, one batched decode call over active rows (including singleton tails), greedy streaming, per-sequence context `--ctx/8`. Prompt chunks use scratch recurrent state and copy back into the physical slot; KV pointers rebase to that sequence segment. Serve selects the full state arena (`VEGAJET_RAW_ONLY=0`). Bench reports aggregate throughput and raw greedy parity; incompatible with `--spec-gdn` and raw-only allocation. |
| `VEGAJET_OFFLOAD_EXPERT_FRAC` | Ornith load | Fraction `0..1`, default `0` preserves all-resident allocation. Experimental TP=3 sub32 routed **Down slices only**: lowest-frequency experts (startup frequencies tie, id order) remain on host, compact resident Down weights plus one zero expert, misses execute via L2 CUDA or L3 CPU and merge before TP reduction. Gate/Up remains resident. Requires one execution tier enabled. Load-time setting: restart to change; not a warm-run mutation. Floating-point reduction differs; tolerance parity, not bit-exact. |
| `VEGAJET_RAW_ONLY` | Ornith GPU bench | `1`: raw M=1 only; skips the MTP head and uses the smaller raw-only VRAM budget for DOT8 promotion. |
| `VEGAJET_GU_DOT8_LAYERS` | Ornith GPU bench | Number of Gate+Up layers to promote to DOT8 (overrides the automatic choice; `0` = automatic). |
| `VEGAJET_GU_Q3` | Ornith GPU bench | `1` (any value > 0): routed Gate+Up as 3-bit VJ_Q3_IQ2S in place on all 48 layers (~+1.5 % raw). **Lossy** in practice: decode-trace max KL 3.5 vs the IQ2_S path, code parity 15/129. Off by default, including `serve`. |
| `VEGAJET_BACKEND` | bench, run | Exported by the CLI with the `--backend` it resolved; not read from the environment, so `VEGAJET_BACKEND=vulkan` selects nothing (only the flag does). |
| `HOME` | doctor, roofline profile | Location of `~/.config/vegajet/hw_profile.json` (unset: a file under `/tmp`). |
| `VJ_VM_WGS` | `vegajet run --universal` / `vegajet serve --universal` | Diagnostics: persistent workgroups per universal VM launch, `1..240`, default `240`; lower values shrink the grid to expose a per-workgroup imbalance, and output must stay bit-identical. Values outside the range are ignored. |
| `VJ_VM_DUMP` | `vegajet run --universal` / `vegajet serve --universal` | Diagnostics: directory that receives `rankN.txt` for every rank — each arena slab and chunk, the per-rank buffers, every weight (image, scale), and every op of the token program with its pointers. Written once, after the program and kernargs are uploaded. |
| `VJ_TOPK_DUMP` | `vegajet run --universal` / `vegajet serve --universal` | Diagnostics: any value prints rank 0's five largest logits (token id and value) for every decoded step to stderr, for margin comparison with llama.cpp. Costs one logits download per step. |
| `VJ_VM_SYNC` | `vegajet run --universal` / `vegajet serve --universal` | Diagnostics: submit one launch at a time on every rank and wait for it, so a stalled or failing launch is reported with its kernel name, layer and rank. Much slower than the default whole-token submit; never enable it for throughput numbers. |
| `VJ_VM_TRACE` | `vegajet run --universal` / `vegajet serve --universal` (with `VJ_VM_SYNC=1`) | Diagnostics: after every launch, append to the named file one line per value that launch hands to a later launch (rank 0): position, launch, kernel, layer, value name, count, sum, sum of absolute values, first element. Used to compare the engine layer by layer with a reference trace such as `llama-eval-callback`. Slow; diagnostics only. |
| `VJ_ATTACH_PROFILE` | `vegajet run --universal` / `vegajet serve --universal` | Diagnostics: at attach, print per rank the time spent building device images, reordering rows and staging uploads (with the four slowest tensors), and the total weight time with the share spent waiting for the disk. Weights are read tensor by tensor, once for all ranks, with the next tensor's read overlapping the current one's repack and upload. |

## Exit codes

| Code | Meaning |
| :--- | :--- |
| 0 | Success (`--help`, `--version`, `--gpu list`, a plan that fits, a passing check, a clean server shutdown). |
| 1 | No subcommand given; model / tokenizer unreadable; plan does not fit; a doctor check, validation or soak pattern check failed. |
| 2 | Usage error: unknown subcommand or option, bad value, invalid GPU selection, `--tp` mismatch. |
| 3 | GPU backend or engine unavailable (CPU-only build, no engine for the architecture, an unavailable `--backend`), runtime / execution failure, server bind failure. |

Ornith warm `run ... --bench-mode raw --n-predict N` extends the raw timing run
when N > 128 (including N=4096 for long-context KV tests). The ordinary raw run
remains 128 timed tokens. The spec benchmark retains its fixed verify fixtures.
Lever 4 buffers and kernels are reserved at interactive/sweep initialization;
KV format changes apply only between variants, whose caches are reset and prefilled.

### Lever 5 speculative cycle measurements

`--bench-mode spec` emits `[spec_cycle_ms verifier=... source=suffix|mtp|dflash2]`
with mean draft / verify / catch-up / recompute-on-reject / total milliseconds per
speculative cycle. Timings surround completed device submissions; rejection state
reconstruction is charged only to recompute, not catch-up. MTP deferred ingestion
is catch-up. Raw governor fallback cycles are excluded. The label is the effective
verifier: a TreeWY fallback is reported as lumotree. Verifier state layout and
TreeWY backend are selected at engine load time; restart with
`VEGAJET_GDN_VERIFY=ring|lumotree|treewy` to compare layouts. Warm attempts to change
an incompatible layout fail explicitly. TreeWY currently supports TP=2, so TP=3
cannot provide a TreeWY measurement. No default verifier change is made here.

AcceptMoE is lossy opt-in even though the committed context row is exact. After
zero drafts are accepted, the correction is from exact row 0. After a nonzero
accepted prefix, correction logits and cached state may depend on lossy draft
rows; row-0 exactness alone does not guarantee lossless greedy generation. Use
unbiased settings (`KEEP=8`, or `PENALTY=1 COLD_PENALTY=1`) for exact
standalone routing. These differ from **plain-equivalent** commitment settings
(`MODE=commit ACCEPTANCE=1 COLD_PENALTY=1`), which reproduce the historical lossy
plain policy and dispatch. Plain restores the historical verify path. Historical full-run reproduction
also requires `LEGACY_PREFILL=1`: pre-F routing unintentionally biased prompt
prefill, including the benchmark's own raw reference. Its 129/129 counter therefore
does not prove parity against AcceptMoE-off decoding. Neither mode guarantees
parity for arbitrary prompts or standalone verify widths. The pre-F K=4 result included exact ring batches: it is not evidence
that weighted routing improves MTP acceptance.
HOBBIT fetch selection similarly requires exact target re-verification if its low
format is used in a target verifier. Its policy does not itself provide that replay.

L4 M=1 decode (`VEGAJET_KV_QUANT=q4_0|turbo3` or `VEGAJET_SPLIT_KV=1`) selects the optional `vj_ornith_gqa_kvq.hsaco` module on every rank, retaining baseline GDN/MoE super-kernels. Absent module or forced AR tile tags keeps the standalone fallback. Compressed prefill/verify uses native KVQ; the M=1 copy uses FP32 queries and native Q8/Q4/Turbo3 cache, without padded wire queries. All L4 toggles remain default off. `VEGAJET_KV_CHRONOLOGICAL=1` uses one chronological flash chunk. Compressed attention is lossy; changed query quantization and floating association can change tokens.
