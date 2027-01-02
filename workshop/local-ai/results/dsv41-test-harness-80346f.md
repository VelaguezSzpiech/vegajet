# strata-dsv41 test harness and llama.cpp reference — session 80346f, 2026-11-12/13

Status: **prep only. No GPU work was done.** No model was loaded and no GPU kernel was launched. The only live
checks were refusals and reads: sysfs, `flock`, `ldd`/`--help` inside containers with no `/dev/kfd`. Every number
below was measured on this box or is labelled otherwise.

## 1. Commits and builds

| Item | Value | Evidence |
|---|---|---|
| llama.cpp reference tree | `~/src/llama.cpp-ds41` @ `0a66ac7189a6f25f3c4760bf1bec620ed537f4bb` (2026-11-12, `b12330-21-g0a66ac718`) | `git log -1`, `git describe --tags` |
| deepseek41 support | `74bca3950` "model: DSV4.1 flash (#31086)", 2026-10-25; arch string `src/llama-arch.cpp:92` `{ LLM_ARCH_DEEPSEEK41, "deepseek41" }`; loader `src/llama-model.cpp:215,3207`; fixes since: `0f663d247` (#31292), `838093f19` (#31300) | `git log --oneline \| grep -i dsv4` |
| Model needs | ISTA README: llama.cpp **b11870** or newer (`README.md` "llama.cpp" section); shard 1 `general.architecture = deepseek41`, `expert_count 192`, `tokenizer.ggml.pre joyai-llm` (`src/llama-vocab.cpp:2725` knows it) | gguf-py read of shard 1 |
| CPU build `build-cpu` (**OK**) | GCC 13.3, `-DGGML_NATIVE=ON`, `-j 2`, run in a `systemd-run --user --scope -p MemoryMax=4G` scope | `run/dsv41-llama-ref-80346f/build-cpu.sh`, `build-cpu.log` (see §1a) |
| HIP build `build-hip` (**OK**) | inside `strata-gfx906-builder:latest` (ROCm 7.2.1), `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906`, **`-j 2`, `--memory=6g --cpus=3`** | `run/dsv41-llama-ref-80346f/build.sh`, `build.log` (see §1a) |
| strata-dsv41 (built by the parent session, not here) | `~/src/strata-dsv41-gfx906` @ `2c3cbc98`; `build-dsv41/strata-dsv41` sha256 `f2afb307…1554`; tests built: `ds4_gguf_test` `eaf8fff8…`, `ds4_iq_test` `30c3a4e2…`, `ds4_route_guard_test` `aabdddcd…`; **`ds4_dq_test` is not built** | `sha256sum`, `ls build-dsv41` |

Why `-j 2` and memory caps rather than `-j 4`: at start `MemAvailable` was 2.7 GiB; a peer's
`strata --serve` held 43 GB RSS (`ps aux --sort=-rss`). An uncapped OOM would have hit that process first.

### 1a. Build outcome — both builds OK (2026-11-12 23:10Z)

`run/dsv41-llama-ref-80346f/build.log` records `hip_exit=0 2026-11-12T23:10:33Z` and `cpu_exit=0 2026-11-12T23:10:36Z`.
Separately, `build-cpu.log` finished with `cpu_exit=0` at 23:04:34Z. Built targets: `llama-cli`, `llama-server`,
`llama-completion`, `llama-eval-callback`, `llama-tokenize`, `llama-perplexity`.

| Check (no GPU device attached) | Result |
|---|---|
| `llama-server --version` (both builds) | `0.9.0-dev (build 12351, commit 0a66ac718)` |
| The literal `deepseek41` in `libllama.so` (`strings \| grep -cx`) | 1 in HIP, 1 in CPU |
| HIP code objects (`strings libggml-hip.so`) | `amdgcn-amd-amdhsa--gfx906` only; CMakeCache `GGML_HIP=ON`, `GPU_TARGETS=gfx906` |
| `ldd` in `strata-gfx906-builder` | 0 not found (hipBLAS/rocBLAS 7.2.1, which **has no gfx906 rocBLAS files**) |
| `ldd` in `xxdoman/llama-mi50-rocm7.2:v5` with `LD_LIBRARY_PATH=/b/bin:/opt/rocm/lib` | 0 not found. Without `/opt/rocm/lib` it fails with `libhipblas.so.3: cannot open`; `dsv41_run.sh` ref-hip now sets that path |
| sha256 | HIP `llama-server` `341eccc7…`, `libggml-hip.so` `4bbeefed…`; CPU `llama-server` `7fad2d4b…` |
| Server flags used by `ref` mode (`llama-server --help`) | `--cache-reuse`, `--no-cache-prompt`, `--cache-ram`, `--no-warmup`, `-np`, `--n-cpu-moe` all exist |

Note: `--cache-ram 0` is documented as "0 for decision…" (truncated help line). It is set only so that no prompt
cache is kept, alongside `--no-cache-prompt` and the client's `cache_prompt:false`.

## 2. Runtime image (UNVERIFIED on a GPU)

- `strata-gfx906-builder:latest` has **no** gfx906 rocBLAS files. `ls /opt/rocm/lib/rocblas/library | grep -c gfx906`
  printed `0`, and so did hipBLASLt.
- `xxdoman/llama-mi50-rocm7.2:v5` (ROCm 7.2.0, `libamdhip64.so.7.2.70200`) has **156** gfx906 rocBLAS files.
- The `xxdoman/strata-mi50` image cited in `results/ornith-strata-build-notes.md:41` is no longer on the box
  (`docker images`).
- `ldd strata-dsv41` resolves every ROCm library in both images, with no `not found`. `strata-dsv41 --help` prints its
  usage in both. Both checks ran with no device attached.
- `dsv41_run.sh` therefore defaults to `IMAGE=xxdoman/llama-mi50-rocm7.2:v5`.
  - **UNVERIFIED:** whether a binary built against 7.2.1 headers runs correctly on the 7.2.0 runtime.
  - **UNVERIFIED:** whether those Tensile assets cover the GEMM shapes dsv41 uses.
  - If hipBLAS fails, the fallback is to copy the image's `/opt/rocm/lib/rocblas/library` to the host and mount it
    over `/opt/rocm-7.2.1/lib/rocblas/library` in the builder image.

## 3. Prompts — `scripts/dsv41_prompts.py` (done, CPU only)

Output is in `run/dsv41-prompts-80346f/`. Each prompt has `<name>.json`, `<name>.ids` and `<name>.txt`, and the
directory has a `MANIFEST.json`. The ids were made in chat mode (`<｜Assistant｜></think>`).

| Prompt | Tokens | ids_sha256 | Content |
|---|---|---|---|
| c1 | 67 | `2b56d0d5d773b94fbc03ef652f5d11af251a5844d9c8f4947a1f992044e41fec` | Python `merge_intervals` task |
| c4k | 3,945 (≤ 4096−128) | `176c04e9c78867ec6da21be5264b13b88972bd6fd4be3269b7d5410bd34f3775` | `src/llama-adapter.cpp` (first 373 lines) + question |
| c64k | 65,008 (≤ 65536−512) | `c6b7578e5f5b2666b6ea46c9df3dd37f325bed51d51543a6c8bbea3851e0fb87` | 30 unique `ggml/src/ggml-cuda/*.cu(h)` files (disjoint from c4k) + question |

How the ids were made:
- **Template.** The GGUF's `tokenizer.chat_template` (sha256 `4d61d22c…`), checked byte-equal to `chat_template.jinja`.
- **Tokenizer.** DeepSeek's `tokenizer.json`, fetched from `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `08c8657f…`
  into `run/dsv41-tokenizer-80346f/`.
  - It was verified against the Hub's git blob oid (sha1 match `True`); its sha256 is `c90dfa01…`.
  - Deviation from S5: this is a 6 MB non-LFS file with no published sha256, so it was fetched with `curl` plus the
    blob-oid check instead of `fetch_hf_verified.sh`.
- **Checks.**
  - The GGUF vocabulary equals `tokenizer.json` id for id: 129,280 / 129,280, 0 differing.
  - All three prompts tokenize **identically with llama.cpp's `llama-tokenize`**: output `llama.cpp match True`.
    That check runs on a vocab-only GGUF built from shard 1 with `split.*` removed, so shards 2–6 were never
    opened.
  - Only shard 1 (`.ok`, sha256 `108e63d2…`, equal to strata's own pin `data/dsv41/coder-set.json`) was read.

Re-check after shards 2–5 got `.ok`: a fresh run into a scratch directory reproduced all three ids_sha256 values,
with `llama.cpp match True` each time.

Usage:
- `python3 scripts/dsv41_prompts.py --require-llama-check` rebuilds the prompts deterministically (same sha256 on
  re-run).
- `scripts/dsv41_prompts.py --decode FILE` prints the text for an ids file or an engine json.

## 4. Gate — `scripts/dsv41_compare.py`

Subcommands:
- `llama-fetch`: calls `/completion` with prompt ids and `temperature 0`, `n_probs 20`, `post_sampling_probs false`
  (softmax of the raw logits; `tools/server/README.md:594`, `server-context.cpp:2069`). It also sends
  `cache_prompt false` (`dsv41_compare.py:84`).
- `strata-ids`: writes prompt plus reference tokens for teacher forcing.
- `strata-dump`: reads `--dump-logits` float32 rows. With a dump file, each 16-token window writes T×vocab
  (`ds4_main.cpp:2707-2722`, `ds4_model.cu:15870-15883`).
- `strata-greedy`.
- `gate`.

**Gate:** PASS if either (A) or (B) holds.
- **(A)** Free-running greedy tokens are identical to llama.cpp's for **≥ 64** tokens, or both stop at EOS inside
  the identical prefix.
- **(B)** Over **≥ 64** teacher-forced positions, top-1 agreement is **≥ 0.95** and mean KL(ref‖cand) is **< 0.05**
  nats, with no non-finite logits row.

Exit codes: 0 pass, 1 fail, 2 unusable (`dsv41_compare.py:191-252`).

KL is computed over the reference's top-20 plus one "rest" bucket, so it is a **lower bound** on the true KL
(`kl_is_lower_bound`). The report also gives:
- the first divergence in both modes;
- whether the reference was a near-tie there (top1−top2 < 0.05 nats);
- the p95 and maximum KL, and the 5 worst positions.

Self-test on synthetic logits (scratchpad), all four outcomes as expected:

| Case | Result | Exit |
|---|---|---|
| Identical logits | PASS, top1 1.0, KL 5e-15 | 0 |
| Noisy logits | FAIL, top1 0.9125, KL 0.025 | 1 |
| Noisy logits with 70 identical greedy tokens | PASS via (A) | 0 |
| 70 identical tokens with `--min-identical 71` | — | 1 |

## 5. Launcher — `scripts/dsv41_run.sh`

Modes: `pack | unit-tests | smoke | logits | serve | bench | ref`. Header usage is at lines 2–30.

Before any GPU mode, unless `DRY_RUN=1`, it checks the following in order (lines 77-123):
1. It refuses if `run/NO-GPU-STOP` or `run/TRIPPED` exists.
2. It refuses unless the `STATUS.md` MI50 row names `80346f`. `FORCE_OWNER_OK=1` overrides this, and only on the
   user's word.
3. It refuses unless `mi50-guard` is active with a heartbeat under 120 s.
4. It checks the cap: it refuses above 150 W and warns above 100 W.
5. It requires exactly 2 MI50s.
6. It takes **`flock run/gpu.lock`** (`LOCK_WAIT`, default 0).
7. It waits until **both cards' `mem_info_vram_used` are below 1 GiB** (`VRAM_WAIT`, default 600 s).

Containers:
- They get `/dev/kfd` and `/dev/dri`, render/video groups, and `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES=$GPUS`.
- The binary and model directory are mounted read-only, with `--profile-readonly` (or `--expert-profile none`), so
  the model directory is never written.

Recording:
- smoke, logits, unit-tests and bench are each wrapped in `bench_record.py run`, with model, engine, image and
  context recorded, plus the prompt json as `--config`.
- bench needs `BASELINE=` or `UNGATED=1`, and runs `REPEATS` (default 3) cold processes with `DS4_TOKLOG=1` and
  `DS4_FEEDLOG=1`.
- logits refuses c64k, because a full-row dump would be about 33 GB.

Verified without the GPU:
- `bash -n` and `py_compile` pass on all three scripts.
- DRY_RUN prints every mode's command.
- A real `smoke` gave `REFUSED: STATUS.md MI50 row does not name session 80346f` (the Desktop session owns the cards).
- A real `FORCE_OWNER_OK=1 VRAM_WAIT=1 unit-tests` warned about the 150 W caps, then gave `REFUSED: run/gpu.lock held by another process`. A peer holds the lock right now.
- The VRAM-wait function, run alone, gave `<pci-45> VRAM used 25958 MiB … REFUSED: VRAM not free after 1s`.
- No container was started (`docker ps`).

## 6. Test order for the night (each step gates the next)

0. **Take the GPU (W3).** The `STATUS.md` MI50 row must name 80346f; the Desktop session currently holds both cards
   and `run/gpu.lock`. Run `python3 scripts/golden_check.py`.
1. **Unit tests.** `scripts/dsv41_run.sh unit-tests` runs `ds4_gguf_test`, `ds4_iq_test` and
   `ds4_route_guard_test`; the model is not needed. It covers the wave64 kernels the fork claims pass on an MI50
   (`docs/GLM5.md:201`, external).
2. **Pack** (CPU, after every shard plus the Engram and DSpark have `.ok`). Run `scripts/dsv41_run.sh pack`.
   - It writes `IQ2_XXS/maya-ds4` (recipe from `docs/DEEPSEEK41.md:73-75`), copies `data/dsv41/profile-coder.bin`
     and runs `--pack-info`.
   - Do not add `--skip-tensors` or `--dense-override` (`DEEPSEEK41.md:74`: garbage text).
3. **c1 smoke.** `N=128 scripts/dsv41_run.sh smoke`. It decodes into `$OUT/smoke-c1.txt`; the answer must be
   coherent, correct Python.
4. **Reference** (CPU, no lock). Start `scripts/dsv41_run.sh ref` on 127.0.0.1:8190, then run:

   ```
   python3 scripts/dsv41_compare.py llama-fetch --prompt run/dsv41-prompts-80346f/c1.json --n 128 --out $REFDIR/ref-c1.json
   ```

   Repeat for c4k. The CPU reference reads 72 GB of weights through mmap with roughly 19 GB of RAM free, so expect
   minutes per token on the first pass. `REF_BACKEND=hip` is the faster alternative: it is GPU work and needs the lock.
5. **Logits gate.**

   ```
   REF=$REFDIR/ref-c1.json scripts/dsv41_run.sh logits
   ```

   Then repeat with `PROMPT=c4k`. Exit 0 means pass. Record the verdict with `bench_record.py result --correctness`.
6. **2× MI50 bench** (only after step 5 passes). The first run is `UNGATED=1 scripts/dsv41_run.sh bench` (c64k,
   N=256, 3 cold repeats). Later A/Bs use `BASELINE=<run id>`. Close the loop per B5.

## 7. UNVERIFIED / open

- **strata-dsv41 runtime on gfx906.** Nothing about it is proven here. The ROCm 7.2.0 vs 7.2.1 runtime mix and the
  rocBLAS assets are covered in §2.
- **ROCm device order.** That index 0 is <pci-45> and index 1 is <pci-48> is assumed, not checked.
- **The `serve` mode** only exposes the engine's stdin protocol. The HTTP front end (strata `serve/`) has not been
  tried for dsv41.
- **No follow-up-turn bench.** GOAL DONE-3 asks for one, but CLI mode is single-shot. A follow-up turn needs `--serve`.
- **Engine paths.** The logits dump runs through 16-token windows (`feed_windows`), while smoke and bench go through
  the engine's own prefill path. A pass on logits does not cover the chunked prefill. The c64k greedy comparison
  against the reference would.
- **llama.cpp issues.**
  - Issue #30944's status in this commit is unchecked; cache reuse is disabled anyway (`--cache-reuse 0`, client
    `cache_prompt false`).
  - Whether llama.cpp-HIP handles DeepSeek-V4.1 sparse attention on gfx906 is unknown.
- **CPU reference speed and RAM pressure on the peer's 43 GB process** have not been measured.
