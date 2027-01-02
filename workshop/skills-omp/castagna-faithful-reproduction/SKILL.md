---
name: castagna-faithful-reproduction
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Faithful Castagna Veloce Qwen3.8-27B reproduction (2x MI50)

Use when the task is to COPY the author's published setup rather than improve it. Duration: ~30 min of
CPU work (clone, apt, build) plus one coordinated GPU run.

## 1. Clean checkout (never our patched tree)
```sh
git clone -q https://github.com/benpeterson40/castagna-veloce.git src
cd src && git checkout -q 3483d462715d61f21ed5877836be35a724446359
git rev-parse HEAD; git status --porcelain | wc -l   # must be the commit, 0 dirty
```
Do not copy patches, split markers, instrumentation, custom collectives or `QWEN_*` overrides.

## 2. Model snapshot (verify, do not assume)
Published revision `4ca720788d1e01f1bff70c033e0d0028fd02e502` of `unsloth/Qwen3.8-27B-GGUF`:
`Qwen3.8-27B-UD-Q4_K_XL.gguf` 3f227079…b01e (17,559,178,144 B), `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`
50d9ce5a…1c6e, `mmproj-F16.gguf` cbb841a9…4e43e. Get published hashes from the HF tree API
(`/api/models/<repo>/tree/<rev>?recursive=true&expand=true` → `lfs.oid`) and compare with local
`sha256sum`. The projector is part of the download recipe but is NOT enabled for text serving.

## 3. Environment: Ubuntu 26.04's own ROCm 7.1
`ubuntu:26.04` is 26.04.1 LTS and its repos carry the author's exact stack (`hipcc 7.1.1`,
`rocm-device-libs-21 7.1.1`, `clang-21 21.1.8`, `libamdhip64/rocblas/hipblas 7.1.0`).
```sh
sudo docker run -d --name benrepro-<sid> -v $PWD/src:/src -w /src --memory 48g ubuntu:26.04 sleep infinity
sudo docker exec benrepro-<sid> bash -lc 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y --no-install-recommends build-essential cmake git hipcc libamdhip64-dev libhipblas-dev librocblas-dev rocm-device-libs-21 rocminfo rocm-smi'
```
Build needs no GPU. Record `hipcc --version`, `/usr/lib/llvm-21/bin/clang++ --version`, package
versions, and the host kernel (the container does not change it).

## 4. His exact CMake config and targets
```sh
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGPU_TARGETS=gfx906 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON \
  -DGGML_CUDA_FA=ON -DGGML_SCHED_MAX_COPIES=8 -DLLAMA_CURL=OFF
cmake --build build -j --target llama-server llama-cli llama-bench llama-perplexity
```
Record the resulting `llama-server` sha256; a later rebuild destroys provenance. **Do not rebuild for
q8_0 KV:** `GGML_CUDA_FA_QUANTS` already contains `q8_0-q8_0`, `FATTN_VEC_CASE` covers D=256, and this
fork has a gfx906 dense D=256 path (`fattn-dense-gcn.cu`) — `FA_ALL_QUANTS=ON` would only add other pairs.

## 5. Serve verbatim
His text, unchanged: `-ngl 999 -sm tensor -fa on -c 65536 -ub 1024 --jinja -np 1`,
`-md …/MTP/mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2
--spec-draft-ngl 999 --host 0.0.0.0 --port 8080`, env `HIP_VISIBLE_DEVICES=0,1
LLAMA_CKPT_LAST_VERIFY=1`.

Containerise without touching the command: `--network host --device /dev/kfd --device /dev/dri
--group-add <render gid> --group-add <video gid> --ipc=host --ulimit memlock=-1`, mount the
checkout at `/src` and the model dir at **`/src/models/Qwen3.8-27B-GGUF`**. That path is
gitignored (`$AI_MODELS/*`), so his relative `-m models/Qwen3.8-27B-GGUF/...` works and the tree stays
clean. Never substitute layer split, MTP depth, quant, ctx or graph flags; if it fails, the failure
is the result.

## 6. His benchmark, unchanged
`python3 tools/mi50/srvbig.py 8080` (46 lines, stdlib only: 20 greedy prompts, max_tokens 200,
`cache_prompt: false`, `enable_thinking: false`, timeout 900; prints per-prompt t/s, draft
acceptance, then `AGGREGATE: N tok in X s = Y t/s, drafts a/d`). Run it from the host python3; the
engine stays in the container. Do not substitute `author_suite_v2/v3.py` or any other harness.
Smoke-test the client offline first against a stub on a free port.

## 7. Then measure it with the REAL instrument (this is the step that decides anything)

`srvbig.py` is synthetic and does not satisfy a real-use acceptance rule. Run the real agent-turn
harness against the same container engine — this is what produced the +54 % decode result on this box:

```sh
# harness (qwen-opt-854091) talks to an already-running engine instead of starting its own
cd $MNT/coding/projects/qwen-opt-854091
CTX=65536 UBATCH=1024 gpuq run --purpose "tensor 12K real OMP" --max-sec 360 --loads 1 -- ./batch/tensor-12k.sh
```
- `batch/tensor-12k.sh` starts the container (his command, deviations opt-in and printed), waits for
  `/health`, counts the load with `gpuq load`, runs optional `srvbig.py`, then
  `ENGINE=external PORT=8080 ./batch/global-12k.sh`, samples VRAM **and GTT** every 2 s, and stops its
  own container. Knobs: `CTX CTK CTV BATCH_B UBATCH DRAFT_NMAX DRAFT_VOCAB CPUSET SRVBIG`.
- In `ENGINE=external` the port guard must be **inverted** (an answering port IS the engine under test);
  the model id comes from `/v1/models` — his server advertises the *file path*, so the OMP provider id
  and selector must be rewritten from it, and it works without `--alias`.

## 8. Coordinate, then one run
Complete downloads/env/build first. Take the lease through `gpuq` (`--purpose`, `--max-sec`, `--loads`),
keep guards/power policy intact, run once, stop your own process group and container, verify VRAM
~20 MB/card, no `/dev/kfd` users, caps unchanged, lock free. Report: commit, env/compiler versions
actually used, model hash match, exact command, raw benchmark output, and every published condition you
could NOT match (kernel patch level, PCIe width, power condition, peer access).

## 9. Traps that cost time here

- **A built environment is a container, not an image.** Devices cannot be added to a running container,
  so `docker commit <container> <img:tag>` first and run the image with `--device …`; verify no stray env
  (`docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}'` should show only `PATH`).
- **`flock -n run/gpu.lock` is not permission**, and inside a `gpuq` window that lock is already held by
  the broker — a runner that takes it again self-refuses. Make it token-aware (`gpuq verify` when
  `GPUQ_TOKEN` is set, `flock` otherwise).
- **Never write a shared-host `power1_cap`.** Record the caps, refuse asymmetry or a mid-run change,
  warn when they move.
- **150 W is a ≤3 min burst including load; `gpuq check` refuses long windows at 150 W.** Split into
  per-arm bursts rather than overriding a power safeguard; a long run needs the 100 W policy.
- **Budget the ceiling against known rates.** Load ~29 s; at 150 W this box measures ~56.7 t/s aggregate
  on srvbig and ~52 t/s cold decode at 12K in tensor mode, versus ~40 t/s in layer mode.
- **Do not expect peer access.** `can_access=0`, peer writes fault, KFD has no GPU↔GPU link — and tensor
  split still works through host staging, so never conclude "tensor is unusable" from one number; check
  which profile produced it.
