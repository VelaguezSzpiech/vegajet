<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VegaJet quickstart

From a bare Linux host to a running server, in the order that catches problems cheapest first. Every step has a form
that runs **without** a GPU — only the host check in §1 needs the cards — so you can validate the toolchain, the
planner and the HTTP API before touching `/dev/kfd`.

Two documents go deeper: [`release/docs/CLI_REFERENCE.md`](../release/docs/CLI_REFERENCE.md) for every flag and exit
code, and [`docs/TROUBLESHOOTING.md`](TROUBLESHOOTING.md) for the `VJ-E` error codes.

## How the examples are tagged

Every shell block carries one tag, written as an HTML comment directly above the fence:

| Tag | Meaning |
| :--- | :--- |
| `<!-- run: cpu -->` | Runs on any Linux host: no GPU, no `/dev/kfd`, no model weights. |
| `<!-- run: cpu expect=1 -->` | Same, but that command exits 1 on a GPU-less host; the failure is the documented result. |
| `<!-- run: gpu -->` | Needs the cards, `/dev/kfd` or the real model weights (tens of GB). |

`tools/docs_distro_test.sh` extracts the `cpu` blocks in document order and runs them in Ubuntu 24.04, Fedora 41 and
Debian 12 containers; `tests/python/test_docs_commands.py` checks every command, flag and `VJ-E` code in this file
against the CLI reference and the error catalogue. Three inputs are provided by that harness and are not part of the
commands: `vegajet` on `PATH`, `VEGAJET_API_KEY`, and `MODEL` pointing at a miniature Ornith fixture (the test helper
`vj_mini_gguf`), so the CPU path runs without downloading weights. Set them yourself for the real thing.

## 1. What you need

| Component | Requirement |
| :--- | :--- |
| GPU (execution and serving) | 1–3 × Instinct MI50 32 GB (`gfx906`), 2 cards for the qualified `TP=2` Ornith path. MI60 32 GB shares the ISA and VRAM size but is not validated. |
| Host link | 32 GiB BAR0 per card and PCIe peer-to-peer between the cards. |
| Kernel | Linux 7.0 on the reference rig; 4.19 or newer has the KFD GPU-memory ioctls. The kernel must be built with `CONFIG_HSA_AMD`. |
| Driver | `amdgpu` loaded with KFD (`/sys/class/kfd/kfd/topology` exists). |
| Device access | Read and write on `/dev/kfd` and `/dev/dri/renderD*` — usually membership in `render` and `video`. |
| CPU build | CMake 3.21 or newer, Ninja, a compiler with C++23 and `_Float16` support for the default Linux tests (GCC 13+ or Clang 15+), Python 3 and NumPy (`python3-numpy` on Ubuntu). Core code defaults to C++17; selected targets use C++20 or C++23. |
| GPU build | Additionally a ROCm or TheRock tree with `hipcc`, `clang-offload-bundler` and `llvm-objdump` (qualified on TheRock / ROCm 7.12.0), passed as `-DVEGAJET_ROCM_PATH=<prefix>`. |
| Model | An Ornith GGUF (`qwen35moe` / `qwen3_5_moe` / `ornith`). The qualified model is Ornith-122B with a Q4_K dense trunk (UD-Q4_K_XL class, 70–74 GiB placed); VegaJet does not ship weights. |

Check the host first. This is the only step that needs the cards, and it is the same data `vegajet doctor` reads:

<!-- run: gpu -->
```sh
uname -r                                     # 7.0 on the reference rig; >= 4.19 has the KFD ioctls
ls -l /dev/kfd /dev/dri/renderD*             # must exist and be group-owned (render/video)
id -nG                                       # must list render and video
grep -o 'CONFIG_HSA_AMD=[ym]' "/boot/config-$(uname -r)"   # KFD compiled in
cat /proc/cmdline                            # amdgpu.vm_fragment_size=9; no vm_block_size / vm_size
```

Add yourself to the two groups if `id -nG` does not list them, then log out and back in (a new login shell is not
enough):

<!-- run: gpu -->
```sh
sudo usermod -aG render,video "$USER"
```

## 2. Build from source (CPU-only build)

The CPU build compiles the planner, the CLI, the mock server and the embedded web UI; the Python tools (fit advisor,
setup, swarm router) run from the checkout. It never opens a device node, so it works on any Linux host and is the
fastest way to find out that your toolchain is complete.

<!-- run: cpu -->
```sh
cmake --preset cpu-release
cmake --build --preset cpu-release --target vegajet
export PATH="$PWD/build/cpu-release:$PATH"
vegajet --version
```

`buildPresets` uses 2 jobs; raise it with `cmake --build --preset cpu-release --target vegajet -j 8` when the machine
is otherwise idle. Omit `--target vegajet` to also build the C++ test binaries (several minutes more).

For the GPU build, `docs/plan/TECHNICAL_IMPLEMENTATION.md` and `release/docs/OPERATIONS.md` cover the TheRock
toolchain. Use a gfx906-capable toolchain (qualified: TheRock 7.12.0). Build the code objects and their
checksum manifest explicitly: the host CLI target alone does not build them.

<!-- run: gpu -->
```sh
cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake --build --preset gpu-gfx906 --target vegajet_hsaco_manifest vegajet
python3 tools/hsaco_manifest.py --root build/gpu-gfx906/hsaco --verify --strict-extra
export PATH="$PWD/build/gpu-gfx906:$PATH"
```

A CPU-only binary reports `VJ-E0018` if you ask it to execute on a GPU; that is the build telling you it was
configured with `-DVEGAJET_CPU_ONLY=ON`, not a broken install.

## 3. Check the host with `vegajet doctor`

`doctor` is read-only: it `stat()`s device nodes, reads sysfs and `/proc/cmdline`, and never opens `/dev/kfd` or
writes hardware state. On a working rig every check passes; on a machine without cards the three device checks
FAIL, which is the correct answer.

<!-- run: cpu expect=1 -->
```sh
vegajet doctor
```

The machine-readable inventory is the report other tools consume. It is versioned, anonymized (no bus addresses, no
UID, no hostname) and exits 0 even when no card is present:

<!-- run: cpu -->
```sh
vegajet doctor --report > inventory.json
python3 -m json.tool inventory.json
```

The `vegajet doctor --fix` action prints the exact fix for every failed rule that has one, with the rule's `VJ-E`
code. It is a dry run by default; `--yes` applies only user-level files (the config, the cache directory and the
systemd user unit) and leaves root-level fixes printed as `run as root: ...`. It never runs `sudo` itself and never
touches VBIOS, power tables, `pp_table`, kernel module parameters or the kernel command line. Those are yours to
change and re-check.

## 4. Pick a model: the fit advisor

The advisor ranks the catalog against your cards, host RAM and goal. It is the shipped interface for
`vegajet fit`: the C++ subcommand of that name is planned (VJ-214), and `tools/vegajet_fit.py` already takes the
flags it will take.

<!-- run: cpu -->
```sh
python3 tools/vegajet_fit.py --cards mi50-32:3 --goal coding
```

`--cards` takes `mi50-32`, `mi50-16`, `mi60`, `pro-vii`, `radeon-vii`, `mi100` and `mi25`, with a `:N` count.
`--goal` is one of `coding`, `chat`, `reasoning`, `long-context`, `overall`. `--json` emits the same ranking for a
script, and `--catalog`/`--manifest`/`--sha256` pin the catalog you trust (`VJ-E0038`, `VJ-E0039`).

Download the chosen artifact from the same signed catalog. `pull` refuses an unsigned or tampered catalog, checks free
disk space, resumes a `.part` file with an HTTP Range request, verifies the catalog SHA-256 and renames atomically:

<!-- run: cpu -->
```sh
python3 tools/vegajet_models.py list --catalog catalog.json --keys catalog/keys/pinned.json
python3 tools/vegajet_models.py pull <catalog-key> --catalog catalog.json --keys catalog/keys/pinned.json
python3 tools/vegajet_models.py verify <file> --catalog catalog.json --keys catalog/keys/pinned.json
```

`python3 tools/vegajet_setup.py` calls `doctor --fix` (dry run) and, with `--pull-model`, the same verified download
before it writes the config.

## 5. Plan the placement

For a model you already have on disk, the rig estimator reads only the GGUF header — no tensor data, no device — and
prints per-GPU VRAM, the largest context that fits and whether routed experts must be offloaded to host RAM. Point
`MODEL` at the file once per shell:

<!-- run: gpu -->
```sh
export MODEL=$HOME/weights/ornith-122B-UD-Q4_K_XL
```

<!-- run: cpu -->
```sh
vegajet plan "$MODEL" --gpus 2 --vram 32 --ctx 8192
```

`--matrix` prints one line per standard rig (1×16, 2×16, 2×32, 3×32, 4×32, 8×32 GiB) so you can see what a fourth
card would buy before buying it:

<!-- run: gpu -->
```sh
vegajet plan "$MODEL" --matrix
```

A plan that fits exits 0; one that does not exits 1 and says which budget was exceeded (`VJ-E0021`). The CPU shared
planner (`vegajet plan "$MODEL" --cards mi50-32:3`) additionally refuses hybrid/MLA KV geometry until the IR budget
adapter lands, which is why the hybrid Ornith path uses the estimator above.

## 6. Serve it

The server binds **127.0.0.1** by default. A non-loopback bind needs an explicit `--host`, and the API key is
required there — pass it through `VEGAJET_API_KEY` rather than the command line, which is visible in the process
list. Once a key is set, every HTTP route including `/health` demands an `Authorization` header carrying it.

Start the mock engine (no model, no GPU) and exercise the same endpoints a client will use:

<!-- run: cpu -->
```sh
export VEGAJET_API_KEY="${VEGAJET_API_KEY:-vegajet-local}"
vegajet serve --mock --port 8080 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 100); do
  curl -sf --oauth2-bearer "$VEGAJET_API_KEY" http://127.0.0.1:8080/health >/dev/null && break
  sleep 0.2
done
curl -s --oauth2-bearer "$VEGAJET_API_KEY" http://127.0.0.1:8080/v1/models
curl -s --oauth2-bearer "$VEGAJET_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"vegajet","messages":[{"role":"user","content":"Say hi in five words"}]}' \
  http://127.0.0.1:8080/v1/chat/completions
```

Without the header both calls answer `401` with a `VJ_UNAUTHORIZED` JSON body. The listening banner prints the base
URLs, the model ID and the endpoint list — copy them into any OpenAI or Anthropic client.

With a real model, the same command is the engine entry point:

<!-- run: gpu -->
```sh
vegajet serve "$MODEL" --tp 2 --port 8080
```

In this alpha no streaming GPU engine is registered, so `serve <model-file>` validates the file, the GPU selection
and `--tp`, then exits 3 naming the architecture (`VJ-E0018` on a CPU-only build). The GPU path you can run today is
`vegajet bench` / `vegajet run`; see `release/docs/OPERATIONS.md`.

Context sizing on a 32 GiB card: the GPU runner plans each card against its own budget, roughly a 30.5 GiB arena
minus the runtime reserve (29.79 GiB on the MI50 rig), while the `== bench plan ... -> fits` line is only the plugin
plan against the nominal `--vram-gib` (32 GiB default) and falls back to card/RAM defaults when the planner metadata
cannot describe hybrid/MLA KV. The two can disagree: the 122B reference model at `--tp 2 --ctx 8192` prints
`-> fits` and is then refused in 0.03 s with `gpu0 needs 29.82 GiB > 29.79 GiB VRAM`. Start from the documented
context and step down (`--ctx 4096`, then `2048`) until the runner accepts the plan; a refused plan is cheap, it
fails before any weight is loaded.

## 7. The web UI

The binary serves the UI itself — there is no separate asset directory and no Node toolchain. Open
<http://127.0.0.1:8080/> with the server from step 6 running and paste the API key into the key field; the chat, rig
and advisor pages then talk to the same origin. The static routes are `GET /`, `GET /ui`, `GET /ui/*`, `GET /app.js`
and `GET /style.css`. The block below boots its own server on 8082 so it can be pasted on its own:

<!-- run: cpu -->
```sh
export VEGAJET_API_KEY="${VEGAJET_API_KEY:-vegajet-local}"
vegajet serve --mock --port 8082 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 100); do
  curl -sf --oauth2-bearer "$VEGAJET_API_KEY" http://127.0.0.1:8082/health >/dev/null && break
  sleep 0.2
done
curl -s --oauth2-bearer "$VEGAJET_API_KEY" http://127.0.0.1:8082/ | grep -o '<title>[^<]*</title>'
```

## 8. First request from Python

`clients/python` is a standard-library-only client (no `pip install`, no `requests` dependency). Point `PYTHONPATH`
at it from the checkout, or copy the `vegajet_client` directory next to your script:

<!-- run: cpu -->
```sh
export VEGAJET_API_KEY="${VEGAJET_API_KEY:-vegajet-local}"
vegajet serve --mock --port 8083 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 100); do
  curl -sf --oauth2-bearer "$VEGAJET_API_KEY" http://127.0.0.1:8083/health >/dev/null && break
  sleep 0.2
done
PYTHONPATH=clients/python python3 - <<'PY'
import os
from vegajet_client import Client

client = Client("http://127.0.0.1:8083", api_key=os.environ["VEGAJET_API_KEY"])
print(client.models()["data"][0]["id"])
reply = client.chat([{"role": "user", "content": "Say hi in five words"}])
print(reply["choices"][0]["message"]["content"])
PY
```

The OpenAI SDK and the Anthropic SDK work against the same server by pointing their base URL at
`http://127.0.0.1:8080/v1` and `http://127.0.0.1:8080` respectively; the listening banner prints both.

## 9. Three cards, one router

Running one `N=1` server per card behind `tools/swarm_router.py` gives conversation affinity, back-pressure with
`Retry-After`, and failover, without tensor parallel. The recipes, ports and worker flags are in
[`release/docs/OPERATIONS.md` §4.3 "3× swarm"](../release/docs/OPERATIONS.md#43-3-swarm); the router and stress tests
run today against `vegajet serve --mock` workers.

## Next

- [`docs/TROUBLESHOOTING.md`](TROUBLESHOOTING.md) — one entry per `VJ-E` code with a check command and a fix.
- [`release/docs/CLI_REFERENCE.md`](../release/docs/CLI_REFERENCE.md) — every subcommand, flag, environment variable
  and exit code.
- [`release/docs/OPERATIONS.md`](../release/docs/OPERATIONS.md) — kernel boot flags, power limits, desktop isolation,
  `TP=2` / `TP=3` / 3× swarm, release gate.
