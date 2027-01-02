---
name: external-engine-real-omp-harness
description: "Measure a faithfully-built container engine (e.g. benrepro-img ROCm 7.1 tensor stack) on the same real-OMP harness that measured the local build, and run chunked deep-context arms — without touching the validated binary or writing power caps."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


Use when a published/containerised engine must be compared to a local build on the SAME real-use
instrument (12K prompt + cached follow-up + real OMP repair), or when a deep-context arm has to reach a
target depth inside one brokered window.

## 1. Add external-engine mode to the harness (never start a second harness)

The local harness (`batch/global-12k.sh`) normally starts our own engine. Add `ENGINE=external` so it
measures an engine someone else started:

```bash
ENGINE=${ENGINE:-native}
if [[ "$ENGINE" == external ]]; then
  PID=""                                   # nothing to stop later
  for i in $(seq 1 60); do port_up && break; sleep 1; done
  port_up || { say "ABORT: no engine answers on $PORT"; exit 4; }
  # read the id the engine actually advertises; never hardcode it
  python3 - "$PORT" "$OUT" <<'PY'
import json,sys,urllib.request
port,out=sys.argv[1],sys.argv[2]
m=json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models",timeout=30))
ids=[x.get("id") for x in (m.get("data") or []) if x.get("id")]
json.dump(ids,open(f"{out}/engine-models.json","w"),indent=2); print(ids)
PY
fi
```

Three pitfalls, each of which silently voids a window:

- **Invert the stale-port guard.** The native path refuses when `$PORT` answers; in external mode an
  answering port IS the engine under test. Guard it as `[[ $ENGINE == external ]]` → require up, else
  require down. (This cost one window: "ABORT: port 8080 already answers (stale engine)".)
- **Feed the advertised id into the OMP client.** A `llama-server` started without `--alias` advertises
  its model id as the **file path** (`models/….gguf`). Rewrite the provider's `baseUrl` port *and* its
  `id:`, and use `--model "provider/${MID}"`. Do not add `--alias` if the command is a faithful copy —
  that would change the command under test.
- **Never stop an engine you did not start.** Teardown: `if [[ -n $PID ]]; then kill…; else echo left running; fi`.

## 2. Window wrapper: start the container, count the load, measure, stop only what you started

One script (`batch/tensor-12k.sh` pattern) owns the whole window:

1. gate on `GPUQ_TOKEN` + `gpuq verify`; **write no power caps** — record what is present;
2. build the engine argv from env with the author's defaults, so every deviation is explicit
   (`CTX`, `CTK/CTV`, `UBATCH`, `BATCH_B`, `DRAFT_NMAX`, `DRAFT_VOCAB`, `CPUSET`);
3. `docker run … ` in the background, wait for `/health`, then `gpuq load --token …` once;
4. start a 2 s **VRAM + GTT** sampler for the engine's whole life (`mem_info_vram_used`,
   `mem_info_gtt_used`) — spill is a GTT event, not a VRAM number;
5. grep startup for `SPLIT_MODE`, FA fallback warnings, `n_ctx`;
6. run the measurements, then remove your own container and verify `kfd_users=0`.

`docker --cpuset-cpus` is legitimate container-boundary tuning; `--cpuset-mems` is only meaningful on a
multi-node machine (check `numactl --hardware` first — this box reports ONE node).

## 3. Deep-context arms: chunk, do not single-shot

Prefill of ~250K tokens at a measured 150–400 t/s is 600–1700 s, so a single cold request cannot share a
window with anything. Populate in chunks **in one engine process** with `cache_prompt: true`:

- chunk *i* appends `target/chunks` new tokens; each request reports `prompt_n` (new) and `cache_n`
  (reused), so the per-chunk prefill rate IS the depth curve;
- size KV type from arithmetic before launching: KV/token = `blocks × kv_heads × (k_len+v_len) × bytes`
  (27B here: 0.266 MB f16, 0.133 MB q8_0 → 250K needs q8_0, f16 is physically impossible);
- carry an internal deadline (`DEADLINE_SEC`, ~cap minus 150 s) and stop with a **partial curve** rather
  than being killed — a killed window yields nothing.

Chunked population cannot be split across broker windows: the prefix lives in one engine process.

## 4. Report

Per phase: `prompt_n`, `cache_n`, prefill t/s, decode t/s, draft acceptance, `graphs reused`, wall time,
peak VRAM/GTT per card, and the power cap actually in effect. State plainly which knobs deviated from
the faithful command and that a synthetic suite (e.g. `tools/mi50/srvbig.py`) qualifies the *engine*,
not real-use acceptance.
