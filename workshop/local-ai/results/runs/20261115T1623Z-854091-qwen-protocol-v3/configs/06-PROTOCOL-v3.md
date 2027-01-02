# Protocol v3 — FROZEN command and configuration (proposed; NOT executed)

Status: **proposed and frozen for review.** No GPU action has occurred. Execution still requires
an explicit, coordinated release plus the owner's release token. Supersedes v2's stage commands
(v2's `--deadline` no longer exists) and v2's incorrect budget arithmetic.

## Resolved configuration (single source: `--dry-run` on the same arguments)

```
engine executable : $MNT/coding/projects/qwen-mi50/source-isolated/repo/build-diag/bin/llama-server
target            : $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf
draft (MTP)       : $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/MTP/mtp-Qwen3.8-27B-Q4_0.gguf
mtp depth         : 2
context           : 65536 configured (S2, S1)   |   262144 configured (S3 only)
devices           : 0,1        endpoint: 127.0.0.1:18123 (instance-specific, not 8092)
engine libraries  : build-diag/bin/*.so pinned+hashed before acquisition
runtime           : $MNT/h/ai-runtime-work-59afbb/rocm-6.4.4/lib
ownership         : external — the controller holds run/gpu.lock for the whole window
```

Engine command this configuration produces (S2/S3, layer):

```
build-diag/bin/llama-server -m .../Qwen3.8-27B-UD-Q4_K_XL.gguf -ngl 999 -sm layer -fa on \
  -c 65536 -ub 1024 --jinja -np 1 --alias castagna-qwen38-27b --host 127.0.0.1 --port 18123 \
  -md .../MTP/mtp-Qwen3.8-27B-Q4_0.gguf --spec-type draft-mtp --spec-draft-n-max 2 \
  --spec-draft-ngl 999 -lv 4
```

S1 uses the same artifact with `-sm tensor` and `GGML_CUDA_AR_DIAG=1`; S3 uses layer with
`-c 262144`.

**All stages run the ONE pinned artifact.** The only difference from baseline is the opt-in
diagnostics; with `GGML_CUDA_AR_DIAG` unset the patch is intended to be inert. That inertness is
a **static claim, not runtime-proven** — the S2 numbers must be labelled as measured on the
patched artifact, and a later baseline re-measurement on the unpatched binary would be required
before quoting them as "the engine".

## Budgets — one owner, one window

| Quantity | Value | Meaning |
|---|---|---|
| Total ownership | **720 s** | clock starts at lease acquisition, before any GPU-affecting action |
| Work boundary | **600 s** | startup, every stage, transitions, every request must finish here |
| Cleanup reserve | **120 s** | inside the same 720 s; requests are clamped so they cannot enter it |

Stage ceilings (S2 600 s, S1 180 s, S3 300 s) **sum to more than 600 s**. That is intentional and
explicit: the ceilings are individual maxima, and the shared work deadline — not their sum — is
what actually enforces the window. **No claim is made that all three maxima fit.** If the shared
600 s expires, later stages are recorded `INCOMPLETE`/`skipped` and the protocol is not complete.

## Stage order (frozen) and mandatory status

| # | Stage | Split | diag | Ceiling | Mandatory |
|---|---|---|---|---|---|
| 1 | **S2** author 20-prompt workload on the local layer config | layer | off | 600 s | **yes (priority)** |
| 2 | **S1** P2P initialization diagnostics on the pinned artifact | tensor | on | 180 s | yes |
| 3 | **S3** fresh-fixture real-OMP acceptance | layer | off | 300 s | yes |

S2 goes first because it is the only stage that can produce a comparable number; it must not be
starved by diagnostics. Full protocol completion requires **all three** PASS. A stage that cannot
finish stays incomplete and is never retried, reordered, or extended while holding the GPUs.

## Literal command

```sh
cd $MNT/coding/projects/qwen-mi50/bench-controller

# 1. freeze/verify the exact resolved plan (no spawn, no device access)
QWEN_GPU_RELEASED="$TOKEN" python3 author_suite_v3.py \
  $HOME/local-ai/results/runs/<UTCyyyymmddThhmmZ>-854091-qwen-protocol-v3 \
  --engine-dir $MNT/coding/projects/qwen-mi50/source-isolated/repo/build-diag/bin \
  --split layer --mtp 2 --ctx 65536 --port 18123 \
  --window 720 --cleanup-reserve 120 \
  --first-request-timeout 240 --request-timeout 120 \
  --release-token "$TOKEN" --dry-run

# 2. execute the same resolved plan under the recorder
cd $HOME/local-ai
QWEN_GPU_RELEASED="$TOKEN" python3 scripts/bench_record.py run \
  --id <UTCyyyymmddThhmmZ>-854091-qwen-protocol-v3 --session 854091 --kind benchmark \
  --purpose "Frozen v3 protocol: S2 author workload (layer), S1 P2P diagnostics (tensor), S3 fresh-fixture OMP; one 720s window" \
  --model $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --model $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/MTP/mtp-Qwen3.8-27B-Q4_0.gguf \
  --engine $MNT/coding/projects/qwen-mi50/source-isolated/repo/build-diag/bin \
  --config $MNT/coding/projects/qwen-mi50/corrections/06-PROTOCOL-v3.md \
  --flags "[quote removed]" \
  -- python3 $MNT/coding/projects/qwen-mi50/bench-controller/author_suite_v3.py \
     $HOME/local-ai/results/runs/<UTCyyyymmddThhmmZ>-854091-qwen-protocol-v3 \
     --engine-dir $MNT/coding/projects/qwen-mi50/source-isolated/repo/build-diag/bin \
     --split layer --mtp 2 --ctx 65536 --port 18123 \
     --window 720 --cleanup-reserve 120 \
     --first-request-timeout 240 --request-timeout 120 \
     --release-token "$TOKEN"
```

`$TOKEN` is the owner's release identifier recorded in `STATUS.md`; it must equal `QWEN_GPU_RELEASED`.
Exit codes: `0` only when every stage passed **and** cleanup verified release; `2` otherwise.

## What each stage records

**S2** — author's 20 frozen payloads (greedy, `max_tokens` 200, prompt cache off, thinking off;
hash-verified, indices 0–19 in order), 200-token cap preserved. Per request: send time,
first-byte time, completion time (**first byte is not first token**, and this transport cannot
observe per-token timestamps — the record says so), `prompt_n`/`cache_n`/`predicted_n`,
`predicted_ms`, draft counters, raw body saved **before** validation. Structural completeness,
diagnostic success, performance success and real-task acceptance are four separate flags.

S2 is **the author's workload on the local layer configuration**. It is **not** a
configuration-identical reproduction of the author's tensor setup, and must never be described as
one.

**S1** — requires the pinned patched artifact and `GGML_CUDA_AR_DIAG=1`; passes only if at least
one of the `stage=` records (`capability`/`enable`/`inbox_alloc`/`flag_alloc`/`flag_zero`/
`device_sync`) appears. Running the flag against an unpatched binary is refused, not accepted.

**S3** — fresh isolated copy of `fixture-f1-config-merge`; the pretest must show 5 of 8 failing
before load; an actual `edit` on `config_merge.py` must be observed; the unchanged tests must then
pass 8/8 with no fallback model; occupied context reported per turn (separate from the 262144
configured).

## Split-mode assertion (fail-closed)

This build prints no `split_mode = X` line. Evidence used:
* **tensor:** the `SPLIT_MODE_TENSOR`-gated warnings/aborts are positive evidence.
* **layer:** per-device `load_tensors: CUDA0/CUDA1 model buffer size` lines on both devices,
  with no tensor signature. This is *inferred, not authoritative* and is labelled as such.

Absence of the tensor warning is **not** accepted as proof of layer mode; with no positive layer
evidence the verdict is `inconclusive` and structural completion is withheld.

## Power policy (settled — not reopened)

S2 and S3 run at **100 W sustained** via the established power-control mechanism and are labelled
as a **new power basis** relative to older 150 W results. Any predeclared S1 use of the 150 W
burst allowance must stay inside its existing duration limit, startup included, with no repeated
segments. Guards, cooling, BIOS, kernel, ACS and IOMMU are untouched.

## Failure, cancellation, handback

- Abort immediately on: guard trip, junction ≥90 °C, VR ≥80 °C, tach loss, host memory below
  reserve, split verdict other than `ok`, or any stage exceeding its ceiling.
- Launcher failure or child exit aborts promptly; no request is sent before the lease is held,
  the process alive, and **our** endpoint answering.
- A response finishing after the work deadline cannot make a stage COMPLETE.
- SIGINT/SIGTERM are handled; the supervisor also stops the workload at the handback time even if
  a request is stalled.
- Cleanup: TERM the owned group, escalate to KILL if needed (including a dead leader with live
  descendants), reap, verify, release the lease, then verify no processes / no KFD users /
  VRAM ≈20-43 MB / caps restored to 150 W / guards active / heartbeat fresh / no latches.
- Handback: STATUS.md row + message to the next owner with that evidence, then analysis.
- **If release cannot be established, the record says so and the cards are not marked FREE.**

## GPU-only items still outstanding after this repair

1. S2 baseline measurement (the number that does not yet exist).
2. S1 diagnostic execution — the P2P rejection stage is still unknown.
3. S3 fresh-fixture acceptance.
4. Proof that the patched artifact's inertness claim holds at runtime.
5. Live-process library identity (the controller records `/proc/<pid>/maps` at run time, but no
   live run has produced it yet).
6. Occupied-context behaviour at 262144 and above.


---

# PREFLIGHT CLOSURE AND FROZEN IDENTITIES (2026-11-15, after the preflight instruction)

## Frozen artifact and code identity

| Object | Identity |
|---|---|
| Engine executable | `build-diag/bin/llama-server` sha256 `d9004f8eccec2b9c7559fe1cfb5dd5a5daaa03dea626b48f610d14106fa57d21` |
| Engine core lib (carries the marker) | `build-diag/bin/libllama.so.0.4.1` sha256 `a4df8a91d3c7156e…` |
| HIP backend lib | `build-diag/bin/libggml-hip.so.0.24.0` sha256 `d02c9fb56fcf1384…` |
| Common lib | `build-diag/bin/libllama-common.so.0.4.1` sha256 `e6739e7605df5e5a…` |
| Controller | `bench-controller/author_suite_v3.py` sha256 `f99a8a157061a793…` |
| Launcher | `~/code/castagna-qwen27b/start-native.sh` sha256 `39ecc260eb049830…` |
| Source tree | `source-isolated/repo` @ `3483d46` + `0001-p2p-init-diagnostics` + `SPLIT_MARKER` |
| Target / draft | `Qwen3.8-27B-UD-Q4_K_XL.gguf` / `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` (hashes in `provenance/source-provenance.txt`) |
| Payload manifest | `protocol-tools/author-prompts/manifest.json` (20 requests, hash-verified at run time) |
| S3 fixture | `fixtures/fixture-f1-config-merge` (pretest must fail 5/8) |

Split mode is now asserted from the **engine's own** `SPLIT_MARKER` line, emitted per context
(`target` / `target_with_drafter` / `mtp_drafter`) at `src/llama-context.cpp:494-508`. Per-device
buffer sizes are demoted to supporting evidence. A missing marker is `inconclusive` and stops the
stage before any request.

## Power path

`PowerControl` calls the established `mi50-power-cap` and **reads the cap back**, per stage:
S2 100 W, S1 150 W (predeclared burst, all time at that setting inside the existing ≤3 min limit),
S3 100 W. It refuses to write without an explicit grant; production runs set
**`QWEN_ALLOW_POWER_WRITE=1`** in the command. A failed set or readback aborts before the launch.

## Frozen command (literal; `<TOKEN>` is the owner's release string, kept private)

```sh
cd $HOME/local-ai
TOKEN='<owner release token>'
QWEN_GPU_RELEASED="$TOKEN" QWEN_ALLOW_POWER_WRITE=1 python3 scripts/bench_record.py run \
  --id "$(date -u +%Y%m%dT%H%MZ)-854091-qwen-protocol-v3" --session 854091 --kind benchmark \
  --purpose "Frozen v3: S2 author workload layer/MTP2 65536 100W; S1 P2P diagnostic tensor 150W burst; S3 fresh-fixture OMP 262144 100W; one 720s window" \
  --model $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --model $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/MTP/mtp-Qwen3.8-27B-Q4_0.gguf \
  --engine $MNT/coding/projects/qwen-mi50/source-isolated/repo/build-diag/bin \
  --config $MNT/coding/projects/qwen-mi50/corrections/06-PROTOCOL-v3.md \
  --flags "[quote removed]" \
  -- python3 $MNT/coding/projects/qwen-mi50/bench-controller/author_suite_v3.py \
     $HOME/local-ai/results/runs/"$(date -u +%Y%m%dT%H%MZ)-854091-qwen-protocol-v3" \
     --engine-dir $MNT/coding/projects/qwen-mi50/source-isolated/repo/build-diag/bin \
     --split layer --mtp 2 --ctx 65536 --port 18123 \
     --window 720 --cleanup-reserve 120 \
     --first-request-timeout 240 --request-timeout 120 \
     --release-token "$TOKEN"
```

Designated handback recipient: **75cd8e** (unless the user reorders), with verified VRAM, KFD and
150 W caps. Window ceiling 12 minutes; stop on first failure; no retry, no tuning, no extra arm.

## Offline evidence for this closure

`python3 -m unittest test_author_suite_v3` → **56 tests, OK**, covering: marker assertion
(ok/fail/missing/drafter-only), zero requests on mismatch, power ordering (100/100/150 verified
before each launch), power-failure abort, power-write refusal without grant, acquisition clock,
inherited budget not restarted, lease continuity across stages, dead launcher, unrelated healthy
endpoint, S3 pass/fail/no-edit/tests-modified/pretest-passing, plus the earlier budget, cleanup,
payload and record tests. Hardware state verified after the suite: caps 150 W / 150 W.
