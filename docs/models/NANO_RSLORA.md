# Nano R5d rsLoRA: opt-in native Q8 experiment

The base stays the default. This is **one pinned adapter on one pinned VegaJet
Nano pack**, not arbitrary LoRA hot-swapping, training, or a Basalt runtime.
One process serves a single base/scale for all lanes; restart between arms.
The adapter is intended to change reasoning length and time to a *correct*
answer, not necessarily decode tokens/s. No MI50 speed, quality or task-time
improvement is established by this PR.

**Do not confuse R5d with the workstation’s already deployed [Concise](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/main/mistral-nano/SWARM.md#concise-and-alternative-weights) adapter.** Concise is a per-request, thinking-only residual on specific Fast/staged services. This experiment is a fixed whole-trunk Q8 fold, including non-thinking tokens. The workshop’s time-to-answer gains belong to Concise, not R5d. Neither arm changes the golden swarm default.

## Build the overlay off-GPU

Use the repository's [Nano guide](MISTRAL5_NANO.md) to download and verify
the base. Have enough room for a ~236 MiB new file per arm. No new model
copy, kernel dispatch, or resident GPU weight bank is used: 29 precomputed
native Q8_0 matrices replace the same matrices **before** the existing TP=3
row/column slice. Dense, prompt/prefill, raw, verify and MTP consume
the same loaded trunk. The routed MXFP4 banks and MTP block are unchanged.

```sh
# Pick your own private directory and the actual downloaded GGUF.
export BASE=/path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf
export W=/path/to/private/nano-r5d
mkdir -p "$W"; chmod 700 "$W"; umask 077
./vegajet-run download mistral-nano --model "$(dirname "$BASE")" --verify
hf download xdannys9/basalt-nemochonk-lora-n1 adapter_config.json export_manifest.json adapter_model.safetensors \
  --revision 2d11876658a7c3ebc3d30ccf3e12d7b66c662c13 --local-dir "$W/adapter"
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview params.json \
  --revision 001e8a39c5a0559a4da5683056bcc5547f0a2a18 --local-dir "$W/params"
for scale in 0.85 1.0; do
  OPENBLAS_NUM_THREADS=1 python3 tools/m5n/nano_rslora.py --base "$BASE" \
    --adapter-dir "$W/adapter" --scale "$scale" --output "$W/r5d-$scale.vjoverlay" \
    > "$W/r5d-$scale.json" || break
done
```

Compiler checks SHA-256 of all three adapter files, the real model header
and original projection bytes; rejects mismatched layout, dtype, rank, shape,
non-finite data and existing output. Runtime checks exact target set,
dimensions, source provenance and both payload fingerprints before GPU init.
Do not place a sidecar in place of a model or copy private weights/logs to Git.
The base and adapter have their own licensing terms.

**Mapping:** [export manifest at the tested revision](https://huggingface.co/xdannys9/basalt-nemochonk-lora-n1/blob/2d11876658a7c3ebc3d30ccf3e12d7b66c662c13/export_manifest.json).
58 BF16 factors / 29 places, 3,694,592 parameters, ranks 8/32/64; apply
`scale * alpha/sqrt(rank) * B @ A`. Do not use global alpha/r, transpose
these exported factors, or use original NeMo layer numbers as GGUF blocks.
Example: source layer 34 shared down becomes **block 32** shared down.
Five MoE blocks target both shared FFN matrices and both routed-latent
projections (not the expert banks); the remaining nine are sparse Q/V,
GDP output or dense down. MTP acceptance can still change with the trunk.

## What was measured without GPUs

Verified the official [native GGUF revision](https://huggingface.co/sh0wie/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP-GGUF/tree/c1b9568b569f930aa844fabacb3126af168bb00c):
full real header and all 247,332,864 target bytes, **not all 55 GB**, along
with all original adapter factors. Both scales passed the real C++ loader:
29 replaced, 1,046 untouched, 87 TP matrix slices checked byte-for-byte each.
Python checked the reference projection outputs against independent
`W@x + scale*B@(A@x)` for all 29. One-bit corruption was rejected.

| Scale | Fold | retained learned direction | RMS error / ideal delta | RMS error on adapter input subspace |
|---|---|---:|---:|---:|
| 0.85 | nearest | 82.7% | 64.6% | not recorded |
| 0.85 | subspace (default) | 100.6% | 72.1% | 7.0% |
| 1.0 | nearest | 88.0% | 58.3% | not recorded |
| 1.0 | subspace (default) | 100.4% | 63.7% | 5.7% |

These are **weight/delta metrics**, not accuracy. Projection is
`dot(folded-base, ideal_delta) / norm(ideal_delta)^2`; 100% does not mean
exact agreement. Simple Q8 rounding retained only 10.9% of the block-36
V delta at 0.85. Compensation raised that projection to 97.4% but introduced
off-subspace noise (relative full delta error 1.43 at that site). Use
`--fold nearest` as a separate comparator; do not promote either on these
numbers. If task quality falls, keep base or implement live residuals; do
not silently treat a requantized GGUF as exact factor application.

The [publisher's model card](https://huggingface.co/xdannys9/basalt-nemochonk-lora-n1/tree/2d11876658a7c3ebc3d30ccf3e12d7b66c662c13)
reports a shorter Python task wall time, but the hard gauntlet took longer
and used more thinking. Their four-slot RTX 5090 per-chat deltas near
−0.3% and +2.8% are **not** predictions for MI50.

## Local qualification (permissioned rig window only)

1. **CPU control.** Encode the same prompts once. Generate short exact
   reference IDs on the verified quantized base plus live BF16 factors,
   without a second Q8 rounding (the base is *not* full-precision HF).
   For the baseline omit `--adapter-dir`. Each arm needs a fresh output dir.

   ```sh
   python3 tools/vj_m5n_bench.py --encode-only --tokenizer "$(dirname "$BASE")/tekken.json" \
     --long-prompt 0 --out "$W/prompts"
   python3 tools/m5n/nano_rslora_reference.py --base "$BASE" --params "$W/params/params.json" \
     --adapter-dir "$W/adapter" --scale 0.85 --prompts "$W/prompts/prompts.jsonl" \
     --steps 2 --out "$W/ref-085"
   ```

2. **Raw vs MTP.** Build from this branch. For the ten-slot independent
   20-bit ABI use the **packed** build, not just `--long-swarm`.
   Use a separate VEGAJET_HOME per build so you cannot replace a live engine:

   ```sh
   export VEGAJET_HOME="$W/isolated-packed-build"
   M5N_PACKED=1 M5N_FUSED_ROWS=1 M5N_MATCH_N32BANK=1 M5N_STACKED_SELECT=1 \
     M5N_PACKED_SCORE=1 M5N_FULL_CHUNK=1 ./vegajet-run build mistral-nano --long-swarm
   export ENGINE="$VEGAJET_HOME/build/engines/mistral-nano/vj_m5n_engine"
   # Run only through the site rig queue with all three cards at 175 W.
   # The timeout needs to cover cold model load on this machine.
   gpuq run --cards 0,1,2 --power-cap 175 --max-sec 1800 --wait 0 --stop-on-disconnect \
     --purpose nano-r5d-ab -- python3 tools/vj_m5n_bench.py --engine "$ENGINE" --pack "$BASE" \
     --prompts "$W/prompts/prompts.jsonl" --reps 2 --timeout 600 \
     --engine-arg=--experimental-nano-rslora --engine-arg="$W/r5d-0.85.vjoverlay" \
     --ref "$W/ref-085/ids.json" --out "$W/bench-085"
   ```

   Repeat for 1.0 with its own matching teacher, and base with *both*
   engine-arg options removed and a base teacher. A passing raw/MTP
   self-comparison alone does not establish adapter correctness.
   The reference generator also accepts `--teacher --steps 64` with ten
   private pre-encoded prompts and produces ~640 MiB of private logits +
   `truth.i32` for `tools/m5n/teacher_gate.py REF.f32 NATIVE.f32 --tokens TRUTH.i32`.
   Teacher-force the same reference continuation on both arms when recording
   native logits, not separately generated histories. Check the existing
   Q8 gate (≥634/640, mean KL <0.005), and report tighter 0.002 separately.

3. **Real fleet:** run base, 0.85 and 1.0 with identical binary, prompts,
   seed/sampling, reasoning budget, warm-up, MTP depth, clocks and cooling.
   Smoke the unified launch **off-GPU** first:

   ```sh
   for c in 1 8 10; do
     for a in off "$W/r5d-0.85.vjoverlay" "$W/r5d-1.0.vjoverlay"; do
       ./vegajet-run serve mistral-nano --model "$(dirname "$BASE")" --chats "$c" \
         --nano-rslora "$a" --dry-run || exit 1
     done
   done
   ```

   Within the authorized thermal-guarded lease, remove `--dry-run` for one arm
   at a time. For both 8×250K and 10×250K use the independent packed ten-lane binary; cap active requests at eight or ten respectively. The old physical eight-lane ABI only holds 8K positions. When testing C=1, use a matching one-lane build in its own home. Query `/v1/models` for the *actual* lanes and
   context capacity; a command-line context value is not proof of fill.
   Send genuinely distinct 250K prompts and verify observed tokens. No shared
   disk session/snapshot is permitted between adapter identities. A bare
   adapter launch intentionally refuses persisted sessions/snapshots.
   Compare raw and drafted C=1, C=8/10 per-chat median/slowest, aggregate
   throughput, prompt/prefill time, accepted/drafted, and wall time to a
   **correct** tool/coding answer, thinking tokens, failures, retries and
   truncations. Count quality on difficult tasks and factual work too.
   Record real per-card peak (<30.2 GiB), host memory/spill, thermal pauses,
   and power at 175 W/card. No extra GPU matrices are expected, but measure
   transient/steady headroom. Do not copy prompts or traces to a public PR.
   Compare against the same freshly measured base, not only published fleet records.

   The native READY message attests the loaded digest, compiled Q8/Turbo profile and physical lane count. `/v1/models`, `NANO_METRICS` and completion responses include `nano_r5d`; no paths or prompt text are exposed. A missing or mismatched arm cannot silently run a request against adapted weights. For the packed server, pin the same identity from the **local compiler report**, not a guessed scale or an identity copied from the server:

   ```sh
   ARM=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["nano_r5d"])' "$W/r5d-0.85.json")
   python3 tools/m5n/nano_delegate.py --status --r5d-arm "$ARM"
   python3 tools/m5n/nano_delegate.py --r5d-arm "$ARM" --json 'Return the word ready.'
   # For the explicitly matched base, use --r5d-arm off on the base server.
   ```

   Raw HTTP clients (including C=1) must send `nano_r5d` in `/v1/chat/completions` on an adapted arm. `--concise-scale`, Heretic weights and R5d cannot be combined. Client session histories are partitioned by fold identity. When several chats are queued behind an admission limit, do not report them as simultaneous.
   Never change the power/thermal guard for this experiment.

### Is the Q8 fold itself good enough? Test before reserving GPUs

With the **complete** pinned pack, `nano_rslora_reference.py` can now compare the exact live adapter with the real Q8 overlay entirely on CPU. The program checks the whole base SHA-256 before any full-model run; header-plus-range fixtures are intentionally insufficient. Feed both arms the identical private prompt JSONL. It must contain ten distinct IDs for the 640-position gate. Use 1.0 in a separate pair; never force against the other scale’s history.

```sh
python3 tools/m5n/nano_rslora_reference.py --base "$BASE" --params "$W/params/params.json" \
  --adapter-dir "$W/adapter" --scale 0.85 --prompts "$W/prompts/teacher.jsonl" \
  --teacher --steps 64 --out "$W/exact-085"
python3 tools/m5n/nano_rslora_reference.py --base "$BASE" --params "$W/params/params.json" \
  --adapter-dir "$W/adapter" --scale 0.85 --prompts "$W/prompts/teacher.jsonl" \
  --teacher --steps 64 --folded-overlay "$W/r5d-0.85.vjoverlay" \
  --follow-reference "$W/exact-085" --out "$W/folded-085"
python3 tools/m5n/teacher_gate.py "$W/exact-085/teacher.f32" "$W/folded-085/teacher.f32" \
  --tokens "$W/exact-085/truth.i32"
```

The candidate always consumes the reference continuation, even on disagreement. The gate rejects mismatched prompt ordering/content, scale, step count or teacher mode, and the folded reader checks every target payload byte. Allow roughly 1.3 GiB private disk per teacher pair. If top-1 matches fall below 634/640 or mean KL is ≥0.005, **do not promote the fold**; compare a nearest fold separately or test an explicit runtime factor residual. Passing still does not establish task quality or MTP acceptance. No full Nano teacher result was produced for this draft.

### Workshop requalification (no MI50 access)

* Recompiled both overlays from genuine public inputs and byte-compared with the prior versions: unchanged. At each scale the native loader verified 29 replacements, 1,046 untouched tensors and all 87 TP matrix slices. Flipping one payload bit failed the digest gate.
* `tests/nano_rslora_wave64.py` sampled four real rows at every site for each of the three arms (87 cases); deterministic input vectors, not owner prompt activations. The CPU source-level wave64 Q8 dot matched an independent NumPy quantized-activation reference to max absolute error 4.48e-8. IronGate `36ea91f6280f` also executed the repository’s **shipped, model-independent** `vj_gemv_q8_fused.hsaco` on all 87 cases; maximum paired simulated timing difference was 0.0 µs. This is one sampled kernel shape per site, not a 0% end-to-end forecast. No new decode kernel exists.
* IronGate self-test: 45 value and 3 barrier checks; all 59 bundled whole-kernel timing replays passed, mean error 6.6%, worst 27.9%. General Iron Rule suite: 120 passed, 9 skipped. Matching LLVM 21 compile-only HIP-shim objects for base and draft were byte-identical; that shim is not a functional oracle and an execution attempt failed output parity. The reported compiled-kernel replay above uses the real shipped object, not the shim object.
* The [published on-rig Nano MRI](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/main/mri/all-engines-20261227/nano/SUMMARY.md) measured one step at 600/8K and **200 W**, and explicitly reports acceptance-dependent variation. It is not a sustained 175 W, 8/10×250K R5d baseline. No measured improvement is claimed.

### Repeat the host integration tests

```sh
NANO_RSLORA_BASE="$BASE" NANO_RSLORA_ADAPTER="$W/adapter" \
  NANO_RSLORA_PARAMS="$W/params/params.json" NANO_RSLORA_085="$W/r5d-0.85.vjoverlay" \
  NANO_RSLORA_100="$W/r5d-1.0.vjoverlay" OPENBLAS_NUM_THREADS=1 \
  python3 -B -m unittest discover -s tests -p 'test_vj_nano_rslora*.py' -v
OPENBLAS_NUM_THREADS=1 python3 -B tests/nano_rslora_wave64.py --cxx clang++ --base "$BASE" \
  --overlays "$W/r5d-0.85.vjoverlay" "$W/r5d-1.0.vjoverlay" \
  --hsaco engines/deepseek/kernels/live/vj_gemv_q8_fused.hsaco
clang++ -O1 -std=c++20 -ffunction-sections -fdata-sections -I. -Iops/kernels/m5n \
  -I"${ROCM_PATH:-/opt/rocm}/include" tests/test_nano_rslora_native.cpp core/gguf_reader.cpp \
  -Wl,--gc-sections -lcrypto -pthread -o "$W/nativecheck"
"$W/nativecheck" "$BASE" "$W/r5d-0.85.vjoverlay"
"$W/nativecheck" "$BASE" "$W/r5d-1.0.vjoverlay"
```

All 13 arm, projection, provenance and launcher/HTTP tests passed. The ten-lane HTTP test uses a protocol double and temporary loopback endpoint, not live inference. Existing standalone Nano MTP, request, lane,
GDP reference and GDP CPU wave64-emulator tests passed. The unmodified
thermal fixture still expects a lower pause threshold than the configured
guard; it failed three assertions. The larger unmodified fast-kernel simulator
did **not** pass here (host Clang cross-target lowering and missing CPU
`__umul24` shim). Production ROCm engine qualification, full-model teacher runs, actual
time-to-correct and the 8/10×250K swarm all remain local gates. No signoff,
merge, or change to the live rig is implied.
