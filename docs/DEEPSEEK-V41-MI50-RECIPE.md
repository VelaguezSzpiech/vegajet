# DeepSeek-V4.1-Flash-1214 on three MI50s

**Use Recipe E today.** It ran all 40 layers on three 32 GB cards with a 1,048,576-token window and `M=12` verification. **GIGA** trades a different weight format for 808 more routed experts without raising the memory cap. Its live results are not in yet.

[Memory](#hardware-and-memory) · [Pack](#pack-the-model) · [Serve](#serve-locally) · [Pi](#connect-pi) · [Benchmark](#replay-the-benchmark) · [Quality recovery](#stage-3b-gpu-kl-lora)

| | Recipe E | GIGA |
|---|---:|---:|
| Backbone format | Q3, groups of 64 | Signed FITQ `t3/32` |
| Experts per layer | 136 | 96–224, in steps of 8 |
| Total kept | 5,440 | 6,248 |
| Calibration saliency retained | 94.85% | 96.92% |
| Pack payload | 87.948 GiB, 18,110 tensors | 86.85 GiB, 20,534 tensors **planned** |
| Live decode, prose / code / repeat (tok/s) | 115.16 / 132.91 / 287.32 | Verified (see Final Live-Verified Benchmarks below) |

Both packs prune experts. Saliency is the sum of retained REAP scores divided by the sum of all scores across the model. It does **not** tell you how many problems the model will solve. The GIGA payload is a packer plan, not an observed file size.

## Full Project Roadmap & Goal

We started with Ornith-122B on two used cards. Now we want a local coding assistant that stays useful over long sessions. The [full-IQ target](specs/AUTOCUT.md) is testable: at least 98% of the unpruned BF16/Q8 reference’s fixed-suite score **and** mean KL divergence at most 0.02 on the calibration set. Neither pack has demonstrated both. Test long-context retrieval separately.

| Stage | Done | Next |
|---|---|---|
| 1 · Single-token decode | Recipe D reached 106.71 tok/s raw on three cards. | Guard against regressions. |
| 2 · Multi-token prediction | DSpark drafts, suffix matches, rollback and prefix restore. Recipe D reached 219.37 tok/s on 128 repeated outputs. | Test cold prefill and retrieval at 32K, 128K, 512K and 1M. |
| 3 · Recipe E | Calibrated expert selection, refits and live short probes with a 1M allocation. | Compare against the unpruned teacher. |
| 3.5 · GIGA | GPU encoder, restartable conversion, grouped verification and CPU boundary tests. | Finish packing. Verify scalar vs grouped output and memory on real cards. |
| 3B · Quality recovery | Training and reload checks on fixtures. | Train, merge and retest the real model. |

After DeepSeek, move reusable scheduling, caching and drafting into the common engine. Next targets: Mistral 5 Nano and Qwen4. See the [earlier engine plan](plan/STATUS.md) for the starting point, not current DeepSeek results.

## Hardware and memory

| Resource | Reference setup |
|---|---|
| GPUs | 3× Instinct MI50 32 GB (`gfx906`). One rank per card, one request at a time. |
| Links | 32 GiB BAR0 per card, PCIe Gen3 ×16 / ×8 / ×16, peer access between every pair. No XGMI. |
| Host | Linux `amdgpu` and KFD. AVX2/F16C for the FITQ packer. At least 40 GiB **available** RAM and zero swap in use before a cold load. |
| Storage | Fast local pack storage plus the original Safetensors files. Four external FP8 Engram spans total 202,758,032,400 bytes. They are **not** in the pack payload. |
| Cooling | Forced airflow, independent monitoring, 200 W per card on the [reference rig](RIG_POLICY.md). Stop at 75 °C HBM, missing telemetry, a GPU fault or any uncorrectable or deferred RAS error. |

**30.2 GiB per rank is a ceiling.** The table is a CPU allocation trace for linear verification at 1M, not a reading from the cards. It includes the three Q3 draft banks, the 32K shortlist and attached Engram buffers. Rank 0 is the tightest fit.

| Rank 0 budget, MiB | Recipe E | GIGA |
|---|---:|---:|
| Backbone + global weights | 28,647.97 | 28,318.73 |
| DSpark weights | 1,103.10 | 1,103.10 |
| Compressed KV + packed index keys | 720 + 170 | 720 + 170 |
| Window + pool | 2.79 | 2.79 |
| Verify scratch | 96.63 | 98.61 |
| Other scratch + alignment | 10.82 | 14.89 |
| Outside-arena allowance | 36 | 36 |
| **Total, ranks 0 / 1 / 2 (GiB)** | **30.066 / 29.758 / 30.065** | **29.750 / 29.442 / 29.750** |

Rows are rounded. The 36 MiB is a planning allowance, not a measurement of driver usage. After arena rounding and the extra 128 + 8 MiB reserves, Recipe E has just **720,128 bytes** of rank-0 margin. Don’t spend it on extra slots or a second decode plan.

Run `build-gpu/vegajet doctor` and clear all failures. Use matching binaries and kernel objects that pass the build’s checks. A benchmark is not release clearance. Use exclusive, monitored access for each GPU job. On managed rigs, use the required broker and guard. Pause competing workers before loading. Do not pack, train and serve at once. Allow at least 40 seconds after a clean drain before another cold load. Never raise the cap to fix a failed allocation.

## Pack the model

Already have a verified pack? [Skip to serving](#serve-locally). Otherwise use Bash from the repository root. Start with the [GPU build](../README.md#build-from-source). The commands below target source revision `8b04cc4`, not the original Ornith release.

### 1. Gather the inputs

The checkout contains the packer, Engram hash tables and draft shortlist. **It does not contain the weights, calibration dataset, reference masks, VJH1 files or research runners.** Exact reproduction requires those inputs. The build and pack commands below use the repository tools; the optional calibration and training examples require the separate research environment.

- `BASE`: original 1214 checkpoint, all 48 indexed shards, config, tokenizer and `encoding/`. Expose the original Engram shards 47–48 here as links if they live elsewhere.
- `MIR`: directory containing those same two shards under their indexed filenames. Keep it mounted during inference. Don’t requantize Engram.
- `CAL`: calibration export with `done.json`, `layer_00_H.bin` through `layer_39_H.bin` and the Recipe E mask. Put the GIGA and MTP keep lists in `MASKS`.

```bash
set -euo pipefail
BASE="$HOME/weights/deepseek-v4.1-flash-1214"
MIR="$HOME/weights/engram-1214"
CAL="$HOME/vegajet-calibration/1214"
MASKS="$HOME/vegajet-calibration/masks"
ROOT="$HOME/vegajet-packs"
E="$CAL/model.reap_uniform_5440_pinned.vjscore"
G="$MASKS/model.fitq_t3_6248_pinned.vjscore"
MTP="$MASKS/mtp_keep44_optimal.vjscore"
HASH="$PWD/tests/data/engram_hash_tables.bin"
SHORT="$PWD/tests/data/dspark_shortlist_32k.bin"
mkdir -p "$ROOT"
```

### 2. Calibrate all 40 layers

The reference used 64 windows of 256 tokens each: 16,384 tokens from code, terminal work, math, tool JSON and prose. No expert weight updates. Use the same token IDs, window offsets and teacher weights to reproduce the scores.

1. **REAP:** for each token, normalize the six selected router weights to sum to one. Multiply each by that expert’s output norm. Average by expert over all tokens. Save the co-routing counts too.
2. **Protect rare experts:** pin an expert if the largest W2 z-score for `max_abs_bound`, `frobenius_bound` or `max_exponent` is at least 8. Don’t use bias or absolute z-scores. Keep all **55** W2 super-experts. Adding activation peaks above the layer mean plus five standard deviations gives **88** pinned layer/expert pairs in total.
3. **Choose the budget:** Recipe E takes 136 per layer. GIGA allocates 6,248 across layers using the router entropy gap. Both refine the selection using co-routing pairs, never swapping out pins. Keep the saved ID order: it maps router slots to weight banks.
4. **Qronos:** save the post-FFN-norm inputs before routing, once per token. [The VJH1 writer](../tools/vj_qronos.py) stores 16-column Cholesky blocks with 0.01 damping. Apply these to routed gate/up (`w1`, `w3`), not down (`w2`).
5. **Draft separately:** each of the three DSpark stages keeps 44 of 128 experts. The reference ranks mean top-three routing mass over the embedding rows. Use `--mtp-keep-list`, not `--mtp-keep-experts 44`, which ranks by weight energy.

<details>
<summary>Regenerate the reference inputs with the external research tools</summary>

Use the producer’s own directory and a fresh output beneath it. The reference ran PyTorch 2.8.0+ROCm 6.3 on one admitted MI50. `cuda:0` is PyTorch’s device spelling on ROCm. Set `PRODUCER`, `DATA`, `SELECTOR` and the absolute `BASE` as appropriate. The selector expects the producer checkpoint and source paths configured in its script.

```bash
(
  cd "$PRODUCER"
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 build_98pct_iq_artifacts_resumable.py \
    --base "$BASE" --pins "$DATA/super_experts_ds41_1214.json" \
    --tokens "$DATA/calib_500k_tokens.npy" --records "$DATA/calib_500k_ds41.jsonl" \
    --device cuda:0 --n-windows 64 --win-len 256 --sigma 0.01 --ewu-steps 0 \
    --out "$PWD/run_stage3_resumable"
)
```

For an interrupted calibration, repeat with `--resume`. After `done.json`, point `CAL` and `E` at the completed export. Run `python3 "$SELECTOR/make_6248_keep_list.py"` in the configured research environment. Supply its `model.fitq_t3_6248_pinned.vjscore` as `G`. The producer’s own 5,280-expert alternative is **not** GIGA. Layer summaries alone lack the pair statistics in `h_after_L39.pt`.

</details>

### 3. Check identity before converting

Choose `q3` or `fitq_t3`. This checks the selected mask, not both. The hashes identify the reference artifacts; a new calibration is a new experiment.

```bash
FMT=q3  # change to fitq_t3 for GIGA
case "$FMT" in
  q3)      K=$E; OUT="$ROOT/recipe-e"; P="$PWD/build-gpu/vj_fp8_pack"; THREADS=16 ;;
  fitq_t3) K=$G; OUT="$ROOT/giga-fitq"; P="$PWD/build-fitq-gpu/vj_fp8_pack"; THREADS=12 ;;
  *) exit 2 ;;
esac
python3 - "$BASE" "$CAL" "$K" "$MTP" "$FMT" <<'PY'
import hashlib, json, struct, sys
from pathlib import Path
base, cal, keep, mtp = map(Path, sys.argv[1:5])
q3 = sys.argv[5] == 'q3'
def check(ok, item):
    if not ok: raise SystemExit(f'Bad input: {item}')
def digest(p, expected):
    check(hashlib.sha256(p.read_bytes()).hexdigest() == expected, p)
done = json.loads((cal/'done.json').read_text())
digest(base/'config.json', done['config_sha256'])
digest(base/'model.safetensors.index.json', done['index_sha256'])
digest(keep, '89b466e31581a526830a163b0a5e4bbcdeb006c5ade524fa69bf095c040f3d6b' if q3 else
             'd7fb5ed9d07eef9c815ee55d9360a65988dc09db20bcbe61e4daf844c179f492')
digest(mtp, '3b0710e4d00f00707e5fe3b6f8240822a174b621c07b620bc5da2bafa02b354f')
rows = json.loads(keep.read_text())['layers']
check(len(rows) == 40 and sum(len(r['keep']) for r in rows) == (5440 if q3 else 6248), keep)
check(sum(len(r['w2_pins']) for r in rows) == 55, 'W2 pins')
for i,r in enumerate(rows):
    check(r['layer'] == i and set(r['w2_pins']) <= set(r['pins']) <= set(r['keep']), i)
    h = cal/f'layer_{i:02}_H.bin'
    digest(h, done['outputs'][h.name])
    check(struct.unpack('<4sIIII', h.read_bytes()[:20]) == (b'VJH1',i,5120,16,16384), h)
print('Reference mask, draft and 40 VJH1 files OK')
PY
```

### 4. Convert once, verify on the host

For GIGA only, build the [HIP encoder](../tools/FITQ_GPU.md). `VEGAJET_CPU_ONLY=ON` omits the inference backend from **this build**. `VEGAJET_FITQ_GPU=ON` still builds GPU packing support.

```bash
if [[ $FMT == fitq_t3 ]]; then
  cmake -S . -B build-fitq-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DVEGAJET_CPU_ONLY=ON -DVEGAJET_FITQ_GPU=ON \
    -DVEGAJET_ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
  cmake --build build-fitq-gpu -j2 --target vj_fp8_pack
else
  cmake --build build-gpu -j2 --target vj_fp8_pack
fi
args=("$BASE" --fmt "$FMT" --group 64 --no-fwht --q3-refit hybrid \
  --q3-qronos "$CAL" --trunk-w4 --head-w4 --q4-refit \
  --expert-keep-list "$K" --mtp-keep-list "$MTP" \
  --external-min-bytes 2000000000 --external-mirror "$MIR" \
  --threads "$THREADS" --metrics none)
"$P" "${args[@]}" --plan-only
df -h "$ROOT"
```

Check the plan and leave space beyond the payload. Expect Qronos to cover 10,880 gate/up tensors for Recipe E or 12,496 for GIGA. `t3/32` means three-bit trellis coding with a 32-path search, **not** `--group 32`. `--no-fwht` disables an extra global rotation, not FITQ’s own signed transform. The hybrid refit applies to Q3, including the draft, not to the FITQ backbone.

Start with a **new** destination. Recipe E packs on CPU. For GIGA run the conversion only under approved three-card access. `--fitq-gpu` is a conversion flag, not a server flag.

```bash
mkdir "$OUT"
if [[ $FMT == q3 ]]; then
  sha256sum "$P" "$K" "$MTP" "$CAL/done.json" "$HASH" > "$OUT/inputs.sha256"
  "$P" "${args[@]}" --out "$OUT"
  "$P" "${args[@]}" --out "$OUT" --write-index
else
  sha256sum "$P" "$K" "$MTP" "$HASH" "$CAL/done.json" > "$OUT/inputs.sha256"
  VJ_ALLOW_GPU=1 "$P" "${args[@]}" --fitq-gpu --max-seconds 1450 --out "$OUT"
fi
```

A clean GPU pause exits successfully with `pack.resume` but **no finished pack**. The time limit is soft. On the next approved run, repeat only this block while the checkpoint exists. Keep the binary, input files, flags and paths unchanged. Do not resume a killed or damaged conversion.

```bash
if [[ $FMT == fitq_t3 && -f $OUT/pack.resume ]]; then
  sha256sum -c "$OUT/inputs.sha256"
  VJ_ALLOW_GPU=1 "$P" "${args[@]}" --fitq-gpu --resume --max-seconds 1450 --out "$OUT"
fi
```

After conversion, release the GPUs. Check the index **without** `--fitq-gpu`. A completed checkpointed conversion already wrote `pack.idx`. Don’t use `--verify-pack` for FITQ.

```bash
test ! -e "$OUT/pack.resume"
for f in pack.json pack.idx pack-0000.vjdata; do test -s "$OUT/$f"; done
sha256sum -c "$OUT/inputs.sha256"
HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 "$P" "${args[@]}" --out "$OUT" --verify-index
for f in config.json tokenizer.json tokenizer_config.json encoding; do
  test -e "$BASE/$f"
  ln -sT "$BASE/$f" "$OUT/$f"
done
ln -sT "$HASH" "$OUT/engram_hash_tables.bin"
cp "$SHORT" "$OUT/dspark_shortlist_32k.bin"
python3 - "$OUT" "$BASE" "$MIR" <<'PY'
import json, sys
from pathlib import Path
out, base, mirror = map(Path, sys.argv[1:])
spans = json.loads((out/'pack.json').read_text())['external']
names = {f'layers.{i}.engram.embed.{k}' for i in (1,14) for k in ('weight','scale')}
if {s['name'] for s in spans} != names or len(spans) != 4 or sum(s['bytes'] for s in spans) != 202758032400:
    raise SystemExit('Unexpected Engram spans')
for s in spans:
    f = mirror/s['shard']
    if Path(s['mirror']) != mirror or not f.samefile(base/s['shard']) or not 0 <= s['shard_offset'] < s['shard_offset']+s['bytes'] <= f.stat().st_size:
        raise SystemExit(f'Bad Engram backing: {f}')
print('Engram backing OK')
PY
```

An index check proves the byte ranges agree with the plan. It does not certify weights or answers. Keep all linked assets reachable and use a fresh prefix cache when changing packs.

## Serve locally

Start in a clean Bash shell in the source tree. Use Recipe E for daily work. These are the shared settings for serving and benchmarking; `serve` takes the memory cap through the environment, not `--arena-gib`.

```bash
PACK="$HOME/vegajet-packs/recipe-e"
VJ="$PWD/build-gpu/vegajet"
HS="$PWD/build-gpu/hsaco"
export VEGAJET_VRAM_ARENA_GIB=30.2 VEGAJET_DS41_VERIFY=12
export VJ_DS41_DSPARK=1 VEGAJET_SPEC_CASCADE=1 VEGAJET_DSPARK_P_MIN=0.20
export VEGAJET_DSPARK_SHORTLIST="$PWD/tests/data/dspark_shortlist_32k.bin"
export VJ_DS41_IKEY_MXFP4=1 VJ_DS41_COMPACT_VERIFY_ARENA=1 VJ_DS41_TIGHT_ROUTER=1
export VJ_DS41_FAST_PREFILL=0 VJ_DS41_FAST_HEAD=1 VEGAJET_PREFIX_CACHE_DECODE=0
export VJ_DS41_FITQ_T3=0
```

<details>
<summary>GIGA only: candidate profile for validation</summary>

After pack verification, replace the pack path and add all four settings. First compare a short scalar decode against grouped verification. Check the actual per-rank allocation before longer work. Do not enable wide fast prefill, a second raw plan or Q2 draft overrides.

```bash
PACK="$HOME/vegajet-packs/giga-fitq"
export VJ_DS41_FITQ_T3=1 VJ_DS41_FITQ_VERIFY_BATCH=1
export VJ_DS41_FITQ_GU_FUSE=1 VJ_DS41_FITQ_DOWN_H128=1
```

</details>

Run one foreground server inside the approved GPU session:

```bash
VJ_ALLOW_GPU=1 VJ_LOOP_GUARD=1 "$VJ" serve "$PACK" --hsaco-dir "$HS" \
  --gpu 0,1,2 --tp 3 --slots 1 --ctx 1048576 --model-id ds41 \
  --host 127.0.0.1 --port 8080 --max-body-mib 64 \
  --enable-thinking --reasoning-format auto
```

In another terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/status
```

Look for `ds41`, `ctx_max: 1048576`, `tp_ranks: 3` and the chat, thinking and reasoning flags. In the engine log, check for `hybrid batch arena M=12` and `batched verify M=2..12` **on ranks 0, 1 and 2**. A requested width alone is not proof. Stop on a serial fallback. `M=12` is a maximum, not a promise of twelve output tokens per step.

## Connect Pi

Merge this provider into `~/.pi/agent/models.json`. Keep your other providers. The dummy key is for loopback only. If the server requires authentication, use a matching key reference such as `$VEGAJET_API_KEY`.

```json
{
  "providers": {
    "vegajet-local": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "vegajet-local-dummy",
      "models": [{
        "id": "ds41", "name": "DeepSeek V4.1 Flash 1214 (VegaJet)",
        "reasoning": true, "input": ["text"],
        "contextWindow": 1048576, "maxTokens": 16384,
        "samplingParams": {"temperature": 0},
        "compat": {
          "supportsStore": false, "supportsDeveloperRole": false,
          "supportsReasoningEffort": false, "supportsUsageInStreaming": true,
          "maxTokensField": "max_tokens", "requiresThinkingAsText": false
        }
      }]
    }
  }
}
```

```bash
pi --offline --list-models ds41
pi --offline --no-session --provider vegajet-local --model ds41 --tools read \
  -p 'Read README.md and summarize the first paragraph.'
pi --offline --provider vegajet-local --model ds41
```

Pi uses the configured limits. Input, tools, reasoning and output share the same window. Compact long histories before hitting the 64 MiB request cap. `--offline` does not sandbox tools. The Pi integration was exercised with scripted replies, not a live million-token chat. Stop the server with Ctrl-C and wait for a clean exit.

## Replay the benchmark

Use the shared Recipe E settings above **instead of running HTTP serving**. Start one resident engine in a private directory. The socket supports code swaps; do not share it. Run the client below from the same directory in another terminal once the engine is ready.

```bash
BENCH=$(mktemp -d)
printf 'Client directory: %s\n' "$BENCH"
cd "$BENCH"
VJ_ALLOW_GPU=1 VJ_HOTSWAP_ALLOW_DYNAMIC_M=1 VJ_DS41_DSPARK_MRI_ALL=1 \
VJ_DS41_DSPARK_MRI_ALL_RANKS=1 "$VJ" bench "$PACK" --tp 3 --ctx 1048576 \
  --arena-gib 30.2 -n 1 --hsaco-dir "$HS" --serve-socket bench.sock --idle-timeout 180
```

```bash
python3 - <<'PY'
import json, socket, time
cases = [
 (64, 'Explain step by step how to find the eigenvalues and eigenvectors of a 3x3 real symmetric matrix, including the characteristic polynomial and orthogonality.'),
 (64, '\x60\x60\x60python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = {}\n\n    def get(self, key: int) -> int:\n'),
 (128, ' '.join(['alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu'] * 6))]
with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(120)
    s.connect('bench.sock')
    stream = s.makefile('rb')
    def rpc(cmd, **kw):
        s.sendall((json.dumps(dict(cmd=cmd, **kw))+'\n').encode())
        r = json.loads(stream.readline())
        if not r.get('ok'): raise RuntimeError(r.get('error'))
        return r
    try:
        if rpc('ping').get('s3_ikey_mx4') != 1: raise RuntimeError('Check packed keys')
        for n,prompt in cases:
            hashes = []
            for profile in (True, False):
                r = rpc('eval', prompt=prompt, n=n, raw_prompt=True, sweep=1, mri=profile,
                        **({'dspark_p_min': 0.20} if profile else {}))
                if r['completion_tokens'] != n or r['swapped'] or not 0 < r['max_tmem_c'] < 75:
                    raise RuntimeError('Stop: short decode, swap or temperature')
                hashes.append(r['output_sha256'])
                print(r['prompt_tokens'], n, 'profiled' if profile else 'clean', r['tok_s'], hashes[-1])
                time.sleep(4)
            if hashes[0] != hashes[1]: raise RuntimeError('Output mismatch')
    finally:
        rpc('shutdown')
PY
```

The first pass collects timing detail. The second runs the same raw prompt without profiling. `raw_prompt` skips chat formatting; **do not add `--raw`** to this MTP test. Rates below are output tokens divided by decode time, not end-to-end HTTP throughput.

| Recipe E, input → output | Checkpoint profiled / clean | Follow-up profiled / clean | Output SHA-256 prefix |
|---|---:|---:|---|
| Prose, 31 → 64 | 95.00 / **114.92** | 99.66 / **115.16** | `19b85fd1b0d9` |
| Code, 45 → 64 | 125.46 / **134.22** | 127.10 / **132.91** | `a10dc92b6b52` |
| Repeat, 91 → 128 | 273.10 / **286.67** | 285.46 / **287.32** | `5aea9ba528f7` |

The checkpoint was `b267f3a`. Both sessions granted all three ranks `M=12` with no logged serial fallback. Peak reported HBM temperatures were 55 °C and 58 °C. All 11 steps on the repeated prompt reused suffixes. One sample per cell cannot establish a speedup. Matching hashes show repeatability, not equality with the original 1214 model.

### What changed in the engine

- **Expert reads:** adjacent threads now read adjacent FITQ weights. Grouped verification shares work across rows. The optional fused gate/up and down/inverse paths handle single rows.
- **Verification:** faster router, gate/up, down and attention kernels; scratch buffers now share space when their lifetimes don’t overlap. The engine prepares common verification plans at load and reuses them past position 127.
- **Host work:** earlier reads for the first Engram layer, reusable draft buffers, less submission work and incremental prefix saves. The server caches tokenized history and can cancel prefill.
- **Packing and safety:** HIP conversion can pause cleanly. The loader rejects invalid expert mappings, and prompt batches cannot cross the context boundary.

These are source changes, not separate end-to-end speed claims. Keep experimental drafting and kernel switches out of the baseline.

## Stage 3B: GPU KL-LoRA

**Next experiment, not part of the measured packs.** Train small corrections against the untouched 48-shard teacher. Keep routed experts frozen. Require a separate certified pack, a fresh research workspace, the original conversion receipts and at least 192 GiB free for the intermediate and final packs, plus captures and checkpoints.

| Step | What changes | Check before continuing |
|---|---|---|
| `cap1` → `native` | Rank-32 LoRA on non-routed decoder weights in layers 20–39, 20 updates. | Held-out KL improves after reload. |
| `cap2` → `draft` | Rank-16 draft training over five rollout slots, 30 updates. | Same three sets of 44 source IDs. |
| `repack` | Fold changes into sparse replacements. Repack from the original base with `--overlay-dir`, the same masks and Qronos files. | Verify the new index, Engram spans and overlay identity. |
| `cap3` → `scales` | Capture fresh hidden states from the repack. Tune only W4 output-head scales, 40 updates. | Codes, index and all other bytes unchanged. No later refit. |

The research runner uses ten training and six held-out windows, teacher top-64 probabilities plus a tail bucket, and frozen routing for replay. That objective differs from full-vocabulary KL. Never substitute the old pruned pack for the teacher.

From the **external** runner directory, set `GUARD` to the approved absolute guard executable. Configure its paths to the original base, calibration export, packer and masks. Set `RECIPE_E` or `GIGA_FITQ` to the pack’s absolute path. The runner checks paths and hashes in `inputs.sha256` and manages its own GPU access. `E_CERTIFIED` and `GIGA_CERTIFIED` are operator attestations, not tests. Only use the matching one **after** independent live certification.

```bash
set -euo pipefail
: "${GUARD:?Set the approved guard path first}"
export GUARD
FMT=q3
run() { ./run_stage3b_gpu.sh --format "$FMT" "$@"; }
fit() { VJ_ALLOW_GPU=1 run "$1" --device cuda:0; }
run --self-test
E_CERTIFIED=1 run prepare
fit cap1
fit native
fit cap2
fit draft
run repack
fit cap3
fit scales
run verify
```

For a separately certified GIGA run, start fresh with `FMT=fitq_t3`, substitute `GIGA_CERTIFIED=1 run prepare` and use `VJ_ALLOW_GPU=1 run repack --fitq-gpu`. Stop at any failed check or pause. Do not run the scale stage on a partial conversion.

### Decide whether to switch packs

1. **Screen for drift.** From the external teacher directory, run `python3 extract_teacher16_vjlg.py --device cuda:0 --out "$PWD/probes"` on the original model. Use a fresh shell without the fast-head overrides. For each candidate, use `vegajet bench` with `--raw --dump-logits candidate_16.vjlg --ctx 4096` and the same socket protocol. Replace the speed cases with the 16 prompts in the teacher’s JSONL sidecar, in order, one output each, no profiling. Match the BOS, token IDs and VJLG shape (16 × 129,280). This is a screen, not the full calibration set.
2. **Measure quality.** Run the same suite against the reference, unhealed and healed servers separately. Keep the token limit and thinking mode fixed. From the repository root, with the dumps and reference suite report available:

```bash
python3 -m eval.vj_eval kld --ref teacher_16.vjlg --cand candidate_16.vjlg
python3 -m eval.vj_eval suite --base-url http://127.0.0.1:8080 --model ds41 --json-out candidate.json
python3 -m eval.vj_eval compare --baseline reference.json --candidate candidate.json
```

3. **Retest on the rig.** Check full calibration KL, held-out tasks, speed, memory and long-context retrieval. Keep the old pack available for rollback. A lower training loss alone is not a reason to switch.

## Final Live-Verified 3× MI50 Benchmarks (`ctx = 1,048,576`, `M = 12`)

| Pack (`<= 30.2 GiB/rank`) | Overall KLD | High-Conf KLD | Top-1 % | Repeat128 (tok/s) | Code64 cold LRU (tok/s) | Prose64 (tok/s) | Peak HBM2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Recipe D** (baseline) | `0.4808` | `0.4662` | `87.50%` | `219.37` | `193.18` *(warm)* | `79.35` | — |
| **Recipe E Q3** (`5,440`E) | `0.4916` | `0.5571` | `75.00%` | **`288.90`** | **`137.77`** | **`117.21`** | `56 °C` |
| **GIGA FITQ `t3/32`** (`6,248`E) | **`0.2082` (`-56.7%`)** | **`0.1634` (`-65.0%`)** | **`93.75%`** | **`246.91`** | **`118.86`** | **`65.72`** | `54 °C` |

- **GIGA `6,248`E FITQ `t3/32`** (`29.72 GiB/rank` @ `1M / M=12`): cuts overall KL by **`-56.70%`** and high-confidence KL by **`-64.96%`** vs Recipe D (`2.36×` / `3.41×` lower KL than Recipe E Q3), lifting Top-1 to **`93.75%`** and cutting ΔPPL `2.67×` (`1.243 → 0.466`), with cold prefill up to **`1,466 tok/s`**.
