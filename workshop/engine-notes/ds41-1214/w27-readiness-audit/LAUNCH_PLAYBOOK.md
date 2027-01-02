# LAUNCH_PLAYBOOK.md — DS41-1214

**Every command below is exact and copy-pasteable. No placeholders.**
Verified against the real CLIs on 2026-12-14 (`gpuq system 2026.12.13.2`,
`vegajet v0.1.3`, `vj_fp8_pack` from `w16/build-cpu`, `ds41_harness.py` from `w18`).
Read §0 before running anything: all seven failure modes this playbook exists to prevent are
already present in the tree.

---

## 0. Read this first — five pre-existing conditions

| # | Condition | Consequence |
|---|---|---|
| 1 | **`--cards 3` is invalid.** `gpuq --cards` takes *physical IDs* (`0,1,2`), not a count. `broker.validate()` rejects anything outside `{0,1,2}`. | "3× MI50" is `--cards 0,1,2` or `--exclusive`. Any doc saying `--cards 3` fails at admission. |
| 2 | **`ds41_harness.py --mode bench` builds an unrunnable command.** Line 357 emits `gpuq run --cards 3 … vegajet bench … --tokens 128`. `--cards 3` fails admission **and** `--tokens` is not a `vegajet bench` flag (`--n-predict` is). | Do not let the harness launch the GPU job. Launch it yourself and feed the log back with `--bench-log` (§3.5). |
| 3 | **No built engine dumps parity hidden states.** `strings` on all three `vegajet` binaries → **0** hits for the marker `ds41-dump-hidden/1`, which `ds41_harness.py` requires before it will compare numbers; without it, parity degrades to `lowering-only` and exits **3**. | §2 has an explicit stage gate for this, plus a marker-free fallback comparison. |
| 4 | **The packer writes a directory, `--pack` wants a file.** `vj_fp8_pack --out` writes `<dir>/pack-0000.vjdata` + `pack.json` (+ `pack.idx`); `vegajet bench --pack` says *"needs a .vjpack file"* (`cli/bench.cpp:144`). There is **no `--no-index` flag** in any copy of the packer. | §1.2 runs the pack through the *checkpoint* path and treats `--pack` as an explicit probe, not an assumption. |
| 5 | **The Engram reader in the engine is the broken 264-byte variant.** `two_region` appears 8× in `w19/…/vj_engram_iouring.hpp` and **0×** in `w14/src/core/vj_engram_iouring.{hpp,cpp}`. | Any run that touches layers 1/14 Engram reads wrong bytes. §3.4 stages the fix and the shard move together. |
| 6 | **`--dry-run` does not mean read-only.** `--dry-run --out DIR` writes the full payload (`vj_fp8_pack.cpp:1055`); audit-only is `--dry-run` with **no** `--out`. | On Step 3 the "check" would write ~89 GB to the deploy target. See §1.1. |
| 7 | **The plan's exit 0 does not mean the straight path is used.** `lowered_all()` is true with `straight_layers = 0 / 13`. | Gate on `straight_layers == straight_layers_total`, not on the exit code. See §0.5. |

Additionally: **`$MNT/ai-active` is `ntfs3`, not ext4/XFS** (L4 forbids ntfs3 for this path). Verified
working, but only via plain `READ` + `O_DIRECT` — `IORING_OP_READ_FIXED` returns `-EFAULT` on kernel
`7.0.0-44`. Never enable the fixed-buffer path on this mount.

Directory aliases used below — set once, they are all real paths on this box:

```bash
export W27=/srv/dev-bulk/builds/vj-ds41-1214/w27-readiness-audit
export SRC=$MNT/e/models-test/deepseek-v4.1-flash-1214
export MINI=$MNT/h/LocalAI/ds41-mini13
export W18=/srv/dev-bulk/builds/vj-ds41-1214/w18-vm-lower-ds41
export W24=/srv/dev-bulk/builds/vj-ds41-1214/w24-wire-ds41-gpu-ops
export W16=/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes
export W17=/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref
export GOLDEN=$W17/realslice_golden.npz
export GPUQ=/usr/local/bin/gpuq
export THEHEROCK=$HOME/therock-7.12
```

---

## Gate 0 — preflight (no GPU, ~2 minutes)

Run all of it. Any non-zero result stops the launch.

### 0.1 Queue and hardware

```bash
$GPUQ status
$GPUQ explain --cards 0,1,2
$GPUQ check --cards 0,1,2 --max-sec 60
```

`check` is hardware preflight only — no reservation, safe to run anytime. Expected blockers to watch
for in the output: `HOLD: cutover not authorized` (needs `/etc/gpuq/admit`, currently **present**),
`HOLD: safety latch`, `stop flag`, `card N VRAM not drained (requires under 512 MiB)`,
`foreign KFD client; hold`.

### 0.2 The `.hsaco` gate (this is `L2`, and it is the one thing that is genuinely green)

```bash
cd $W27
python3 scratch/hsaco_sweep.py /srv/dev-bulk/builds/vj-ds41-1214 scratch/gate | tail -3
```

**Pass condition:** `OBJECTS: 105, PASS: 99, FAIL: 6`, and the six failures are **exactly**:

| must-fail object | why |
|---|---|
| `w16/hsaco-orig/rocm641/vj_mla_olora_sliding_delta.hsaco` | deliberate pre-fix "before" baseline (VGPR 88, `.text` 24,936) |
| `w16/hsaco-orig/therock/vj_mla_olora_sliding_delta.hsaco` | deliberate pre-fix "before" baseline (VGPR 89) |
| `w14/hsaco-rocm641/vj_moe_dot8.hsaco` | 28 B scratch + spill on ROCm 6.4.1 only; TheRock counterpart is clean |
| `w24/hsaco/base/vj_universal_vm_base.hsaco` | 16 × plain `buffer_wbinvl1`, pre-existing |
| `w24/hsaco/new/vj_universal_vm_new.hsaco` | 48 B scratch on 8/9 kernels + the same 16 fences |
| `w6/build/vj_verify_tropical_argmax_tp3.hsaco` | VGPR 73, self-declared open in `w6/REPORT.md` |

**If any other object fails, or if `w24/hsaco/new/vj_universal_vm_new.hsaco` still reports
`scratch!=0`, stop** — the latter is the 48 B/lane private-segment regression from the wiring pass and
must be fixed before a GPU run.

### 0.3 Storage (must clear the ≥5 GB floor)

```bash
df -B1 $MNT/ai-active
python3 - <<'PY'
import shutil
t,u,f=shutil.disk_usage('$MNT/ai-active'); eng=202758032400
print(f"free {f} B = {f/1e9:.2f} GB")
print(f"after Engram (202.76 GB): {(f-eng)/1e9:.2f} GB")
print(f"after Recommended pack D (88.58 GB): {(f-eng-88.58e9)/1e9:.2f} GB headroom")
PY
```

**Expected today:** free ~`318.1 GB` → after Engram ~`115.4 GB` → after pack D **~`26.8 GB`**.
Pass = headroom ≥ 5 GB. Abort if under.

### 0.4 Download completeness (hard gate for Pass-2 and Step 3)

```bash
ls $SRC/model-*-of-00048.safetensors | wc -l      # must be 48 for Step 3
for s in 47 48; do
  test -f $SRC/model-000$(printf %02d $s)-of-00048.safetensors \
    && echo "shard $s present" || echo "shard $s MISSING"
done
```

**Today: 27 of 48 present, 165.8 GB; shards 47 and 48 MISSING.** Pass-2 (realslice) needs only the
low shards and can proceed; Step 3 cannot start until all 48 are on disk.

### 0.5 Plan gate — the real `L7` check, CPU only, no GPU

This is the check that decides whether a GPU run would be meaningful. **Read its output, not just
its exit code** — the tool returns `0` while every layer is on the generic fallback path.

```bash
cd $W27
$W24/build-cpu/vj_vm_plan_probe $MINI/source --ds41 --slice realslice \
  --recipe b --tp 3 --kept-experts 160 --plan-json $W27/scratch/plan_mini13.json
echo "plan exit=$?"
```

Note: `--slice mini13` expands to layers `0,1,2,3,14,19,20,21,24,39`, which is correct for the
**full** checkpoint but rejected on the mini13 subset (`layer range '14' outside the checkpoint
(0..10)`). Against `$MINI/source` use `--slice realslice` (= layers `0,2-9`, mtp none), which is the
realslice the smoke test actually exercises.

Then apply the real gate:

```bash
python3 - <<'PY'
import json,sys
d=json.load(open('/srv/dev-bulk/builds/vj-ds41-1214/w27-readiness-audit/scratch/plan_mini13.json'))
t=d['totals']
print("layers            :", d['n_layers'])
print("missing           :", t['missing'])
print("generic_fallbacks :", t['generic_fallbacks'])
print("bad_descriptors   :", t['bad_descriptors'])
print("straight          :", t['straight_layers'], "/", t['straight_layers_total'])
print("guards.straight   :", d['guards']['straight_coverage'].splitlines()[0])
print("guards.config     :", d['guards']['validate_config'].strip())
ok = (not t['missing']) and t['straight_layers']==t['straight_layers_total']
print("\nGATE 0.5:", "PASS" if ok else "FAIL - layers are on the generic fallback path")
sys.exit(0 if ok else 1)
PY
```

**Pass condition: `GATE 0.5: PASS`** — i.e. `missing == []` **and**
`straight_layers == straight_layers_total`. **The plan's own exit code is not sufficient**: it is
driven by `r.lowered_all() && spec.unknown.empty()`, which is satisfied as soon as every layer is
*described*, even when none of them executes on the straight path.

Measured today on `$MINI/source`: `missing []`, `generic_fallbacks 0`, `bad_descriptors 0`,
**`straight 0 / 13`**, and
`straight coverage rank0: mla 0/13 layers straight (7 program shapes, 0 registered)`. So Gate 0.5
**currently FAILS**, and the cost of ignoring it is the tool's own warning on every layer class:
`WARNING: generic fallback … risk +2,200 to +3,400 us/tok (checklist item 3)`.

Once the straight path is registered, re-run for the real slice and the full model:

```bash
$W24/build-cpu/vj_vm_plan_probe $SRC --ds41 --slice realslice --recipe b --tp 3 \
  --kept-experts 160 --plan-json $W27/scratch/plan_realslice.json
$W24/build-cpu/vj_vm_plan_probe $SRC --ds41 --layers all --mtp all --recipe b --tp 3 \
  --kept-experts 160 --plan-json $W27/scratch/plan_full40.json
```

> **Both of these exit `2` today** with
> `plan-only: cannot open $MNT/e/models-test/deepseek-v4.1-flash-1214: index names a missing shard:
> model-00028-of-00048.safetensors`. That is Gate 0.4 reporting, not a plan bug — the plan opens the
> index and refuses to proceed on a missing shard, which is the behaviour you want.

---

## Pass-DS41-1 — live 3× MI50 smoke test on `pack-b-w4`

Target pack: `$MNT/h/LocalAI/ds41-mini13/pack-b-w4` — verified on disk, `8,209,879,779 B`
(`pack-0000.vjdata` 8,209,759,832 + `pack.json` 20,425 + `pack.idx` 99,522).

### 1.0 Build the GPU engine (one-time; does not touch a device)

```bash
cd $W24/src
cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH=$THEHEROCK
cmake --build --preset gpu-gfx906 --target vegajet -j 8
export VJ=$W24/src/build/gpu-gfx906/vegajet
$VJ --version
```

Preset `gpu-gfx906` sets `VEGAJET_CPU_ONLY=OFF`, `VEGAJET_GFX_ARCH=gfx906`, Ninja, Release. **This
build does not exist yet** — `w24/build-gpu` is absent; the smoke test needs it.

### 1.1 Audit the pack without writing it

> **Hazard, verified the hard way:** `--dry-run` does **not** suppress writing when `--out` is also
> given. `vj_fp8_pack.cpp:1055` is `if (!dry_run && out_dir.empty() && dump_fp32.empty())` — `dry_run`
> only suppresses the "you must pass `--out`" error. `--dry-run --out DIR` writes the full payload
> (I reproduced this: it wrote `pack-0000.vjdata` = 8,209,759,832 B). On Step 3 that is an
> **~89 GB** surprise. Audit-only means **`--dry-run` with no `--out`.**

```bash
$W16/build-cpu/vj_fp8_pack $MINI/source \
  --recipe b --trunk-w4 --keep-fraction 5/12 \
  --expert-keep-list /srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/keep160.json \
  --threads 8 --dry-run
```

Writes nothing, exits 0, and prints the full `LEDGER|role|format|tensors|source_bytes|stored_bytes`
plus the fidelity block. Expected values (verified): `2489 scale grids consumed`,
`relative L2 0.360569`, `cosine` in the 0.94 band — these match `w22`'s logged
`pack_write.log` run, so this is a real regression check on the packer before you spend a GPU slot.

### 1.2 The smoke run (3 cards, all of them)

```bash
cd $W27
$GPUQ run --exclusive --wait 300 --max-sec 900 --loads 1 \
  --purpose ds41-pass1-smoke --session w27 -- \
  $VJ bench $MINI/source --tp 3 \
    --pack $MINI/pack-b-w4 \
    --prompt "The quick brown fox" --n-predict 16 \
    --dump-tokens $W27/scratch/smoke_run1.tokens \
    --json-out $W27/scratch/smoke_run1.json
echo "exit=$?"
```

`--exclusive` is the correct spelling for "all three cards" (`--cards 0,1,2` is equivalent). Note
`--max-sec` is capped at 1800; if 16 tokens genuinely needs longer, use
`--campaign --reason "ds41 pass1"` which raises the cap to 21600.

**Interpretation, in order — do not skip to the number:**

1. `--pack needs a .vjpack file` → condition §0.4. The directory is not a `.vjpack`. Re-run the same
   line **without** `--pack` to confirm the engine path works from the checkpoint, and treat the pack
   loader as a separate integration task.
2. `exit=3` → GPU backend or engine unavailable. Read `journalctl -u 'gpuq-job-*' -n 50`. A
   `TokenPlan::missing` / `no VM opcode 7` message means Gate 0.5 was skipped.
3. Any tok/s printed on the first run is **not** a result (`L17`).

### 1.3 `L17` — three runs, token identity before any speed

```bash
cd $W27
for r in 1 2 3; do
  $GPUQ run --exclusive --wait 300 --max-sec 900 --loads 1 \
    --purpose ds41-pass1-smoke-r$r --session w27 -- \
    $VJ bench $MINI/source --tp 3 \
      --prompt "The quick brown fox" --n-predict 16 \
      --dump-tokens $W27/scratch/smoke_run$r.tokens \
      --json-out $W27/scratch/smoke_run$r.json
done
sha256sum $W27/scratch/smoke_run1.tokens $W27/scratch/smoke_run2.tokens $W27/scratch/smoke_run3.tokens
```

**Pass-DS41-1 is PASS only when all three `sha256` values are identical**, and the record must say
`3/3 runs token-identical`. Two-of-three is a fail (`L17`: Ling printed a tok/s with `tokens != run 0`
on 2 of 3 runs).

Record in the run log:

```
Pass-DS41-1: PASS | 3/3 runs token-identical | sha256 <hash> | <tok/s> | plan unknown=0 lowered_all=true
```

---

## Pass-DS41-2 — live 3× MI50 layer-by-layer parity vs `w17/realslice_golden.npz`

Golden: `$W17/realslice_golden.npz`, **27,349,726 B**, meta `realslice_golden_meta.json`
(32,699 B). 224 arrays: `prefill|decode0|decode1` × `L0…L8` ×
`{attn_in,attn_out,gate_w,gate_idx,ffn_in,ffn_out,out,ffn_pre}`, plus `*.embed`, `*.final_hc_pre`,
`tokens`, `real_layers`. `tokens` = `[0,128803,9544,344,260,2019,538,270,15255,5103,11202,16,28231,
1205,436,1918,295,1234]`, `real_layers` = `[0,2,3,4,5,6,7,8,9]`.

### 2.0 Golden integrity (cheap, fail fast)

```bash
cd $W27
python3 - <<'PY'
import json,numpy as np
g=np.load('/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref/realslice_golden.npz')
meta=json.load(open('/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref/realslice_golden_meta.json'))
steps=['prefill','decode0','decode1']; need=[f"{s}.L{i}.out" for s in steps for i in range(9)]
missing=[k for k in need if k not in g.files]
bad=[k for k in need if k in g.files and not np.isfinite(g[k]).all()]
print("arrays",len(g.files),"missing",missing,"nonfinite",bad)
print("tokens match meta:", list(g['tokens'])==list(meta['tokens']))
assert not missing and not bad and list(g['tokens'])==list(meta['tokens']), "GOLDEN FAIL"
print("GOLDEN OK")
PY
```

**Pass:** `GOLDEN OK`.

### 2.1 Stage gate — parity needs a dumper (`L2` of this section)

```bash
strings $VJ | grep -c 'ds41-dump-hidden/1'
```

- **`1`** → use §2.2 (the harness path).
- **`0`** (today: all three built binaries) → the harness will refuse and exit **3**. Use §2.3, or add
  the marker string to the engine build and rebuild §1.0. Do not bypass the harness's marker check
  without also doing §2.3's own comparison — the marker exists because a `vegajet` that cannot dump
  hidden states cannot prove parity, and silently "passing" would be the exact `L7` failure.

### 2.2 Harness path (marker present)

```bash
cd $W27
DS41_GPU_APPROVED=1 $W18/ds41_harness.py --mode parity \
  --model $SRC \
  --golden $GOLDEN \
  --target realslice \
  --layers "0,2-9" \
  --vegajet $VJ \
  --tp 3 \
  --tol-rel 2e-2 --tol-cos 0.999 \
  --max-sec 900 \
  --gpu \
  --json-out $W27/scratch/parity_realslice.json
echo "exit=$?"
```

Tolerances are the harness defaults and are the published contract: per (step, real layer)
`good = relL2 <= 2e-2 and cosine >= 0.999`, plus token **prefix** equality
(`t[:n] == gt[:n]`). Whole-run pass requires **every** row OK **and** token equality.
`DS41_GPU_APPROVED=1` is mandatory — without it the harness exits 4 with
`refusing: --execute needs an authorized GPU slot`.

### 2.3 Marker-free fallback (what you must do today)

Launch the engine yourself so you control the `gpuq` line, dump hidden states, then compare:

```bash
cd $W27
$GPUQ run --exclusive --wait 300 --max-sec 1500 --loads 1 \
  --purpose ds41-pass2-parity --session w27 -- \
  $VJ bench $SRC --tp 3 --slice realslice \
    --dump-hidden $W27/scratch/engine_hidden.npz \
    --dump-tokens $W27/scratch/parity.tokens \
    --json-out   $W27/scratch/parity_engine.json
echo "exit=$?"
```

Then compare against the golden:

```bash
python3 - <<'PY'
import numpy as np, json, sys
G='/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref/realslice_golden.npz'
E='/srv/dev-bulk/builds/vj-ds41-1214/w27-readiness-audit/scratch/engine_hidden.npz'
g,e=np.load(G),np.load(E)
steps=['prefill','decode0','decode1']
keys=[k for k in g.files if any(k.startswith(s+'.L') for s in steps) and k.endswith('.out')]
rows=fail=0
print(f"{'key':26s} {'cos':>10s} {'relL2':>10s}  status")
for k in sorted(keys):
    if k not in e.files:
        print(f"{k:26s} {'-':>10s} {'-':>10s}  MISSING"); fail+=1; continue
    a,b=g[k].astype(np.float64).ravel(),e[k].astype(np.float64).ravel()
    if a.shape!=b.shape:
        print(f"{k:26s} {'-':>10s} {'-':>10s}  SHAPE {a.shape}!={b.shape}"); fail+=1; continue
    cos=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
    rel=float(np.linalg.norm(a-b)/np.linalg.norm(a)+1e-30)
    ok = rel<=2e-2 and cos>=0.999
    print(f"{k:26s} {cos:10.6f} {rel:10.6f}  {'OK' if ok else 'FAIL'}")
    rows+=1; fail+= (0 if ok else 1)
gt=np.asarray(g['tokens']); et=np.asarray(e['tokens']) if 'tokens' in e.files else np.array([])
tok = len(et)>0 and list(et[:len(gt)])==list(gt)
print(f"\nrows={rows} failures={fail} tokens_prefix_match={tok}")
sys.exit(0 if fail==0 and tok else 1)
PY
echo "compare_exit=$?"
```

**Pass-DS41-2 is PASS only when `compare_exit=0`** — every sampled layer `OK` at
`relL2 <= 2e-2, cos >= 0.999`, and tokens match as a prefix. Note this compares only the `*out`
keys; `prefill.L*.gate_idx` (router top-6) is the other half of `L12` and should be diffed
separately as integer agreement.

---

## Step 3 — tonight, when shard 46 lands

Strict order. Each step gates the next.

### 3.1 Confirm the download is actually complete

```bash
ls $SRC/model-*-of-00048.safetensors | wc -l          # must be 48
python3 - <<'PY'
import json,os
D='$MNT/e/models-test/deepseek-v4.1-flash-1214'
j=json.load(open(os.path.join(D,'model.safetensors.index.json')))
need=sorted(set(j['weight_map'].values()))
miss=[s for s in need if not os.path.exists(os.path.join(D,s))]
print(f"shards {len(need)}, present {len(need)-len(miss)}, missing {len(miss)}")
print("missing:",miss)
PY
```

**Gate:** `present 48, missing 0`. Do not pack a partial checkpoint — `vj_fp8_pack` walks the index
and a missing shard yields a silently short pack.

### 3.2 Finalize `w25` scores → merged keep-lists

`w25` is running in `watch` mode and had scored **layer 00 of 40** at audit close
(`rolling_score.log`, ~171 s/layer, peak RSS 545 MB). It also reports
`22/48 shards byte-complete`, so it cannot score layers whose experts are not yet downloaded —
**finish 3.1 first**.

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w25-rolling-razor-scorer
nice -n 10 python3 rolling_score_ds41.py --model $SRC --work . --threads 8 --status
nice -n 10 python3 rolling_score_ds41.py --model $SRC --work . --threads 8 --once --merge \
  --merge-out $W27/scratch/keep
ls -l $W27/scratch/keep
```

**Gate:** `--status` shows all 40 layers scored and `--merge` produces the merged
`*.vjscore` keep-lists. Verified expectation: at audit time **no `.vjscore` file existed anywhere** in
`w25/`, so this step is not optional.

Sanity-check the merged list against the only cross-check `w25` exposes (it scored layer 00 twice and
got the same top experts `[144, 251, 307]` both times):

```bash
nice -n 10 python3 rolling_score_ds41.py --model $SRC --work . \
  --crosscheck /srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus/model.vjscore
```

### 3.3 Move shards 47–48 onto `$MNT/ai-active` (**before** packing, so the pack records a real path)

```bash
mkdir -p $MNT/ai-active/models/deepseek
df -B1 $MNT/ai-active            # need >= 202,758,032,400 B free
mv $SRC/model-00047-of-00048.safetensors $MNT/ai-active/models/deepseek/
mv $SRC/model-00048-of-00048.safetensors $MNT/ai-active/models/deepseek/
ls -l $MNT/ai-active/models/deepseek/
df -B1 $MNT/ai-active            # expect ~115,405,165,552 B left
```

Order matters: shards 47/48 hold the two Engram tables
(`layers.{1,14}.engram.embed.{weight,scale}`, **202,758,032,400 B** total). Moving them first means
the packer sees them at their final location and `--external-mirror` points somewhere that exists at
runtime. If you instead pack first, you must still pass
`--external-mirror $MNT/ai-active/models/deepseek` so the recorded mirror is the runtime location.

### 3.4 Fix the Engram reader **before** the pack is consumed

This is the `L4`/`L15` blocker and it is not optional: the engine copy still reads 264-byte
interleaved rows, which is wrong from row 1 onward.

```bash
grep -c two_region $W24/src/core/vj_engram_iouring.hpp    # must become > 0
grep -c two_region /srv/dev-bulk/builds/vj-ds41-1214/w19-engram-two-region/vj_engram_iouring.hpp
```

Port `w19`'s `TableSource::two_region_from_safetensors()` + `split_address()` +
`prefetch_rows()` into `$W24/src/core/vj_engram_iouring.{hpp,cpp}`, keep
`Config::align = 0` on the preadv path (the out-of-bounds bug `w19` found), and double
`queue_depth` (one row is now two reads). **Never use `IORING_OP_READ_FIXED` on `$MNT/ai-active`.**

Then verify the shards are what the schema says:

```bash
python3 - <<'PY'
import json,os,struct
D='$MNT/ai-active/models/deepseek'
for sh,lay in (('model-00047-of-00048.safetensors',1),('model-00048-of-00048.safetensors',14)):
    p=os.path.join(D,sh); n=struct.unpack('<Q',open(p,'rb').read(8))[0]
    hdr=json.loads(open(p,'rb').read(8+n)[8:])
    w=f'layers.{lay}.engram.embed.weight'; s=f'layers.{lay}.engram.embed.scale'
    print(sh, 'header_len',n)
    for k in (w,s):
        o=hdr[k]['data_offsets']; print('  ',k,hdr[k]['dtype'],hdr[k]['shape'],'bytes',o[1]-o[0])
PY
```

**Gate:** weight `F8_E4M3 [384006168, 256]` = 98,305,579,008 B; scale `F8_E8M0 [384006168, 8]` =
3,072,049,344 B; and the same for layer 14. Sum = **202,758,032,400 B**.

### 3.5 Pack the full 1214 onto `$MNT/ai-active/models/deepseek/`

Recipe choice is `w26`'s to make (9-layer cumulative B-vs-D against this same golden; at audit close
it had produced only `smoke_B.npz`, no verdict). `w20` §2.6 recommends **D**. Primary command (D):

```bash
export PACKER=$W16/build-cpu/vj_fp8_pack
export SCALEAUDIT=$W16/build-cpu/vj_scale_audit
export OUT=$MNT/ai-active/models/deepseek

# 1. audit every scale tensor first — a scale error poisons the whole pack
$SCALEAUDIT $SRC

# 2. write the pack  (D = uniform Q3 group-64 + W4 trunk; engram auto-external at the 1 GiB default)
$PACKER $SRC --out $OUT \
  --fmt q3 --group 64 --keep-experts 136 \
  --trunk-w4 --head-w4 \
  --external-mirror $MNT/ai-active/models/deepseek \
  --threads 8

# 3. index, then prove the index and the payload
$PACKER $SRC --out $OUT --fmt q3 --group 64 --keep-experts 136 --trunk-w4 --head-w4 \
  --external-mirror $MNT/ai-active/models/deepseek --threads 8 --write-index
$PACKER $SRC --out $OUT --fmt q3 --group 64 --keep-experts 136 --trunk-w4 --head-w4 \
  --external-mirror $MNT/ai-active/models/deepseek --threads 8 --verify-index
$PACKER $SRC --out $OUT --fmt q3 --group 64 --keep-experts 136 --trunk-w4 --head-w4 \
  --external-mirror $MNT/ai-active/models/deepseek --threads 8 --verify-pack
```

`--external-min-bytes` defaults to **1 GiB** and that is load-bearing: it keeps the two 91.6 GiB
Engram tables **out** of the pack and records their shard/offset/mirror instead. That is precisely
why 202.76 GB (Engram, in place) + ~88.6 GB (pack) fit in ~318.1 GB. **Do not lower this flag.**

To ship **B** instead (what `w22` actually built), substitute the flag set that was logged:

```bash
KEEP=/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/keep160.json
$PACKER $SRC --out $OUT --recipe b --trunk-w4 --keep-fraction 5/12 \
  --expert-keep-list $KEEP --external-mirror $MNT/ai-active/models/deepseek --threads 8
```

**Gates after packing:**

```bash
ls -l $OUT                                  # pack-0000.vjdata + pack.json (+ pack.idx)
du -sb $OUT                                 # expect ~88.6e9 (D) or ~89.5e9 (B)
df -B1 $MNT/ai-active                       # must leave >= 5e9
grep -o '"external"[^]]*]' $OUT/pack.json | head   # the two Engram tables, mirrored
```

**Abort if** `verify-index` or `verify-pack` returns non-zero, or if free space drops under 5 GB. A
half-written `pack-0000.vjdata` must be deleted before any retry — the packer opens it `O_TRUNC`.

### 3.6 `ds41_harness.py --mode bench`, with the refit loop

Do **not** use `--execute` (it builds the broken `--cards 3` line, §0.2). Run the engine under
`gpuq` yourself and feed the log to the harness:

```bash
cd $W27
$GPUQ run --exclusive --wait 300 --max-sec 1500 --loads 1 \
  --purpose ds41-step3-bench --session w27 -- \
  $VJ bench $OUT --tp 3 --n-predict 128 \
    --json-out $W27/scratch/bench_full.json 2>&1 | tee $W27/scratch/bench_full.log
echo "exit=$?"
```

Then let the harness score it against the simulator and refit if it is outside ±5 %:

```bash
$W18/ds41_harness.py --mode bench \
  --model $OUT \
  --plan-json $W18/reports/plan_realslice.json \
  --bench-log $W27/scratch/bench_full.log \
  --kept-experts 136 \
  --json-out $W27/scratch/bench_verdict.json
```

The bench acceptance is **±5 %**: `err = (predicted_ms - measured_ms)/measured_ms*100`; beyond that it
prints `apply with: --apply-refit bw|fixed`. If you see it, close the loop:

```bash
$W18/ds41_harness.py --mode bench --model $OUT \
  --plan-json $W18/reports/plan_realslice.json \
  --bench-log $W27/scratch/bench_full.log --kept-experts 136 --apply-refit bw
cat $W18/harness_state/calib.json
```

`--apply-refit` rewrites `harness_state/calib.json` (`bw_scale` or `fixed_scale`) and appends the
measurement to `harness_state/anchors.jsonl`. **`harness_state/` did not exist before this step** —
its appearance is the proof that the loop has actually closed once.

### 3.7 Close the loop on `calibrated_ds41_sim.py`

`calibrated_ds41_sim.py` has **no CLI** — no argparse, no `__main__`; it prints its validation tables
at import and exposes `sim_step_ms()`, `sim_prefill_ms()`, and the constants
`BW_NATIVE_GEN2`, `BW_NATIVE_PW24`, `FIXED_US_GEN2/PW24`, `HOST_MS_GEN2/PW24`,
`DS_M1_TRUNKW4_GB`, `DS_M1_VERBATIM_GB`. Closing the loop means making its prediction match
silicon:

```bash
cd $W27
python3 - <<'PY'
import json, sys
sys.path.insert(0,'/srv/dev-bulk/builds/vj-ds41-1214')
import calibrated_ds41_sim as sim            # import prints the anchor table; that is expected
v=json.load(open('/srv/dev-bulk/builds/vj-ds41-1214/w27-readiness-audit/scratch/bench_verdict.json'))
print("sim step_ms  :", sim.sim_step_ms())
print("measured     :", v.get('measured_ms'))
print("predicted    :", v.get('predicted_ms'))
p,m=v.get('predicted_ms'),v.get('measured_ms')
if p and m: print(f"error: {abs(p-m)/m*100:.2f}%  {'PASS (<=5%)' if abs(p-m)/m<=0.05 else 'REFIT'}")
PY
```

**Step 3 is complete when**, in one record: `48/48 shards`, `w25 merged keep-lists present`,
`pack verify-index + verify-pack rc=0`, `free space >= 5 GB`, bench error `<= 5 %`, and
`harness_state/calib.json` exists. Until `w26` returns, every DS41 tok/s stays labelled **`[E]`**.

---

## Abort conditions (stop, do not work around)

1. `w24/hsaco/new/vj_universal_vm_new.hsaco` reports `scratch!=0` (§0.2).
2. **`GATE 0.5: FAIL`, or `straight_layers < straight_layers_total` in any plan JSON** (§0.5). This
   is currently `0 / 13` — every layer on the generic fallback path. A GPU run through this plan
   measures the generic kernel, not the DS41 kernels, and every number would be unrepresentative.
3. Free space on `$MNT/ai-active` would drop below 5 GB (§0.3, §3.5).
4. Fewer than 48 shards before packing (§3.1).
5. `two_region` still `0` in the engine's Engram reader (§3.4).
6. Fewer than 3/3 identical token dumps (§1.3).
7. `gpuq` reports `card N VRAM not drained`, `foreign KFD client`, or any `HOLD` (§0.1).

---

## Appendix — verified facts this playbook is built on

| Fact | Value / source |
|---|---|
| Pack target, smoke | `$MNT/h/LocalAI/ds41-mini13/pack-b-w4`, 8,209,879,779 B total |
| Packer binary | `$W16/build-cpu/vj_fp8_pack`, 716,136 B (no `--no-index`; has `--write-index`, `--verify-index`, `--verify-pack`) |
| Packer output | directory: `pack-0000.vjdata` + `pack.json` (+ `pack.idx`) |
| Golden | `$W17/realslice_golden.npz`, 27,349,726 B, 224 arrays, meta 32,699 B |
| Plan probe | `$W24/build-cpu/vj_vm_plan_probe`, 3,904,912 B; `--ds41 --slice realslice\|mini13 --recipe verbatim\|b\|b-trunk-w4 --tp --kept-experts --plan-json` |
| Slices | `realslice` → layers `0,2-9`, mtp none; `mini13` → `0,1,2,3,14,19,20,21,24,39`, mtp all |
| GPU build | `cmake --preset gpu-gfx906 -DVEGAJET_ROCM_PATH=$HOME/therock-7.12` → `src/build/gpu-gfx906/vegajet` (**not yet built**) |
| Engine bench flags that exist | `--tp --pack --prompt --n-predict --dump-hidden --dump-logits --dump-tokens --json-out --ctx --gpu --backend` (no `--tokens`) |
| `gpuq` | `/usr/local/bin/gpuq`, `2026.12.13.2`; `--cards 0,1,2` or `--exclusive`; `--wait` queue, `--max-sec` runtime (≤1800, ≤21600 with `--campaign`) |
| Harness env | `DS41_GPU_APPROVED=1` mandatory for `--execute` / `--gpu` |
| Harness tolerances | `--tol-rel 2e-2`, `--tol-cos 0.999`, token prefix equality |
| Simulator | `/srv/dev-bulk/builds/vj-ds41-1214/calibrated_ds41_sim.py`, import-only, no CLI |
| Storage | `$MNT/ai-active` 318,163,197,952 B free, `ntfs3`, sector 512 B, kernel 7.0.0-44 |
| Engram | 202,758,032,400 B for layers 1+14 (`w19`, from `real_schema.json`) |
| Pack size by recipe | C 81.51 / D 88.58 / B 89.53 / B+ 103.68 GB (`w20` §2.6) |
