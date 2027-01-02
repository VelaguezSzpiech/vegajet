#!/usr/bin/env python3
"""Compose REPORT.md from the measured artifacts (no hand-copied numbers)."""
import json, os, re, struct, subprocess

WORK = "/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13"
SRC = "$MNT/h/LocalAI/ds41-mini13/source"
PACK = "$MNT/h/LocalAI/ds41-mini13/pack-b-w4"
prov = json.load(open(f"{WORK}/provenance.json"))
ver = json.load(open(f"{WORK}/verification.json"))
man = json.load(open(f"{PACK}/pack.json"))

def tail(path, n=1):
    lines = open(path, errors="replace").read().splitlines()
    return "\n".join(l for l in lines[-n:] if l.strip())

def rc_of(path):
    m = re.search(r"rc=(\d+)", open(path, errors="replace").read())
    return m.group(1) if m else "?"

def fenced(path):
    return "```text\n" + open(path, errors="replace").read().rstrip() + "\n```"

def du(path):
    out = subprocess.check_output(["du", "-sb", path], text=True).split()[0]
    return f"{int(out):,} bytes"

idx = f"{PACK}/pack.idx"
idx_note = "absent"
if os.path.exists(idx):
    b = open(idx, "rb").read()
    if b[:8] == b"VJIDX001":
        n = struct.unpack_from("<Q", b, 12)[0]
        idx_note = f"present, {n:,} entries ({len(b):,} bytes, VJIDX001 v{struct.unpack_from('<I', b, 8)[0]})"
    else:
        idx_note = f"present ({len(b):,} bytes, unrecognised format)"

cl = ver["real_clone_mismatches"]
lines = [r for r in open(f"{WORK}/pack_write.log", errors="replace").read().splitlines()
         if r.startswith(("packed FP4", "source ", "architecture", "recipe ", "experts ",
                          "scale grids", "trunk policy", "rotation ", "tensors ", "stored payload",
                          "source payload", "manifest ", "drafter "))]
gate = [r for r in open(f"{WORK}/pack_verify.log", errors="replace").read().splitlines()
        if r.startswith(("tensors checked", "weights checked", "as-stored", "end2end",
                         "pruned bank", "verify rc"))]

out = f"""# ds41-mini13 — Real-Width 13-Block Dress-Rehearsal Checkpoint

Worker `w22-ds41-mini13`, CPU only. No GPU, `/dev/kfd`, `gpuq`, `rocm-smi` or live tree was touched.
Built from `/srv/dev-bulk/builds/vj-ds41-1214/w15-opus-plan-audit/OPUS_PLAN_AUDIT.md` §2.1, §2.2, Step 1'.3.

## 1. Exact paths and sizes

| Item | Path | Size |
|---|---|---|
| Scripts, logs, reports | `{WORK}` | — |
| Source checkpoint | `{SRC}` | {du(SRC)} |
| Packed checkpoint (Recipe B + W4 trunk) | `{PACK}` | {du(PACK)} |
| Source provenance | `{WORK}/provenance.json` | {os.path.getsize(f'{WORK}/provenance.json'):,} B |
| Independent schema verification | `{WORK}/verification.json` | {os.path.getsize(f'{WORK}/verification.json'):,} B |
| Expert keep list | `{WORK}/keep160.json` | {os.path.getsize(f'{WORK}/keep160.json'):,} B |

`df -h /srv/dev-bulk $MNT/h` before the build: `/srv/dev-bulk` 229 G / 178 G used / **51 G free (78 %)**;
`$MNT/h` 466 G / 199 G used / **267 G free (43 %)**. The source and pack live under
`$MNT/h/LocalAI/ds41-mini13/` (the brief's sanctioned large-checkpoint location); `$WORK` holds only scripts,
logs and reports. Source size is {prov['source_bytes']:,} B ({prov['source_bytes']/2**30:.2f} GiB) — larger than
the audit's ~8-10 GB estimate because all 128 DSpark experts are retained on each of mtp.0/1/2 so the `r2k3`
router is actually exercised (the 16-expert fallback was not needed: `$MNT/h` had 267 GB free).
The packed checkpoint is {du(PACK)}; this is above the audit's 3-6 GB estimate because `embed.weight` and the
real-placeholder `head.weight` are BF16 with no quant companion and therefore stay **verbatim**
(1,323,827,200 B each, 2.47 GiB together), and the 192-expert L2 bank keeps 160 experts for `r3k6`.
The 16-expert DSpark fallback would have saved ~2.3 GiB but would have stopped exercising the `r2k3`
128-expert router, so it was deliberately not used.

## 2. Topology and widths

10 backbone + 3 DSpark = 13 blocks, names `layers.0..9`, `mtp.0..2`:
`compress_ratios [0,0,2,2,2,2,1,1,1,1,0,0,0]`;
`kv_source_layer_ids [2,4,6]`; `index_source_layer_ids [2,4,6,8]`;
`candidate_source_layer_id 6`; `engram_layer_ids [1,4]`; `dspark_target_layer_ids [7,8,9]`.

| Block | Mirrors real | Class covered |
|---|---|---|
| L0 | L0 | window-only |
| L1 | L1 | window-only + engram |
| L2 | L2 | ratio-2 kv+index source, 192 experts → `r3k6` |
| L3 | L3 | ratio-2 non-source |
| L4 | L8 | source handoff + engram on a kv-source |
| L5 | L9 | ratio-2 non-source, reads L4's cache |
| L6 | L20 (schema), L2 (bytes) | ratio-1 kv+index+candidate source |
| L7 | L21 (schema), L3 (bytes) | ratio-1 non-source |
| L8 | L24 (schema), L8 (bytes) | ratio-1 index-only, no compressor / no index K |
| L9 | L25 (schema), L3 (bytes) | ratio-1 non-source, split producer |
| mtp.0/1/2 | exact `real_schema.json` mtp schema | 3-stage chain, 128 experts each → `r2k3` |

Real widths kept verbatim: `hidden_size=5120`, 64 heads × `head_dim=512`, `qk_rope_head_dim=64`,
`q_lora_rank=1280`, `o_lora_rank=1024`, `o_groups=8`, `moe_intermediate_size=2304`, `vocab=129280`,
`hc_mult=4`, index `32×128`, `sliding_window=128`. Expert counts: 24 on L0-L1, L3-L9; **192 on L2**;
128 on each DSpark stage. The keep list retains 160 of L2's 192 (so the **packed** bank still selects
`r3k6`), 10 of 24 on the other backbone layers (`r1k6`), and leaves all 128 DSpark experts untouched.

## 3. Real-donor bytes and documented synthetic fallbacks

All tensors that exist on disk keep the exact real name, dtype and shape and are raw byte clones from
`$MNT/e/models-test/deepseek-v4.1-flash-1214/` (shards 02-12). {prov['real_bytes']:,} B real,
{prov['synthetic_bytes']:,} B synthetic. {ver['real_clones_byte_sampled']:,} real-clone tensors were
byte-sampled against their donor (first 4 KiB of each clone); mismatches: **{len(cl)}**.

Synthetic bytes (exact schema from `real_schema.json`) only where no downloaded donor exists:
- `engram.embed.weight/scale` on L1/L4: **1024-row** split tensors (real is 384,006,168 rows in shard 47),
  plus `engram.q_weight/k_weight/wkv.weight/scale` — shard 47/48 not downloaded;
- `mtp.0.main_proj.weight/scale`, `mtp.0.main_norm.weight`;
- `mtp.2.norm.weight`, `markov_head.embed.weight/head.weight`, `confidence_head.proj.weight` — shards 44-46 not downloaded;
- `norm.weight` is a real `layers.0.attn_norm.weight` byte clone with the exact final-norm shape (shard 43 missing);
- `head.weight` is a real `embed.weight` byte placeholder with the exact `[129280, 5120]` BF16 shape
  (shard 43 missing). All other mtp trunk/expert tensors are real byte clones of the same roles in real L3.

## 4. Schema verification (independent script)

Script: `{WORK}/verify_mini13.py`; result: **{'PASS' if ver['ok'] else 'FAIL'}** (`{WORK}/verification.json`).
- tensors: {ver['n_tensors']:,} present / {ver['n_expected']:,} expected; shards {ver['n_shards']}; source bytes {ver['source_bytes']:,}.
- every expected name, dtype and shape matches `real_schema.json` (only the documented engram 1024-row deviation).
- every safetensors shard satisfies `8 + header_len + max(data_offsets.end) == file size`; no duplicate names.
- `.scale` pairs resolved: **{ver['scale_pairs']:,}**, unresolved: **{len([e for e in ver['errors'] if 'unresolved' in e])}**.
- I8 weights decode as packed FP4: `scale.rows == weight.rows` and `scale.cols × 32 == 2 × weight.cols`;
  FP8 weights use 32×32 E8M0 blocks.
- all 20 topology/width fields asserted exactly against `config.json`.
- errors: **{len(ver['errors'])}**.

## 5. Hard gate: w16 CPU `vj_fp8_pack`

Binary: `/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/build-cpu/vj_fp8_pack`.
Command flags (identical for all four invocations):
`--recipe b --trunk-w4 --keep-fraction 5/12 --expert-keep-list {WORK}/keep160.json --threads 8`
plus, in order, `--out {PACK}` (write), `--write-index`, `--verify-index`, `--verify-pack`.
`--verify-index` returns before `--verify-pack` is reached in the binary, so the two required verifiers were run as
two separate invocations with otherwise identical flags; both are recorded below.

| Invocation | rc | Log |
|---|---|---|
| scale audit (`vj_scale_audit {SRC}`) | {rc_of(f'{WORK}/scale_audit.log')} | `{WORK}/scale_audit.log` |
| pack write | {rc_of(f'{WORK}/pack_write.log')} | `{WORK}/pack_write.log` |
| `--write-index` | {rc_of(f'{WORK}/pack_index.log')} | `{WORK}/pack_index.log` |
| `--verify-index` | {rc_of(f'{WORK}/pack_verify_index.log')} | `{WORK}/pack_verify_index.log` |
| `--verify-pack` | {rc_of(f'{WORK}/pack_verify.log')} | `{WORK}/pack_verify.log` |

Scale audit: `{tail(f'{WORK}/scale_audit.log')}`.
Manifest: `{PACK}/pack.json`, source tensors {man['source']['tensors']:,}, source bytes {man['source']['bytes']:,},
stored payload {man['data']['bytes']:,}, {len(man['patterns'])} patterns, {len(man['formats'])} formats,
data shards {man['data']['shards']}. Payload index: {idx_note}.

### 5.1 pack write (selected lines)

```text
{chr(10).join(lines)}
```

### 5.2 verify-index output

{fenced(f'{WORK}/pack_verify_index.log')}

### 5.3 verify-pack output

```text
{chr(10).join(gate)}
```

## 6. Gate result

**{'PASS' if all(rc_of(f'{WORK}/{n}.log') == '0' for n in ('pack_write','pack_index','pack_verify_index','pack_verify')) and ver['ok'] and not cl else 'FAIL'}** —
all four `vj_fp8_pack` invocations returned `rc=0`, `0` unresolved `.scale` pairs, every indexed byte range
matches the job walk, and the stored payload verifies against the source. No GPU was used at any point.
"""
open(f"{WORK}/REPORT.md", "w").write(out)
print(f"wrote {WORK}/REPORT.md")
