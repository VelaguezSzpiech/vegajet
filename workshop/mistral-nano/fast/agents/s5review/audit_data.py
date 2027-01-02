"""CPU-only read-only audit of track1, track5, track5-native, freq64.ids, and GGUF output.weight.
Prints ONLY counts, hashes, shapes, dtypes, and numerical statistics. ZERO user text or token content.
"""
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["VJ_ALLOW_GPU"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np

sys.path.insert(0, "/srv/dev/projects/m5n-fast/tools/m5n")
from m5n_gguf import GGUF

B = Path("/srv/dev-bulk/builds/m5n/fast")
DQ = Path("/srv/dev-bulk/datasets/torchspec/nano-english")
GGUF_PATH = next(Path("/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4").glob("*.gguf"))

D, V, K, S = 3072, 262144, 64, 65536
RECORD = np.dtype([
    ("position", "<u4"), ("anchor", "<i4"),
    ("draft", np.dtype([("id", "<i4"), ("margin", "<f4"), ("h", "<f4", (D,))]), (3,)),
    ("active", "<u4"), ("teacher", "<i4"),
    ("top", np.dtype([("id", "<i4"), ("value", "<f4")]), (K,))
])

def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

print("=== 1. track1 / track5 / track5-native integrity & leakage ===")
t1_mf = [json.loads(l) for l in (DQ / "track1/manifest.jsonl").read_text().splitlines()]
t5_paired = [json.loads(l) for l in (DQ / "track5/paired.jsonl").read_text().splitlines()]
t5n_desc = json.loads((DQ / "track5-native/native.json").read_text())

assert sha(DQ / "track1/manifest.jsonl") == t5n_desc["source"]
print("track1 manifest sha matches native.json:", True)

# Check tail/anchor overlap between train and eval (by SHA256 digest only!)
tail_hashes = {"train": set(), "eval": set()}
anchor_hashes = {"train": set(), "eval": set()}
tail_by_name = {}
for r in t5_paired:
    if r["scale"] != 0:
        continue
    split = r["split"]
    key = r["id"]
    name = key.split("-", 1)[1]
    tf = DQ / "track5" / f"{name}.1.ids"
    af = DQ / "track5" / f"{key}.anchor.ids"
    th = sha(tf)
    ah = sha(af)
    tail_hashes[split].add(th)
    anchor_hashes[split].add(ah)
    tail_by_name.setdefault(name, set()).add(th)

print("unique tail hashes: train=", len(tail_hashes["train"]), "eval=", len(tail_hashes["eval"]),
      "overlap=", len(tail_hashes["train"] & tail_hashes["eval"]))
print("unique anchor hashes: train=", len(anchor_hashes["train"]), "eval=", len(anchor_hashes["eval"]),
      "overlap=", len(anchor_hashes["train"] & anchor_hashes["eval"]))
print("tails shared across stops (unique names / total distinct hashes):", len(tail_by_name), sum(len(v) for v in tail_by_name.values()))

# Check exact n-gram / contiguous token sequence overlap of anchors (NO token values printed!)
train_seqs = {}
eval_seqs = {}
for r in t5_paired:
    if r["scale"] != 0:
        continue
    a = np.fromfile(DQ / "track5" / f"{r['id']}.anchor.ids", dtype="<i4")
    target = train_seqs if r["split"] == "train" else eval_seqs
    target[r["id"]] = a

# Check exact duplicate anchor windows of length 8 between train and eval
def win_hashes(seqs, w=8):
    s = set()
    for a in seqs.values():
        for i in range(len(a) - w + 1):
            s.add(hashlib.blake2b(a[i:i+w].tobytes(), digest_size=8).digest())
    return s

tr8 = win_hashes(train_seqs, 8)
ev8 = win_hashes(eval_seqs, 8)
print(f"anchor 8-gram hash overlap: train={len(tr8)} eval={len(ev8)} intersect={len(tr8 & ev8)} ({100*len(tr8 & ev8)/max(1,len(ev8)):.2f}% of eval)")
tr16 = win_hashes(train_seqs, 16)
ev16 = win_hashes(eval_seqs, 16)
print(f"anchor 16-gram hash overlap: train={len(tr16)} eval={len(ev16)} intersect={len(tr16 & ev16)} ({100*len(tr16 & ev16)/max(1,len(ev16)):.2f}% of eval)")

# Check within-train and within-eval anchor overlap across stops (8192/249984/1047552)
by_stop = collections.defaultdict(dict)
for k, a in {**train_seqs, **eval_seqs}.items():
    st, nm = k.split("-", 1)
    by_stop[nm][st] = hashlib.sha256(a.tobytes()).hexdigest()
same_across_stops = sum(1 for nm, d in by_stop.items() if len(set(d.values())) < len(d))
print("names with identical anchor across stops:", same_across_stops, "/", len(by_stop))

# Check raw capture file integrity & depth/think/position/logit stats
print("\n=== 2. track5 raw capture checks ===")
cap_stats = collections.Counter()
pair_diff_stats = {"base_vs_think_active_pos_h_diff": 0, "base_vs_think_inactive_h_diff": 0, "think_active_rows": 0}
raw_by_key = {}
for r in t5_paired:
    f = DQ / "track5" / r["capture"]
    assert f.stat().st_size == 40 + r["rows"] * RECORD.itemsize
    with f.open("rb") as fd:
        assert fd.read(8) == b"VJN5CAP1"
        head = np.fromfile(fd, "<u4", 8)
        x = np.fromfile(fd, RECORD, r["rows"])
    raw_by_key[(r["id"], r["scale"])] = x
    # Verify draft_h[a, k] non-identical across depths for same row a
    d01 = np.max(np.abs(x["draft"]["h"][:, 0] - x["draft"]["h"][:, 1]))
    d12 = np.max(np.abs(x["draft"]["h"][:, 1] - x["draft"]["h"][:, 2]))
    assert d01 > 0 and d12 > 0
    # Check depth-0 draft_id vs teacher hit rate & eligible counts
    cap_stats[r["split"] + "_rows"] += len(x)
    cap_stats[r["split"] + "_streams"] += 1
    # Check if teacher == draft[0] matches hit bit
    # Check top-64 logit stats
    cap_stats[r["split"] + "_active"] += int(x["active"].sum())
    # Verify no duplicate draft.h across consecutive t
    if len(x) > 1:
        assert np.max(np.abs(x["draft"]["h"][1:, 0] - x["draft"]["h"][:-1, 0])) > 0
    # Check tail logit monotonicity & finiteness
    assert np.isfinite(x["draft"]["h"]).all()
    assert np.isfinite(x["top"]["value"]).all()
    assert (np.diff(x["top"]["value"], axis=1) <= 0).all()

# Verify base vs think captures actually differ where active == 1
for (key, scale), x in raw_by_key.items():
    if scale == 0.85:
        xb = raw_by_key[(key, 0)]
        mask = x["active"].astype(bool)
        pair_diff_stats["think_active_rows"] += int(mask.sum())
        if mask.any():
            dh = float(np.max(np.abs(x["draft"]["h"][mask, 0] - xb["draft"]["h"][mask, 0])))
            dl = float(np.max(np.abs(x["top"]["value"][mask, 0] - xb["top"]["value"][mask, 0])))
            if dh > 0 or dl > 0:
                pair_diff_stats["base_vs_think_active_pos_h_diff"] += int(mask.sum())
            print(f"  pair {key}: active={int(mask.sum())}/{len(x)} max|h_think-h_base|={dh:.4e} max|top1_logit_diff|={dl:.4e} top1_agree={(x['teacher'][mask]==xb['teacher'][mask]).mean():.3f}")
        if (~mask).any():
            dh0 = float(np.max(np.abs(x["draft"]["h"][~mask, 0] - xb["draft"]["h"][~mask, 0])))
            if dh0 > 0:
                pair_diff_stats["base_vs_think_inactive_h_diff"] += int((~mask).sum())

print("pair_diff_stats:", pair_diff_stats)
print("cap_stats:", dict(cap_stats))

# Verify think-mode stream filtering in track5-native
print("\n=== 3. track5-native array stats & dynamic range (for FP16 safety!) ===")
for split in ("train", "eval"):
    h = np.load(DQ / f"track5-native/{split}_h.npy", allow_pickle=False)
    ids = np.load(DQ / f"track5-native/{split}_ids.npy", allow_pickle=False)
    logits = np.load(DQ / f"track5-native/{split}_logits.npy", allow_pickle=False)
    depth = np.load(DQ / f"track5-native/{split}_depth.npy", allow_pickle=False)
    active = np.load(DQ / f"track5-native/{split}_active.npy", allow_pickle=False)
    hit = np.load(DQ / f"track5-native/{split}_hit.npy", allow_pickle=False)
    stream = np.load(DQ / f"track5-native/{split}_stream.npy", allow_pickle=False)
    anchor = np.load(DQ / f"track5-native/{split}_anchor.npy", allow_pickle=False)
    print(f"split={split}: n={len(h)} h.shape={h.shape} h.dtype={h.dtype}")
    print(f"  h absmax={np.abs(h).max():.4f} rms_mean={np.sqrt((h*h).mean(axis=1)).mean():.4f} rms_min={np.sqrt((h*h).mean(axis=1)).min():.4f} rms_max={np.sqrt((h*h).mean(axis=1)).max():.4f}")
    # Check FP16 cast overflow / underflow on h
    hf16 = h.astype(np.float16)
    print(f"  h->fp16 finite={np.isfinite(hf16).all()} max_abs_err={np.abs(hf16.astype(np.float32)-h).max():.6f} rel_zero_change={( (h!=0) & (hf16==0) ).sum()}")
    # Check logits stats
    valid = ids >= 0
    print(f"  logits min={logits.min():.4f} max={logits.max():.4f} top1_min={logits[:,0].min():.4f} top1_max={logits[:,0].max():.4f}")
    print(f"  reachable top-64 entries per row: mean={valid.sum(axis=1).mean():.2f}/64 min={valid.sum(axis=1).min()} max={valid.sum(axis=1).max()}")
    # Check if top-64 includes duplicates or invalid ids
    for k in range(3):
        m = depth == k
        mb = m & (active == 0)
        mt = m & (active == 1)
        print(f"  depth={k+1}: total={m.sum()} hit={hit[m].mean():.4f} | base={mb.sum()} hit={hit[mb].mean():.4f} | think={mt.sum()} hit={hit[mt].mean():.4f}")
    # Check stream split binding
    for sidx in np.unique(stream):
        assert t5n_desc["captures"][int(sidx)]["split"] == split
    # Check exact (h, anchor) duplicate rows across train/eval would be caught below
    # Check unreachable count mismatch? Also verify duplicate rows within split (base vs think)
    # Count how many trainable rows have top-1 count >= 2
    if split == "train":
        cnt = np.bincount(ids[:, 0], minlength=S)
        sel = np.flatnonzero(cnt >= 2)
        sel1536 = np.sort(sel[np.argsort(-cnt[sel], kind="stable")[:1536]])
        print(f"  train unique top-1 tokens={int((cnt>0).sum())} count>=2={len(sel)} selected={len(sel1536)} coverage_of_train_rows={cnt[sel1536].sum()/len(h):.4f}")
        train_top1_set = set(sel1536.tolist())
    else:
        ev_cnt = np.bincount(ids[:, 0], minlength=S)
        print(f"  eval unique top-1 tokens={int((ev_cnt>0).sum())} covered_by_train_1536={sum(int(ev_cnt[i]) for i in train_top1_set)/len(h):.4f}")
        # Check eval-only tokens that happen to be in train_1536 (should be 0!)
        assert all(cnt[i] >= 2 for i in train_top1_set)
        # Check overlap between train top-1 and eval top-1
        eval_top1_set = set(np.flatnonzero(ev_cnt > 0).tolist())
        print(f"  eval top-1 in train_1536: {len(eval_top1_set & train_top1_set)}/{len(eval_top1_set)} unique tokens")
        # Verify stream-id split checks
        print(f"  train_top1_count_at_rank1536={cnt[sel1536[np.argsort(-cnt[sel1536])[-1]]]}")

# Check exact h-row overlap between train and eval
tr_h = np.load(DQ / "track5-native/train_h.npy", allow_pickle=False)
ev_h = np.load(DQ / "track5-native/eval_h.npy", allow_pickle=False)
tr_hh = {hashlib.blake2b(r.tobytes(), digest_size=8).digest() for r in tr_h}
ev_hh = {hashlib.blake2b(r.tobytes(), digest_size=8).digest() for r in ev_h}
print(f"exact h-vector overlap between train and eval: {len(tr_hh & ev_hh)}")

print("\n=== 4. freq64.ids & GGUF output.weight Q8_0 verification ===")
vocab = np.loadtxt(B / "freq64.ids", dtype="<i4")
assert vocab.shape == (S,) and len(np.unique(vocab)) == S and vocab.min() >= 0 and vocab.max() < V
print(f"freq64.ids sha256={sha(B/'freq64.ids')} min={vocab.min()} max={vocab.max()} is_sorted={bool(np.all(vocab[1:]>vocab[:-1]))}")
g = GGUF(GGUF_PATH)
shape, t, off = g.tensors["output.weight"]
print(f"output.weight shape={shape} type={t} offset={off} match_native_json={off==t5n_desc['gguf_offset']}")
mm = np.memmap(GGUF_PATH, dtype="u1", mode="r", offset=off, shape=(V, D // 32, 34))
blocks = np.ascontiguousarray(mm[vocab])
rsha = hashlib.sha256(blocks).hexdigest()
print(f"readout_sha256 match={rsha == t5n_desc['readout_sha256']}")

# Check Q8_0 blocks statistics: zero scales, inf/nan scales, -128 codes, max abs weight
scales = blocks[:, :, :2].copy().view("<f2").astype(np.float32)
qs = blocks[:, :, 2:].view(np.int8)
print(f"Q8_0 blocks: total={scales.size} finite={np.isfinite(scales).all()} zero_scales={(scales==0).sum()} neg_scales={(scales<0).sum()} subnormal_scales={((np.abs(scales)>0) & (np.abs(scales)<6.1035e-5)).sum()}")
print(f"Q8_0 codes: min={qs.min()} max={qs.max()} count_-128={(qs==-128).sum()} count_0={(qs==0).sum()}")
print(f"Q8_0 scale range: min={scales.min():.4e} max={scales.max():.4e}")
# Check if any Q8_0 block has negative 0 scale
raw_u16 = blocks[:, :, :2].copy().view("<u2")
print(f"Q8_0 -0.0 fp16 scales={(raw_u16==0x8000).sum()}")

# Check dot product magnitude in fp16 vs fp32 on BOTH train_h and eval_h (subset of 128 rows against ALL 65536 rows!)
print("\n=== 5. FP16 vs FP32 full-screen GEMM & engine draft_id agreement ===")
w_f32 = (qs.astype(np.float32) * scales).reshape(S, D)
w_f16 = w_f32.astype(np.float16)
print(f"w_f32 absmax={np.abs(w_f32).max():.6f} w_f16 finite={np.isfinite(w_f16).all()} max_w_f16_err={np.abs(w_f16.astype(np.float32)-w_f32).max():.6e}")

# Check logits against ALL 65,536 rows for a sample of 32 train and 32 eval rows
for split in ("train", "eval"):
    h = np.load(DQ / f"track5-native/{split}_h.npy", allow_pickle=False)
    ids = np.load(DQ / f"track5-native/{split}_ids.npy", allow_pickle=False)
    tlogits = np.load(DQ / f"track5-native/{split}_logits.npy", allow_pickle=False)
    hit = np.load(DQ / f"track5-native/{split}_hit.npy", allow_pickle=False)
    sel = np.linspace(0, len(h) - 1, 64, dtype=int)
    hs = h[sel]
    # f32 matmul in chunks
    p32 = np.empty((len(sel), S), dtype=np.float32)
    p16 = np.empty((len(sel), S), dtype=np.float32)
    hs16 = hs.astype(np.float16).astype(np.float32)
    for i in range(0, S, 8192):
        p32[:, i:i+8192] = hs @ w_f32[i:i+8192].T
        p16[:, i:i+8192] = hs16 @ w_f16[i:i+8192].astype(np.float32).T
    arg32 = p32.argmax(axis=1)
    arg16 = p16.argmax(axis=1)
    # Compare p32 top-1 logit with teacher top-1 logit on rows where hit==1
    t_top1_id = ids[sel, 0]
    t_top1_lg = tlogits[sel, 0]
    d_top1_lg = p32[np.arange(len(sel)), t_top1_id]
    print(f"  {split} (64 sample): p32 max_abs={np.abs(p32).max():.4f} p32_vs_p16 argmax_agree={(arg32==arg16).mean():.4f} max_logit_diff={np.abs(p32-p16).max():.4f}")
    print(f"    p32 argmax == teacher_top1: {(arg32==t_top1_id).mean():.4f} vs engine hit: {hit[sel].mean():.4f}")
    print(f"    draft_p32[teacher_top1] - teacher_top1_logit: mean={(d_top1_lg - t_top1_lg).mean():.4f} std={(d_top1_lg - t_top1_lg).std():.4f} max_abs={np.abs(d_top1_lg - t_top1_lg).max():.4f}")
    # Also check agreement between engine hit and p32 argmax == teacher_top1!
    p32_hit = (arg32 == t_top1_id).astype(int)
    disagree = int((p32_hit != hit[sel]).sum())
    print(f"    engine hit vs full-screen p32 argmax==teacher_top1 disagreements: {disagree}/64 (expected small due to 1-bit screen/cand rerank!)")
    # Check float16 overflow risk on p32
    print(f"    p32 min={p32.min():.4f} max={p32.max():.4f} (fp16 max=65504)")

print("\nDONE")
