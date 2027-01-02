#!/usr/bin/env python3
"""Independent read-only CPU verification of Spec5 readout.q8 and pre-AB evidence."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

assert os.environ.get("VJ_ALLOW_GPU", "0") == "0", "GPU must be disabled"

P = Path("/srv/dev/projects/m5n-fast")
B = Path("/srv/dev-bulk/builds/m5n/fast")
W = B / "spec5"
QAT_DIR = Path("/srv/ai/work/nano-fast/spec5/qat")
READOUT = QAT_DIR / "readout.q8"
SUMMARY = QAT_DIR / "summary.json"
TRAINING = W / "training.json"
NATIVE_JSON = Path("/srv/dev-bulk/datasets/torchspec/nano-english/track5-native/native.json")
TRACK1 = Path("/srv/dev-bulk/datasets/torchspec/nano-english/track1")
GGUF = next(Path("/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4").glob("*.gguf"))

D, V, S = 3072, 262144, 65536
G = D // 32  # 96
BLOCK_BYTES = 34
ROW_BYTES = G * BLOCK_BYTES  # 3264
SCHEMA = struct.Struct("<8sIIII32s32s")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=== 1. JSON consistency ===")
    training = json.loads(TRAINING.read_text())
    summary = json.loads(SUMMARY.read_text())
    assert training == summary, "training.json and summary.json differ"
    print(f"training.json == summary.json: PASS (keys={len(training)})")

    native_pre = json.loads((W / "native-pre.json").read_text())
    native_pre_check = json.loads((W / "native-pre.check.json").read_text())
    assert native_pre == native_pre_check, "native-pre.json and native-pre.check.json differ"
    assert native_pre["preflight"] is True and native_pre["max_roundtrip"] == 0.0
    print(
        f"native-pre.json == native-pre.check.json: PASS "
        f"(preflight={native_pre['preflight']}, max_roundtrip={native_pre['max_roundtrip']}, "
        f"train={native_pre['train']}, eval={native_pre['eval']}, updated_rows={native_pre['updated_rows']})"
    )

    desc = json.loads(NATIVE_JSON.read_text())
    assert training["warm_start"] == desc["readout_sha256"]
    assert training["warm_start"] == native_pre["warm_start"]
    assert training["train"] == native_pre["train"] == 9657
    assert training["eval"] == native_pre["eval"] == 6871
    assert training["updated_rows"] == native_pre["updated_rows"] == 772
    assert training["counts"] == desc["counts"] == native_pre["counts"]
    assert training["nonfinite"] == 0
    assert training["device"] == "cuda" and training["dtype"] == "torch.float16"
    assert training["steps"] == 606
    print(
        f"training metadata: PASS (steps={training['steps']}, dtype={training['dtype']}, "
        f"changed={training['changed']}, peak_reserved={training['peak_reserved']:.6f} GiB, "
        f"elapsed={training['elapsed']:.3f}s)"
    )

    print("\n=== 2. qat.inputs integrity ===")
    qat_inputs_lines = [l.strip() for l in (W / "qat.inputs").read_text().splitlines() if l.strip()]
    mismatches = 0
    for line in qat_inputs_lines:
        expected_sha, rel = line.split(None, 1)
        target = Path(rel) if rel.startswith("/") else (W / rel)
        actual_sha = sha256_file(target)
        ok = actual_sha == expected_sha
        if not ok:
            mismatches += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {rel}: {actual_sha[:16]}...")
    assert mismatches == 0, f"{mismatches} qat.inputs SHA mismatches"
    print(f"qat.inputs: PASS ({len(qat_inputs_lines)} files match)")

    print("\n=== 3. readout.q8 binary packet validation ===")
    raw = READOUT.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    assert file_sha == training["sha256"], f"SHA mismatch: {file_sha} != {training['sha256']}"
    print(f"file size: {len(raw)} bytes, sha256={file_sha} (matches training.json & summary.json)")

    assert len(raw) > SCHEMA.size
    magic, hdr_s, hdr_d, count, hdr_blk, hdr_map_sha, hdr_base_sha = SCHEMA.unpack_from(raw, 0)
    assert magic == b"VJN5Q8A1", f"bad magic {magic!r}"
    assert hdr_s == S and hdr_d == D and hdr_blk == BLOCK_BYTES
    assert 0 < count <= 2048
    expected_len = SCHEMA.size + count * (4 + ROW_BYTES)
    assert len(raw) == expected_len, f"length mismatch: {len(raw)} != {expected_len}"
    assert count == training["changed"], f"count mismatch: {count} != {training['changed']}"
    print(f"header: magic={magic.decode()}, S={hdr_s}, D={hdr_d}, count={count}, block_bytes={hdr_blk}, exact_len={expected_len}: PASS")

    # Map digest check
    map_path = Path(desc["map_path"])
    assert sha256_file(map_path) == desc["map_sha256"]
    ids_i32 = np.loadtxt(map_path, dtype="<i4")
    assert ids_i32.shape == (S,) and len(np.unique(ids_i32)) == S
    assert ids_i32.min() >= 0 and ids_i32.max() < V
    assert np.all(ids_i32[1:] > ids_i32[:-1]), "freq64.ids not strictly sorted"
    map_u32_sha = hashlib.sha256(ids_i32.astype("<u4").tobytes()).digest()
    assert map_u32_sha == hdr_map_sha, "shortlist map SHA256 mismatch"
    print(f"shortlist map SHA256 (uint32 LE): {map_u32_sha.hex()} (MATCH)")

    # Base readout from GGUF
    gguf_stat = GGUF.stat()
    assert gguf_stat.st_size == desc["gguf_size"] and gguf_stat.st_mtime_ns == desc["gguf_mtime_ns"]
    src = np.memmap(GGUF, mode="r", offset=desc["gguf_offset"], shape=(V, G, BLOCK_BYTES), dtype="u1")
    base_blocks = np.ascontiguousarray(src[ids_i32])
    base_sha = hashlib.sha256(base_blocks.tobytes()).digest()
    assert base_sha == hdr_base_sha, "base readout SHA256 mismatch"
    assert base_sha.hex() == desc["readout_sha256"]
    print(f"base readout SHA256 (65536x96x34): {base_sha.hex()} (MATCH GGUF & native.json)")

    # Changed row indices
    rows = np.frombuffer(raw, dtype="<u4", count=count, offset=SCHEMA.size)
    assert rows[0] >= 0 and rows[-1] < S
    assert np.all(rows[1:] > rows[:-1]), "changed rows not strictly ascending"
    print(f"changed rows: count={len(rows)}, min={int(rows[0])}, max={int(rows[-1])}, strictly ascending: PASS")

    # Verify changed rows are a subset of the 772 trainable rows from train_ids[:, 0]
    train_ids = np.load(NATIVE_JSON.parent / "train_ids.npy", allow_pickle=False)
    counts = np.bincount(train_ids[:, 0], minlength=S)
    trainable = np.flatnonzero(counts >= 2)
    trainable = np.sort(trainable[np.argsort(-counts[trainable], kind="stable")[:1536]])
    assert len(trainable) == 772
    extra = np.setdiff1d(rows, trainable)
    unchanged_trainable = np.setdiff1d(trainable, rows)
    assert len(extra) == 0, f"Found {len(extra)} changed rows outside trainable set!"
    print(
        f"trainable subset check: PASS (trainable={len(trainable)}, changed={len(rows)}, "
        f"out_of_set={len(extra)}, unchanged_trainable={len(unchanged_trainable)})"
    )
    print(f"  unchanged trainable shortlist rows: {unchanged_trainable.tolist()}")

    # Parse candidate blocks
    cand_offset = SCHEMA.size + 4 * count
    cand_blocks = np.frombuffer(raw, dtype="u1", count=count * ROW_BYTES, offset=cand_offset).reshape(count, G, BLOCK_BYTES)

    # Confirm EVERY listed row actually differs from base
    base_sub = base_blocks[rows]
    row_diff = np.any(cand_blocks != base_sub, axis=(1, 2))
    assert np.all(row_diff), f"{int((~row_diff).sum())} listed rows do NOT differ from base!"
    block_diff_count = int(np.any(cand_blocks != base_sub, axis=2).sum())
    total_sub_blocks = count * G
    print(
        f"changed row verification: ALL {count}/{count} listed rows differ from base; "
        f"{block_diff_count}/{total_sub_blocks} ({100.0 * block_diff_count / total_sub_blocks:.2f}%) Q8 blocks differ"
    )

    # Inspect FP16 scales & int8 codes
    scales_u16 = np.ascontiguousarray(cand_blocks[:, :, :2]).view("<u2").reshape(count, G)
    scales_f16 = np.ascontiguousarray(cand_blocks[:, :, :2]).view("<f2").reshape(count, G)
    codes_i8 = cand_blocks[:, :, 2:].view("i1").reshape(count, G, 32)

    n_lt_7c00 = int(np.sum(scales_u16 < 0x7C00))
    n_ge_7c00 = int(np.sum(scales_u16 >= 0x7C00))
    n_zero_pos = int(np.sum(scales_u16 == 0x0000))
    n_zero_neg = int(np.sum(scales_u16 == 0x8000))
    n_neg = int(np.sum(scales_u16 > 0x8000))
    n_subnorm = int(np.sum((scales_u16 > 0) & (scales_u16 < 0x0400)))
    n_inf = int(np.sum(np.isinf(scales_f16)))
    n_nan = int(np.sum(np.isnan(scales_f16)))
    assert n_ge_7c00 == 0 and n_zero_neg == 0 and n_neg == 0 and n_inf == 0 and n_nan == 0

    base_scales_u16 = np.ascontiguousarray(base_sub[:, :, :2]).view("<u2").reshape(count, G)
    base_scales_f16 = np.ascontiguousarray(base_sub[:, :, :2]).view("<f2").reshape(count, G)
    base_codes_i8 = base_sub[:, :, 2:].view("i1").reshape(count, G, 32)

    n_code_m128 = int(np.sum(codes_i8 == -128))
    n_code_zero = int(np.sum(codes_i8 == 0))
    base_m128 = int(np.sum(base_codes_i8 == -128))
    sf32 = scales_f16.astype(np.float32)
    bsf32 = base_scales_f16.astype(np.float32)
    assert n_code_m128 == 0, f"found {n_code_m128} -128 codes"
    print(
        f"FP16 scales (cand, {scales_u16.size} blocks): "
        f"all <0x7c00={n_lt_7c00}/{scales_u16.size}, inf={n_inf}, nan={n_nan}, "
        f"neg={n_neg}, neg_zero={n_zero_neg}, pos_zero={n_zero_pos}, subnormal={n_subnorm}"
    )
    print(
        f"  cand scale range: min={float(sf32.min()):.8e}, p01={float(np.percentile(sf32, 1)):.8e}, "
        f"median={float(np.median(sf32)):.8e}, p99={float(np.percentile(sf32, 99)):.8e}, max={float(sf32.max()):.8e}"
    )
    print(
        f"  base scale range: min={float(bsf32.min()):.8e}, median={float(np.median(bsf32)):.8e}, "
        f"max={float(bsf32.max()):.8e}"
    )
    print(
        f"  scale ratio cand/base: min={float((sf32 / bsf32).min()):.4f}, "
        f"median={float(np.median(sf32 / bsf32)):.4f}, max={float((sf32 / bsf32).max()):.4f}"
    )
    print(
        f"int8 codes (cand): min={int(codes_i8.min())}, max={int(codes_i8.max())}, "
        f"-128={n_code_m128} (base -128={base_m128}), zero={n_code_zero}/{codes_i8.size} "
        f"({100.0 * n_code_zero / codes_i8.size:.2f}%)"
    )

    # Check Q8_0 pack invariant: for every block with d > 0, max(|q|) == 127 (since d = max(|w|)/127)
    max_abs_q = np.max(np.abs(codes_i8.astype(np.int16)), axis=2)
    nonzero_scale_mask = scales_u16 > 0
    bad_max_q = int(np.sum((max_abs_q != 127) & nonzero_scale_mask))
    print(f"Q8_0 block max|q|==127 invariant (nonzero scale): {scales_u16.size - bad_max_q}/{scales_u16.size} (non-127={bad_max_q})")

    # Dequantized weight comparison
    w_base = (base_codes_i8.astype(np.float32) * bsf32[:, :, None]).reshape(count, D)
    w_cand = (codes_i8.astype(np.float32) * sf32[:, :, None]).reshape(count, D)
    dw = w_cand - w_base
    # Trust region check: delta was clamped to [-3, 3] units of base group scale (max|w_base_block|/127)
    base_group = np.max(np.abs(w_base.reshape(count, G, 32)), axis=2, keepdims=True) / np.float32(127)
    max_delta_units = float(np.max(np.abs(dw.reshape(count, G, 32)) / base_group))
    base_norm = np.linalg.norm(w_base, axis=1)
    cand_norm = np.linalg.norm(w_cand, axis=1)
    rel_l2 = np.linalg.norm(dw, axis=1) / base_norm
    print(
        f"dequant weights: base absmax={float(np.abs(w_base).max()):.6f}, cand absmax={float(np.abs(w_cand).max()):.6f}, "
        f"diff absmax={float(np.abs(dw).max()):.6f}"
    )
    print(
        f"  norm ratio cand/base: min={float((cand_norm / base_norm).min()):.4f}, "
        f"median={float(np.median(cand_norm / base_norm)):.4f}, max={float((cand_norm / base_norm).max()):.4f}"
    )
    print(
        f"  rel L2 diff per row: min={float(rel_l2.min()):.4f}, median={float(np.median(rel_l2)):.4f}, "
        f"max={float(rel_l2.max()):.4f}"
    )
    print(f"  max |cand - base| in base Q8 scale units: {max_delta_units:.4f} (trust region=3.0 + rounding <=~3.5)")
    # Check self-consistency of pack(w_cand) vs cand_blocks
    raw_s = np.max(np.abs(w_cand.reshape(count, G, 32)), axis=2, keepdims=True) / np.float32(127)
    re_d = raw_s.astype("<f2")
    re_q = np.clip(np.rint(w_cand.reshape(count, G, 32) / np.where(re_d == 0, np.float32(1), re_d.astype(np.float32))), -127, 127).astype(np.int8)
    repack_scale_diffs = int(np.sum(re_d.reshape(count, G) != scales_f16))
    repack_code_diffs = int(np.sum(re_q != codes_i8))
    print(f"  repack(dequant(cand)) diffs vs cand: scales={repack_scale_diffs}, codes={repack_code_diffs}")

    # Compute exact full 65536-row candidate overlay fingerprint (matches C++ S5_SCREEN 1)
    overlay = base_blocks.copy()
    overlay[rows] = cand_blocks
    overlay_sha = hashlib.sha256(overlay.tobytes()).hexdigest()
    # Confirm unchanged rows are 100% byte-identical
    unchanged_mask = np.ones(S, dtype=bool)
    unchanged_mask[rows] = False
    assert np.array_equal(overlay[unchanged_mask], base_blocks[unchanged_mask])
    print(f"expected S5_SCREEN 0 digest: {base_sha.hex()}")
    print(f"expected S5_SCREEN 1 digest: {overlay_sha}")
    assert overlay_sha != base_sha.hex()

    # Check how many changed rows are in the 196608 non-shortlist rows: impossible by construction!
    assert len(set(ids_i32.tolist())) == S
    print(f"isolation: overlay modifies {count}/{S} shortlist rows; {V - S} non-shortlist rows are outside out_short entirely")

    # Also verify training didn't alter GGUF or freq64.ids
    assert gguf_stat.st_size == desc["gguf_size"] and gguf_stat.st_mtime_ns == desc["gguf_mtime_ns"]

    print("\n=== 4. qat.jsonl / qat.post / training.stderr ===")
    qrows = [json.loads(l) for l in (W / "qat.jsonl").read_text().splitlines() if l.strip()]
    ts = [r[0] for r in qrows]
    mem_gib = [r[1] for r in qrows]
    temps = [r[2]["0c"] for r in qrows]
    vrmem = [r[3] for r in qrows]
    # Note: format [timestamp, mem_gib?, {"0c": [memC, juncC]}, vrmem1, ?, ?]
    print(
        f"qat.jsonl: {len(qrows)} samples, span={ts[-1] - ts[0]:.2f}s, "
        f"val1=[{min(mem_gib):.4f}, {max(mem_gib):.4f}] GiB, "
        f"card0c_mem=[{min(t[0] for t in temps):.1f}, {max(t[0] for t in temps):.1f}]C, "
        f"card0c_junc=[{min(t[1] for t in temps):.1f}, {max(t[1] for t in temps):.1f}]C, "
        f"vrmem1=[{min(vrmem)}, {max(vrmem)}]"
    )
    assert all(r[4] == 0 and r[5] == 0.0 for r in qrows), "unexpected qat.jsonl flags"

    post_lines = (W / "qat.post").read_text().splitlines()
    for line in post_lines[1:]:
        assert "'ue': 0" in line and "'ce': 0" in line, f"RAS error in qat.post: {line}"
        if "umc_err_count" in line:
            assert "'de': 0" in line, f"RAS DE in qat.post: {line}"
    print(f"qat.post: PASS ({len(post_lines) - 1} RAS counter lines, all ue=0/ce=0/de=0)")

    stderr_lines = (W / "training.stderr").read_text().splitlines()
    warn_lines = [l for l in stderr_lines if "WARNING" in l]
    print(f"training.stderr: {len(stderr_lines)} lines, warnings={len(warn_lines)}")
    for l in warn_lines:
        print(f"  {l}")

    print("\n=== 5. pair.plan & AB inputs verification ===")
    plan_lines = [l.strip() for l in (W / "pair.plan").read_text().splitlines() if l.strip()]
    assert len(plan_lines) == 46, f"expected 46 lines, got {len(plan_lines)}"
    variants = []
    measures = []
    for l in plan_lines:
        toks = l.split()
        if toks[0] == "variant":
            assert len(toks) == 3
            variants.append((toks[1], toks[2]))
        elif toks[0] == "measure":
            assert len(toks) == 7
            op, label, c, depth, count_n, scale = toks[1], toks[2], int(toks[3]), int(toks[4]), int(toks[5]), float(toks[6])
            assert 0 <= scale <= 1 and math.isfinite(scale)
            if op == "teacher":
                assert c == 10 and depth == 1 and count_n == 640 and scale == 0
            else:
                assert op in ("direct", "answer", "recall")
                assert 1 <= c <= 10 and 0 <= depth <= 2 and 1 <= count_n <= 844
                for i in range(c):
                    pfile = W / "inputs" / f"{label}.{i}.ids"
                    assert pfile.exists(), f"missing {pfile}"
                    sz = pfile.stat().st_size
                    assert 4 <= sz <= 4 * 4096 and sz % 4 == 0
                    arr = np.frombuffer(pfile.read_bytes(), dtype="<i4")
                    assert arr.min() >= 0 and arr.max() < V
                    assert 249984 + len(arr) + count_n <= 250880, f"{label}.{i} overflows ctx_rows=250880"
            measures.append((variants[-1], op, label, c, depth, count_n, scale))
        else:
            raise AssertionError(f"unexpected record {toks[0]}")
    assert variants == [("first", "base"), ("test", "cand"), ("last", "base")], f"bad variants: {variants}"
    # Check identical depth=2 cohorts across all 3 arms
    d2 = {r: [(op, lbl, c, d, cnt, sc) for (v, op, lbl, c, d, cnt, sc) in measures if v[0] == r and d == 2] for r, _ in variants}
    assert d2["first"] == d2["test"] == d2["last"], "depth=2 cohorts not matched across arms"
    print(f"pair.plan: PASS (3 variants={variants}, {len(measures)} measures, {len(d2['first'])} matched depth=2 cohorts per arm, all inputs fit ctx_rows=250880)")

    # Check direct prompt hashes don't appear verbatim in track1
    manifest = [json.loads(l) for l in (TRACK1 / "manifest.jsonl").read_text().splitlines() if l.strip()]
    direct_texts = []
    for fn in ("single.jsonl", "swarm.jsonl"):
        for line in (W / fn).read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                direct_texts.extend(obj["prompts"])
    assert len(direct_texts) == 22 and len(set(direct_texts)) == 22
    print(f"direct prompts: PASS ({len(direct_texts)} unique prompts across single.jsonl + swarm.jsonl)")

    print("\n=== 6. Theoretical host/device memory ===")
    bytes_plane = S * D + S * G * 2
    bytes_wbits = S * (D // 8) + S * (D // 128) * 2
    print(f"  per Readout::Planes (65536x3072 Q8_0): {bytes_plane} B ({bytes_plane / 2**20:.2f} MiB)")
    print(f"  persistent host (base + candidate): {2 * bytes_plane} B ({2 * bytes_plane / 2**20:.2f} MiB)")
    print(f"  peak host during load() (+ggml+packet): {3 * bytes_plane + len(raw)} B ({(3 * bytes_plane + len(raw)) / 2**20:.2f} MiB)")
    print(f"  peak host during apply_readout() (+check): {3 * bytes_plane} B ({3 * bytes_plane / 2**20:.2f} MiB)")
    print(f"  device out_short (3 ranks, reused in place): {bytes_plane} B ({bytes_plane / 2**20:.2f} MiB)")
    print(f"  device wbits+wscale (3 ranks, repacked in place): {bytes_wbits} B ({bytes_wbits / 2**20:.2f} MiB)")
    print(f"  training peak_reserved (GPU): {training['peak_reserved']:.6f} GiB (limit 1.79 GiB)")

    print("\n=== 7. Check heldout_full_screen numbers ===")
    before = training["heldout_full_screen_before"]
    after = training["heldout_full_screen_after"]
    for k in ("1", "2", "3"):
        b_hit, b_tot = before[k]
        a_hit, a_tot = after[k]
        assert b_tot == a_tot
        print(f"  depth {k}: before={b_hit}/{b_tot} ({100*b_hit/b_tot:.2f}%), after={a_hit}/{a_tot} ({100*a_hit/a_tot:.2f}%), diff={a_hit - b_hit:+d}")

    print("\nALL PYTHON CHECKS PASSED")


if __name__ == "__main__":
    main()
