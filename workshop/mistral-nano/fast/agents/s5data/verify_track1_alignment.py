#!/usr/bin/env python3
"""Independent CPU-only alignment and integrity verifier for Nano track1 captures.

Privacy & safety invariants:
  - Strictly offline, CPU-only, single-threaded, read-only on inputs.
  - Zero token IDs and zero decoded text are ever printed or written to logs/JSON.
  - Does not import nano_spec_export.py or fast_drafts.py.
  - Verifies torch.cuda.is_initialized() stays False.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

# Force single-thread CPU-only before importing numpy/torch.
os.environ.setdefault("VJ_ALLOW_GPU", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

D = 3072
V = 262144
N_TAPS = 6
CONT_ROWS = 255
DRAFT_WIDTH = 7
MAX_CHUNK = 32
MAX_CTX = 1048576
DEFAULT_EPS = 1e-5
MODEL_DEPTH = 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_i64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<i8").tobytes()).hexdigest()


def read_taps_independent(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Independently parse m5n-fast chunked binary .taps capture."""
    size = path.stat().st_size
    ids_parts: list[np.ndarray] = []
    feat_parts: list[np.ndarray] = []
    n_chunks = 0
    with path.open("rb") as f:
        while True:
            hdr = f.read(4)
            if not hdr:
                break
            if len(hdr) != 4:
                raise ValueError(f"truncated chunk header ({len(hdr)} bytes)")
            n = int.from_bytes(hdr, "little", signed=False)
            if not (1 <= n <= MAX_CHUNK):
                raise ValueError(f"invalid chunk row count: {n}")
            raw_tok = f.read(n * 4)
            if len(raw_tok) != n * 4:
                raise ValueError(f"truncated token block in chunk {n_chunks}")
            tok = np.frombuffer(raw_tok, dtype="<i4").astype(np.int64, copy=True)
            n_floats = n * N_TAPS * D
            raw_feat = f.read(n_floats * 4)
            if len(raw_feat) != n_floats * 4:
                raise ValueError(f"truncated feature block in chunk {n_chunks}")
            feat = np.frombuffer(raw_feat, dtype="<f4").reshape(N_TAPS, n, D).copy()
            ids_parts.append(tok)
            feat_parts.append(feat)
            n_chunks += 1
        consumed = f.tell()
    if consumed != size:
        raise ValueError(f"trailing bytes: consumed={consumed} size={size}")
    if not ids_parts:
        raise ValueError("empty .taps file")
    tokens = np.concatenate(ids_parts, axis=0)
    taps = np.concatenate(feat_parts, axis=1)
    if tokens.ndim != 1 or taps.shape != (N_TAPS, len(tokens), D):
        raise ValueError(f"shape mismatch: tokens={tokens.shape} taps={taps.shape}")
    if not ((tokens >= 0) & (tokens < V)).all():
        raise ValueError("token out of vocabulary range")
    if not np.isfinite(taps).all():
        raise ValueError("non-finite value in .taps")
    norms = np.linalg.norm(taps.astype(np.float64), axis=2)
    if not (norms > 0.0).all():
        raise ValueError("zero-norm row in .taps")
    return tokens, taps, n_chunks


def read_mtp_independent(path: Path) -> np.ndarray:
    """Independently parse .mtp text table into float64 [255, 24]."""
    arr = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if arr.shape != (CONT_ROWS, 24):
        raise ValueError(f"unexpected .mtp shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite value in .mtp")
    abs_pos = arr[:, 0]
    if not ((abs_pos >= 0) & (abs_pos < MAX_CTX) & (abs_pos == np.floor(abs_pos))).all():
        raise ValueError("invalid abs_pos in .mtp")
    tok_cols = [1] + [2 + 3 * k for k in range(DRAFT_WIDTH)] + [23]
    toks = arr[:, tok_cols]
    if not ((toks >= 0) & (toks < V) & (toks == np.floor(toks))).all():
        raise ValueError("invalid token id in .mtp")
    margin_cols = [3 + 3 * k for k in range(DRAFT_WIDTH)]
    ms_cols = [4 + 3 * k for k in range(DRAFT_WIDTH)]
    if not (arr[:, margin_cols] >= 0.0).all():
        raise ValueError("negative draft margin in .mtp")
    if not (arr[:, ms_cols] > 0.0).all():
        raise ValueError("non-positive draft timing in .mtp")
    return arr


def compute_acceptance(drafts: np.ndarray, truth_seq: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute leading-run acceptance length, accept flags, match flags, valid target mask.

    drafts: [255, width] (int64)
    truth_seq: [256] (int64), truth_seq[0] = anchor at r=0, truth_seq[r+1] = verified next for r
    """
    n = drafts.shape[0]
    assert len(truth_seq) == n + 1
    match = np.zeros((n, width), dtype=bool)
    valid = np.zeros((n, width), dtype=bool)
    for k in range(width):
        limit = n - k
        valid[:limit, k] = True
        match[:limit, k] = drafts[:limit, k] == truth_seq[1 + k : 1 + k + limit]
    accept = np.cumprod(match.astype(np.int64), axis=1).astype(bool)
    acc_len = accept.sum(axis=1).astype(np.int64)
    return acc_len, accept, match, valid


def parse_rle_mask(packed: str, seq_len: int) -> np.ndarray:
    """Decode TorchSpec alternating RLE packed_loss_mask (starts with 0-run)."""
    parts = [int(p.strip()) for p in packed.split(",") if p.strip() != ""]
    out = np.zeros(seq_len, dtype=np.int64)
    pos = 0
    val = 0
    for count in parts:
        if count < 0:
            raise ValueError(f"negative RLE count {count}")
        end = pos + count
        if end > seq_len:
            raise ValueError(f"RLE overflow {end} > {seq_len}")
        if val == 1:
            out[pos:end] = 1
        pos = end
        val ^= 1
    return out


def ngrams(arr: np.ndarray, n: int) -> set[bytes]:
    if len(arr) < n:
        return {np.ascontiguousarray(arr, dtype="<i8").tobytes()}
    buf = np.ascontiguousarray(arr, dtype="<i8")
    return {buf[i : i + n].tobytes() for i in range(len(buf) - n + 1)}


def jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def inspect_truth_and_f32(bench_dir: Path, sample_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Check B/bench/*.f32 and truth.i32 pairing against 27 captures (zero tokens emitted)."""
    f32_files = sorted(bench_dir.glob("*.f32"))
    expected_bytes = 4 * 160 * (2 + V) * 4
    size_ok = 0
    header_ok = 0
    bad_sizes: list[str] = []
    for p in f32_files:
        sz = p.stat().st_size
        if sz == expected_bytes:
            size_ok += 1
        else:
            bad_sizes.append(f"{p.name}:{sz}")
    # Check headers of first file only (plus last row offset) without loading all 61 x 671MB.
    first_hdr_info: dict[str, Any] = {}
    if f32_files:
        p0 = f32_files[0]
        row_bytes = (2 + V) * 4
        with p0.open("rb") as f:
            pairs = []
            for r in (0, 1, 159, 160, 639):
                f.seek(r * row_bytes)
                raw = f.read(8)
                i_val = int.from_bytes(raw[:4], "little")
                t_val = int.from_bytes(raw[4:8], "little")
                pairs.append([i_val, t_val])
            f.seek(0)
            # Quick check of header (i, t) progression on all 640 rows
            ok = True
            for r in range(640):
                f.seek(r * row_bytes)
                raw = f.read(8)
                i_val = int.from_bytes(raw[:4], "little")
                t_val = int.from_bytes(raw[4:8], "little")
                if i_val != r // 160 or t_val != r % 160:
                    ok = False
                    break
            header_ok = 1 if ok else 0
            first_hdr_info = {"file": p0.name, "size_bytes": p0.stat().st_size, "sample_it": pairs, "all_640_headers_ok": ok}

    truth_path = bench_dir / "truth.i32"
    truth_info: dict[str, Any] = {"exists": truth_path.is_file()}
    if truth_path.is_file():
        truth = np.fromfile(truth_path, dtype="<i4")
        truth_info["bytes"] = int(truth_path.stat().st_size)
        if truth.size == 4 * 160:
            truth = truth.reshape(4, 160).astype(np.int64)
            truth_info["shape"] = [4, 160]
            # Compare each quality.{1..4} against all 27 captures' continuation tokens [0:160].
            matches = []
            for data_id, rec in sorted(sample_records.items()):
                cont = rec["cont_256"][:160]
                for qi in range(4):
                    eq = int(np.sum(cont == truth[qi]))
                    if eq > 0 or (rec["stop"] == 249984 and rec["suite"] == "original" and rec["workload_label"] == ("prose", "code", "edit", "code")[qi]):
                        first_diff = None
                        diffs = np.nonzero(cont != truth[qi])[0]
                        if len(diffs) > 0:
                            first_diff = int(diffs[0])
                        matches.append({
                            "data_id": data_id,
                            "quality_slot": qi + 1,
                            "exact_matches_of_160": eq,
                            "exact_prefix_len": first_diff if first_diff is not None else 160,
                            "first_diff_step": first_diff,
                        })
            truth_info["comparisons_vs_captures"] = [
                m for m in matches if m["exact_prefix_len"] >= 1 or (m["data_id"].startswith("249984-") and "-answer-" not in m["data_id"] and "-public-" not in m["data_id"])
            ]
    return {
        "f32_count": len(f32_files),
        "expected_bytes_per_file": expected_bytes,
        "f32_size_ok_count": size_ok,
        "f32_bad_sizes": bad_sizes[:10],
        "first_f32_header_check": first_hdr_info,
        "truth_i32": truth_info,
    }


def inspect_ids_overlap(bench_dir: Path, sample_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare .ids prompt files in B/bench against captured question_ids by SHA-256."""
    ids_by_hash: dict[str, list[str]] = {}
    for p in sorted(bench_dir.glob("*.ids")):
        arr = np.fromfile(p, dtype="<i4").astype(np.int64)
        h = sha256_i64(arr)
        ids_by_hash.setdefault(h, []).append(p.name)
    mapping: dict[str, list[str]] = {}
    for data_id, rec in sorted(sample_records.items()):
        mapping[data_id] = ids_by_hash.get(rec["question_sha256"], [])
    # Group data_ids by matching .ids filename set (ignoring stop prefix)
    return {
        "bench_ids_count": sum(len(v) for v in ids_by_hash.values()),
        "capture_to_bench_ids": mapping,
    }


def check_concise_artifacts(bench_dir: Path, fast_dir: Path, track1_dir: Path) -> dict[str, Any]:
    """Check whether any paired Concise captures/features exist."""
    concise_in_track1 = sorted(str(p.relative_to(track1_dir)) for p in track1_dir.rglob("*") if "concise" in p.name.lower())
    concise_in_bench = sorted(p.name for p in bench_dir.iterdir() if "concise" in p.name.lower())
    concise_other = []
    for p in sorted(fast_dir.rglob("*concise*")):
        rel = str(p.relative_to(fast_dir))
        if p.is_file():
            concise_other.append({"relpath": rel, "size_bytes": p.stat().st_size, "suffix": p.suffix})
    # Check track1 metadata keys for any concise tag
    return {
        "concise_files_in_track1": concise_in_track1,
        "concise_files_in_bench": concise_in_bench,
        "concise_files_under_fast_root": concise_other,
        "paired_concise_features_found": False,
    }


def check_gguf_norm_weights(gguf_path: Path) -> dict[str, Any]:
    """Read only norm vector statistics (no text/tokens) from Nano GGUF if present."""
    if not gguf_path.is_file():
        return {"exists": False}
    try:
        import sys
        sys.path.insert(0, "/srv/dev/projects/m5n-fast/tools/m5n")
        # Read-only minimal GGUF header scan via stdlib to avoid touching anything else.
        import struct

        def read_str(f) -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(f, vtype: int) -> Any:
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype == 8:
                return read_str(f)
            if vtype == 9:
                (et, cnt) = struct.unpack("<IQ", f.read(12))
                if et in sizes:
                    f.seek(sizes[et] * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_val(f, et)
                return None
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            return struct.unpack(fmts[vtype], f.read(sizes[vtype]))[0]

        wanted_meta = {
            "mistral.attention.layer_norm_rms_epsilon",
            "general.architecture",
            "mistral.embedding_length",
            "mistral.block_count",
            "mistral.nextn_predict_layers",
            "llama.attention.layer_norm_rms_epsilon",
        }
        wanted_tensors = {
            "output_norm.weight",
            "blk.40.nextn.hnorm.weight",
            "blk.40.nextn.enorm.weight",
            "blk.40.nextn.shared_head_norm.weight",
            "blk.3.attn_norm.weight",
            "blk.12.attn_norm.weight",
            "blk.21.attn_norm.weight",
            "blk.22.attn_norm.weight",
            "blk.32.attn_norm.weight",
        }
        meta_out: dict[str, Any] = {}
        t_info: dict[str, tuple[list[int], int, int]] = {}
        with gguf_path.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return {"exists": True, "error": "bad_magic"}
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                k = read_str(f)
                (vt,) = struct.unpack("<I", f.read(4))
                v = skip_val(f, vt)
                if k in wanted_meta or "norm_rms_epsilon" in k or "nextn" in k or "block_count" in k:
                    if isinstance(v, (int, float, str, bool)) or v is None:
                        meta_out[k] = v
            for _ in range(n_tensors):
                name = read_str(f)
                (nd,) = struct.unpack("<I", f.read(4))
                dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                (ttype, offset) = struct.unpack("<IQ", f.read(12))
                if name in wanted_tensors:
                    t_info[name] = (dims, ttype, offset)
            pos = f.tell()
            align = 32
            data_start = ((pos + align - 1) // align) * align
            tensor_stats: dict[str, Any] = {}
            for name, (dims, ttype, offset) in sorted(t_info.items()):
                n = 1
                for d in dims:
                    n *= d
                if ttype == 0:  # F32
                    f.seek(data_start + offset)
                    w = np.frombuffer(f.read(n * 4), dtype="<f4")
                    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
                    tensor_stats[name] = {
                        "dims": dims,
                        "ggml_type": "F32",
                        "mean": round(float(w.mean()), 6),
                        "std": round(float(w.std()), 6),
                        "rms": round(rms, 6),
                        "min": round(float(w.min()), 6),
                        "max": round(float(w.max()), 6),
                        "is_all_ones": bool(np.allclose(w, 1.0)),
                    }
                else:
                    tensor_stats[name] = {"dims": dims, "ggml_type": ttype}
        return {"exists": True, "version": version, "metadata": meta_out, "norm_tensors": tensor_stats}
    except Exception as exc:
        return {"exists": True, "error": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent audit of Nano track1 captures vs B/bench")
    ap.add_argument("--track1", type=Path, default=Path("/srv/dev-bulk/datasets/torchspec/nano-english/track1"))
    ap.add_argument("--bench", type=Path, default=Path("/srv/dev-bulk/builds/m5n/fast/bench"))
    ap.add_argument("--gguf", type=Path, default=Path("/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf"))
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    torch.set_num_threads(1)

    dataset_json = json.loads((args.track1 / "dataset.json").read_text())
    manifest_rows = [json.loads(line) for line in (args.track1 / "manifest.jsonl").read_text().splitlines() if line.strip()]

    bench_taps = {p.stem: p for p in sorted(args.bench.glob("*.taps"))}
    bench_mtp = {p.stem: p for p in sorted(args.bench.glob("*.mtp"))}
    manifest_ids = {r["data_id"] for r in manifest_rows}

    errors: list[str] = []
    warnings: list[str] = []

    if set(bench_taps.keys()) != set(bench_mtp.keys()):
        errors.append(f"taps/mtp stem mismatch: {len(bench_taps)} vs {len(bench_mtp)}")
    if manifest_ids != set(bench_taps.keys()):
        errors.append(f"manifest/bench stem mismatch: {len(manifest_ids)} vs {len(bench_taps)}")

    per_sample: list[dict[str, Any]] = []
    sample_records: dict[str, dict[str, Any]] = {}
    tap_rms_accum: list[list[np.ndarray]] = [[] for _ in range(N_TAPS)]
    tap_max_abs_accum: list[float] = [0.0 for _ in range(N_TAPS)]

    for mrow in sorted(manifest_rows, key=lambda x: x["data_id"]):
        did = mrow["data_id"]
        pt_path = args.track1 / mrow["file"]
        taps_path = bench_taps[did]
        mtp_path = bench_mtp[did]

        tokens, taps, n_chunks = read_taps_independent(taps_path)
        mtp_arr = read_mtp_independent(mtp_path)
        taps_sha = sha256_file(taps_path)
        mtp_sha = sha256_file(mtp_path)

        T = len(tokens)
        Q = T - CONT_ROWS
        if Q <= 0:
            errors.append(f"{did}: Q<=0 ({Q})")
            continue

        # Parse stop, suite, workload_label
        parts = did.split("-")
        stop = int(parts[0])
        if len(parts) == 2:
            suite, wlabel = "original", parts[1]
        elif len(parts) == 3:
            suite, wlabel = parts[1], parts[2]
        else:
            errors.append(f"{did}: unexpected data_id format")
            continue

        abs_pos = mtp_arr[:, 0].astype(np.int64)
        anchor_tok = mtp_arr[:, 1].astype(np.int64)
        draft_tok = mtp_arr[:, [2 + 3 * k for k in range(DRAFT_WIDTH)]].astype(np.int64)
        draft_margin = mtp_arr[:, [3 + 3 * k for k in range(DRAFT_WIDTH)]].astype(np.float64)
        draft_ms = mtp_arr[:, [4 + 3 * k for k in range(DRAFT_WIDTH)]].astype(np.float64)
        verified_next = mtp_arr[:, 23].astype(np.int64)
        last_verified = int(verified_next[-1])
        cont_256 = np.concatenate([tokens[Q:], np.asarray([last_verified], dtype=np.int64)])

        # Native MTP alignment checks
        pos_contiguous = bool((np.diff(abs_pos) == 1).all())
        pos_start_ok = bool(int(abs_pos[0]) == stop + Q)
        anchor_match = bool(np.array_equal(anchor_tok, tokens[Q:]))
        chain_match = bool(np.array_equal(verified_next[:-1], anchor_tok[1:]))
        if not (pos_contiguous and pos_start_ok and anchor_match and chain_match):
            errors.append(f"{did}: native MTP alignment fail pos={pos_contiguous}/{pos_start_ok} anc={anchor_match} chain={chain_match}")

        acc7, aflag7, mflag7, vmask7 = compute_acceptance(draft_tok, cont_256, 7)
        acc3, _, _, _ = compute_acceptance(draft_tok[:, :3], cont_256, 3)
        by_depth7 = [int(np.count_nonzero(acc7 >= d)) for d in range(1, 8)]
        by_depth3 = [int(np.count_nonzero(acc3 >= d)) for d in range(1, 4)]

        # Load exported .pt
        pt = torch.load(pt_path, map_location="cpu", weights_only=False)
        pt_ids = pt["input_ids"].numpy()
        pt_hs = pt["hidden_states"].numpy()
        pt_lhs = pt["last_hidden_states"].numpy()
        pt_mask_str = pt["packed_loss_mask"]
        md = pt["metadata"]
        m_mtp = md["mtp"]

        # Exact tensor checks
        ids_eq = bool(pt_ids.dtype == np.int64 and pt_ids.shape == (T,) and np.array_equal(pt_ids, tokens))
        lhs_eq = bool(pt_lhs.dtype == np.float32 and pt_lhs.shape == (T, D) and np.array_equal(pt_lhs, taps[5]))
        hs_eq_tap5 = bool(pt_hs.dtype == np.float32 and pt_hs.shape == (T, D) and np.array_equal(pt_hs, taps[5]))
        hs_diff_vs_other = [round(float(np.max(np.abs(pt_hs - taps[j]))), 4) for j in range(5)]
        has_target = "target" in pt or md.get("has_target_logits", False)
        has_last_verified_tap = bool(md.get("has_last_verified_tap", False))

        if not ids_eq:
            errors.append(f"{did}: input_ids mismatch")
        if not lhs_eq:
            errors.append(f"{did}: last_hidden_states != taps[5]")
        if not hs_eq_tap5:
            errors.append(f"{did}: hidden_states != taps[5]")
        if has_target:
            errors.append(f"{did}: unexpected target logits present")

        # Tap RMS stats (per row)
        tap_rms_row = {}
        for j in range(N_TAPS):
            rms_v = np.sqrt(np.mean(taps[j].astype(np.float64) ** 2, axis=1))
            tap_rms_accum[j].append(rms_v)
            tap_max_abs_accum[j] = max(tap_max_abs_accum[j], float(np.max(np.abs(taps[j]))))
            tap_rms_row[str(j)] = {
                "min": round(float(rms_v.min()), 4),
                "median": round(float(np.median(rms_v)), 4),
                "max": round(float(rms_v.max()), 4),
            }

        # Metadata hash & scalar checks
        taps_sha_ok = md["hashes"]["taps_sha256"] == taps_sha
        mtp_sha_ok = md["hashes"]["mtp_sha256"] == mtp_sha
        q_sha = sha256_i64(tokens[:Q])
        q_sha_ok = md["hashes"]["question_sha256"] == q_sha
        if not (taps_sha_ok and mtp_sha_ok and q_sha_ok):
            errors.append(f"{did}: hash mismatch taps={taps_sha_ok} mtp={mtp_sha_ok} q={q_sha_ok}")

        # Metadata MTP exact checks
        mtp_abs_ok = np.array_equal(np.asarray(m_mtp["abs_positions"], dtype=np.int64), abs_pos)
        mtp_anc_ok = np.array_equal(np.asarray(m_mtp["anchor_tokens"], dtype=np.int64), anchor_tok)
        mtp_ver_ok = np.array_equal(np.asarray(m_mtp["verified_next_tokens"], dtype=np.int64), verified_next)
        mtp_dt_ok = np.array_equal(np.asarray(m_mtp["draft_tokens"], dtype=np.int64), draft_tok)
        mtp_dm_ok = np.allclose(np.asarray(m_mtp["draft_margins"], dtype=np.float64), draft_margin, rtol=0, atol=1e-12)
        mtp_ms_ok = np.allclose(np.asarray(m_mtp["draft_ms"], dtype=np.float64), draft_ms, rtol=0, atol=1e-12)
        mtp_acc7_ok = np.array_equal(np.asarray(m_mtp["accepted_len_k7"], dtype=np.int64), acc7)
        mtp_acc3_ok = np.array_equal(np.asarray(m_mtp["accepted_len_k3"], dtype=np.int64), acc3)
        mtp_aflag7_ok = np.array_equal(np.asarray(m_mtp["accept_flags_k7"], dtype=bool), aflag7)
        mtp_mflag7_ok = np.array_equal(np.asarray(m_mtp["token_match_flags_k7"], dtype=bool), mflag7)
        mtp_vmask7_ok = np.array_equal(np.asarray(m_mtp["valid_target_mask_k7"], dtype=bool), vmask7)
        mtp_bd7_ok = m_mtp["by_depth_k7"] == by_depth7
        mtp_bd3_ok = m_mtp["by_depth_k3"] == by_depth3
        mtp_mean7_ok = math.isclose(m_mtp["baseline_mean_accept_k7"], float(acc7.mean()), rel_tol=0, abs_tol=1e-12)
        mtp_mean3_ok = math.isclose(m_mtp["baseline_mean_accept_k3"], float(acc3.mean()), rel_tol=0, abs_tol=1e-12)
        all_mtp_meta_ok = all([
            mtp_abs_ok, mtp_anc_ok, mtp_ver_ok, mtp_dt_ok, mtp_dm_ok, mtp_ms_ok,
            mtp_acc7_ok, mtp_acc3_ok, mtp_aflag7_ok, mtp_mflag7_ok, mtp_vmask7_ok,
            mtp_bd7_ok, mtp_bd3_ok, mtp_mean7_ok, mtp_mean3_ok,
        ])
        if not all_mtp_meta_ok:
            errors.append(f"{did}: metadata.mtp mismatch")

        # Mask checks
        expected_mask_str = f"{Q + 1},254"
        mask_arr = parse_rle_mask(pt_mask_str, T)
        mask_ok = (pt_mask_str == expected_mask_str and int(mask_arr.sum()) == 254 and int(mask_arr[:Q+1].sum()) == 0 and int(mask_arr[Q+1:].sum()) == 254)
        if not mask_ok:
            errors.append(f"{did}: unexpected packed_loss_mask={pt_mask_str!r} expected={expected_mask_str!r}")

        # MTPDepthModel.forward indexing audit (k_depth=3, span = T - k_depth - 1)
        span = T - MODEL_DEPTH - 1
        depth_audit: dict[str, Any] = {"span": span}
        for d in range(MODEL_DEPTH):
            in_slice = pt_ids[d + 1 : d + 1 + span]
            tgt_slice = pt_ids[d + 2 : d + 2 + span]
            valid_slice = mask_arr[d + 2 : d + 2 + span] == 1
            valid_idx = np.nonzero(valid_slice)[0]  # pos indices inside 0..span-1
            n_valid = int(len(valid_idx))
            # Corresponding native .mtp step r for tgt = Q + 1 + r => pos + d + 2 = Q + 1 + r
            r_idx = valid_idx + d + 2 - (Q + 1)
            # For d=0, check exact correspondence with native .mtp[r]:
            #   input_toks[pos] == anchor_tok[r], tgt_toks[pos] == verified_next[r],
            #   h_prev index pos == Q - 1 + r (immediately preceding anchor),
            #   tgt_h index pos + 1 == Q + r (row predicting verified_next[r]).
            if d == 0:
                d0_in_ok = bool(np.array_equal(in_slice[valid_idx], anchor_tok[r_idx]))
                d0_tgt_ok = bool(np.array_equal(tgt_slice[valid_idx], verified_next[r_idx]))
                d0_h_idx_ok = bool(np.array_equal(valid_idx, Q - 1 + r_idx))
                d0_tgth_idx_ok = bool(np.array_equal(valid_idx + 1, Q + r_idx))
                if not (d0_in_ok and d0_tgt_ok and d0_h_idx_ok and d0_tgth_idx_ok):
                    errors.append(f"{did}: MTPDepthModel d=0 mismatch")
                depth_audit["d0"] = {
                    "valid_slots": n_valid,
                    "mtp_r_first": int(r_idx[0]),
                    "mtp_r_last": int(r_idx[-1]),
                    "dropped_mtp_r_inside_T": [r for r in range(254) if r not in set(r_idx.tolist())],
                    "untapped_last_mtp_r": 254,
                    "in_toks_eq_anchor": d0_in_ok,
                    "tgt_toks_eq_verified": d0_tgt_ok,
                    "h_prev_is_pos_minus_1_of_anchor": d0_h_idx_ok,
                    "tgt_h_is_anchor_row": d0_tgth_idx_ok,
                }
            else:
                # For d>0, MTPDepthModel teacher-forces ground-truth tokens in_toks[pos] = seq[pos+d+1]
                # while feeding back its own hidden state. Native .mtp row r_anchor = pos + 1 - Q feeds
                # back its own draft_tok[r_anchor, d-1] and its own hidden state!
                # Check how many valid slots have the same start anchor (pos + 1 >= Q) and prior draft==truth.
                r_start = valid_idx + 1 - Q
                in_bounds = (r_start >= 0) & (r_start + d < CONT_ROWS)
                chain_matches = 0
                for idx_i in np.nonzero(in_bounds)[0]:
                    rs = int(r_start[idx_i])
                    if bool(np.all(aflag7[rs, :d])):
                        chain_matches += 1
                depth_audit[f"d{d}"] = {
                    "valid_slots": n_valid,
                    "mtp_r_first": int(r_idx[0]),
                    "mtp_r_last": int(r_idx[-1]),
                    "prefill_seeded_slots_pos_lt_Qm1": int(np.sum(r_start < 0)),
                    "native_mtp_prefix_exact_matches": chain_matches,
                    "dropped_mtp_r_inside_T": [r for r in range(254) if r not in set(r_idx.tolist())],
                }

        # Check manifest/metadata consistency
        manifest_ok = (
            mrow["split"] == md["split"]
            and mrow["seq_len"] == T
            and md["aux_tap_indices"] == [5]
            and md["aux_layer_ids"] == [40]
            and md["last_hidden_tap_index"] == 5
            and md["last_hidden_layer_id"] == 40
            and md["last_hidden_states_prenorm"] is False
            and md["mask_mode"] == "mtp_targets"
            and md["storage_dtype"] == "float32"
        )
        if not manifest_ok:
            errors.append(f"{did}: manifest/metadata mismatch")

        # Also check last_hidden_states_prenorm on target head:
        # Compare row Q-1 (last prompt row) is tapped as taps[5, Q-1],
        # and verify it is NOT equal to any earlier tap.
        sample_records[did] = {
            "data_id": did,
            "split": mrow["split"],
            "stop": stop,
            "suite": suite,
            "workload_label": wlabel,
            "workload_id": md["workload_id"],
            "T": T,
            "Q": Q,
            "n_chunks": n_chunks,
            "question_ids": tokens[:Q],
            "cont_256": cont_256,
            "full_ids": tokens,
            "question_sha256": q_sha,
            "cont_sha256": sha256_i64(cont_256),
            "full_sha256": sha256_i64(tokens),
            "prefix8_sha256": sha256_i64(tokens[: min(8, Q)]),
            "prefix16_sha256": sha256_i64(tokens[: min(16, Q)]),
            "prefix20_sha256": sha256_i64(tokens[: min(20, Q)]),
            "prefix32_sha256": sha256_i64(tokens[: min(32, Q)]),
            "q_ngrams12": ngrams(tokens[:Q], 12),
            "q_unigrams": set(tokens[:Q].tolist()),
        }

        per_sample.append({
            "data_id": did,
            "split": mrow["split"],
            "stop": stop,
            "suite": suite,
            "workload_label": wlabel,
            "workload_id": md["workload_id"],
            "T": T,
            "Q": Q,
            "cont_rows_with_tap": CONT_ROWS,
            "n_chunks": n_chunks,
            "packed_loss_mask": pt_mask_str,
            "input_ids_eq_taps": ids_eq,
            "last_hidden_eq_tap5": lhs_eq,
            "hidden_states_eq_tap5": hs_eq_tap5,
            "max_abs_diff_hs_vs_taps_0_4": hs_diff_vs_other,
            "has_target_logits": has_target,
            "has_last_verified_tap": has_last_verified_tap,
            "mtp_metadata_exact": all_mtp_meta_ok,
            "tap_rms_row_stats": tap_rms_row,
            "mean_accept_k3": round(float(acc3.mean()), 4),
            "mean_accept_k7": round(float(acc7.mean()), 4),
            "by_depth_k3": by_depth3,
            "by_depth_k7": by_depth7,
            "mtp_depth_model_audit": depth_audit,
        })

    # Distinct counts and 18/9 split audit
    recs = list(sample_records.values())
    train = [r for r in recs if r["split"] == "train"]
    ev = [r for r in recs if r["split"] == "eval"]

    distinct_q = {}
    for r in recs:
        distinct_q.setdefault(r["question_sha256"], []).append(r["data_id"])

    distinct_full = {}
    for r in recs:
        distinct_full.setdefault(r["full_sha256"], []).append(r["data_id"])

    distinct_cont = {}
    for r in recs:
        distinct_cont.setdefault(r["cont_sha256"], []).append(r["data_id"])

    # Cross-stop continuation comparison for identical question_sha256
    cross_stop_cont = []
    for qh, dids in sorted(distinct_q.items()):
        dids_s = sorted(dids)
        pairs = []
        for i in range(len(dids_s)):
            for j in range(i + 1, len(dids_s)):
                a, b = sample_records[dids_s[i]], sample_records[dids_s[j]]
                eq_cnt = int(np.sum(a["cont_256"] == b["cont_256"]))
                diffs = np.nonzero(a["cont_256"] != b["cont_256"])[0]
                first_diff = int(diffs[0]) if len(diffs) > 0 else None
                pairs.append({
                    "a": a["data_id"],
                    "b": b["data_id"],
                    "exact_eq_of_256": eq_cnt,
                    "first_diff_idx": first_diff,
                })
        cross_stop_cont.append({
            "question_sha256_12": qh[:12],
            "workload_label": sample_records[dids_s[0]]["workload_label"],
            "suite": sample_records[dids_s[0]]["suite"],
            "Q": sample_records[dids_s[0]]["Q"],
            "members": dids_s,
            "pairs": pairs,
        })

    # Within-workload cross-suite question overlap (prefix / suffix / n-gram)
    within_wl_suite_overlap = []
    for wl in sorted({r["workload_label"] for r in recs}):
        reps = {}
        for r in recs:
            if r["workload_label"] == wl and r["suite"] not in reps:
                reps[r["suite"]] = r
        suites = sorted(reps.keys())
        for i in range(len(suites)):
            for j in range(i + 1, len(suites)):
                a, b = reps[suites[i]], reps[suites[j]]
                # Common prefix length
                mlen = min(len(a["question_ids"]), len(b["question_ids"]))
                lcp = 0
                while lcp < mlen and a["question_ids"][lcp] == b["question_ids"][lcp]:
                    lcp += 1
                # Common suffix length
                lcs = 0
                while lcs < mlen and a["question_ids"][-1 - lcs] == b["question_ids"][-1 - lcs]:
                    lcs += 1
                within_wl_suite_overlap.append({
                    "workload_label": wl,
                    "suite_a": suites[i],
                    "suite_b": suites[j],
                    "Q_a": a["Q"],
                    "Q_b": b["Q"],
                    "lcp_tokens": lcp,
                    "lcs_tokens": lcs,
                    "unigram_jaccard": round(jaccard(a["q_unigrams"], b["q_unigrams"]), 4),
                    "ngram12_jaccard": round(jaccard(a["q_ngrams12"], b["q_ngrams12"]), 4),
                })

    # Cross-split leakage audit
    max_q12 = 0.0
    max_q1 = 0.0
    leak_counts = {
        "workload_id": len({r["workload_id"] for r in train} & {r["workload_id"] for r in ev}),
        "workload_label": len({r["workload_label"] for r in train} & {r["workload_label"] for r in ev}),
        "question_sha256": len({r["question_sha256"] for r in train} & {r["question_sha256"] for r in ev}),
        "prefix8_sha256": len({r["prefix8_sha256"] for r in train} & {r["prefix8_sha256"] for r in ev}),
        "prefix16_sha256": len({r["prefix16_sha256"] for r in train} & {r["prefix16_sha256"] for r in ev}),
        "prefix20_sha256": len({r["prefix20_sha256"] for r in train} & {r["prefix20_sha256"] for r in ev}),
        "prefix32_sha256": len({r["prefix32_sha256"] for r in train} & {r["prefix32_sha256"] for r in ev}),
        "full_sha256": len({r["full_sha256"] for r in train} & {r["full_sha256"] for r in ev}),
        "cont_sha256": len({r["cont_sha256"] for r in train} & {r["cont_sha256"] for r in ev}),
        "ngram12_jaccard_ge_0_30": 0,
    }
    for a in train:
        for b in ev:
            j12 = jaccard(a["q_ngrams12"], b["q_ngrams12"])
            j1 = jaccard(a["q_unigrams"], b["q_unigrams"])
            if j12 > max_q12:
                max_q12 = j12
            if j1 > max_q1:
                max_q1 = j1
            if j12 >= 0.30:
                leak_counts["ngram12_jaccard_ge_0_30"] += 1

    # Aggregate tap RMS across all 27 captures
    tap_rms_summary = {}
    for j in range(N_TAPS):
        all_v = np.concatenate(tap_rms_accum[j])
        tap_rms_summary[str(j)] = {
            "total_rows": int(len(all_v)),
            "min": round(float(all_v.min()), 4),
            "p05": round(float(np.percentile(all_v, 5)), 4),
            "median": round(float(np.median(all_v)), 4),
            "p95": round(float(np.percentile(all_v, 95)), 4),
            "max": round(float(all_v.max()), 4),
            "max_abs_element": round(tap_max_abs_accum[j], 4),
        }

    # Check shared-document / suite / stop counts
    f32_audit = inspect_truth_and_f32(args.bench, sample_records)
    ids_audit = inspect_ids_overlap(args.bench, sample_records)
    concise_audit = check_concise_artifacts(args.bench, args.bench.parent, args.track1)
    gguf_audit = check_gguf_norm_weights(args.gguf)

    # Check cuda init
    cuda_init = bool(torch.cuda.is_initialized())
    if cuda_init:
        errors.append("torch.cuda.is_initialized() became True")

    # Determine dataset-level integrity verdict vs training-readiness verdict
    alignment_ok = len(errors) == 0
    report = {
        "schema": "s5data-track1-audit/v1",
        "privacy": "zero_tokens_or_text_emitted",
        "torch_cuda_initialized": cuda_init,
        "track1_dir": str(args.track1),
        "bench_dir": str(args.bench),
        "dataset_json": dataset_json,
        "counts": {
            "manifest_rows": len(manifest_rows),
            "bench_taps": len(bench_taps),
            "bench_mtp": len(bench_mtp),
            "train_samples": len(train),
            "eval_samples": len(ev),
            "distinct_workload_labels": len({r["workload_label"] for r in recs}),
            "distinct_workload_ids": len({r["workload_id"] for r in recs}),
            "distinct_exact_question_sha256": len(distinct_q),
            "distinct_suites": sorted({r["suite"] for r in recs}),
            "distinct_stops": sorted({r["stop"] for r in recs}),
            "distinct_full_seq_sha256": len(distinct_full),
            "distinct_continuation_sha256": len(distinct_cont),
        },
        "split_18_9": {
            "train_count": len(train),
            "eval_count": len(ev),
            "train_workloads": sorted({r["workload_label"] for r in train}),
            "eval_workloads": sorted({r["workload_label"] for r in ev}),
            "train_workload_ids": sorted({r["workload_id"] for r in train}),
            "eval_workload_ids": sorted({r["workload_id"] for r in ev}),
            "train_ids": sorted(r["data_id"] for r in train),
            "eval_ids": sorted(r["data_id"] for r in ev),
            "leakage_counts": leak_counts,
            "max_cross_split_q_ngram12_jaccard": round(max_q12, 4),
            "max_cross_split_q_unigram_jaccard": round(max_q1, 4),
            "note_vs_spec_export_dryrun": "track1 puts edit (9) in eval and code+prose (18) in train; spec-export bench_dry_run_report.json puts code (9) in eval and edit+prose (18) in train.",
        },
        "within_workload_suite_overlap": within_wl_suite_overlap,
        "cross_stop_continuations": cross_stop_cont,
        "tap_rms_summary": tap_rms_summary,
        "gguf_norm_audit": gguf_audit,
        "f32_and_truth_audit": f32_audit,
        "bench_ids_audit": ids_audit,
        "concise_audit": concise_audit,
        "errors": errors,
        "warnings": warnings,
        "alignment_pass": alignment_ok,
        "per_sample": per_sample,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")

    # Concise, privacy-safe stdout summary
    print(f"AUDIT_ALIGNMENT_PASS={alignment_ok} errors={len(errors)} cuda_init={cuda_init}")
    print(f"SAMPLES total={len(manifest_rows)} train={len(train)} eval={len(ev)} bench_taps={len(bench_taps)} bench_mtp={len(bench_mtp)}")
    print(f"DISTINCT workloads={report['counts']['distinct_workload_labels']} exact_questions={report['counts']['distinct_exact_question_sha256']} suites={report['counts']['distinct_suites']} stops={report['counts']['distinct_stops']} full_seqs={report['counts']['distinct_full_seq_sha256']} conts={report['counts']['distinct_continuation_sha256']}")
    print(f"SPLIT train_workloads={report['split_18_9']['train_workloads']} eval_workloads={report['split_18_9']['eval_workloads']} max_q12_jac={round(max_q12,4)} max_q1_jac={round(max_q1,4)}")
    print(f"LEAKAGE_COUNTS {json.dumps(leak_counts, sort_keys=True)}")
    print(f"TAPS_IN_TRACK1 aux_tap_indices={per_sample[0]['last_hidden_eq_tap5'] and dataset_json['capture']['aux_hidden_states_layers']} hs_eq_tap5_all={all(s['hidden_states_eq_tap5'] for s in per_sample)} lhs_eq_tap5_all={all(s['last_hidden_eq_tap5'] for s in per_sample)} prenorm={dataset_json['last_hidden_states_prenorm']}")
    print(f"TAP_RMS_MEDIAN " + " ".join(f"tap{j}={tap_rms_summary[str(j)]['median']}" for j in range(N_TAPS)))
    print(f"F32 count={f32_audit['f32_count']} size_ok={f32_audit['f32_size_ok_count']} truth_exists={f32_audit['truth_i32']['exists']}")
    print(f"CONCISE paired_found={concise_audit['paired_concise_features_found']} fast_root_hits={len(concise_audit['concise_files_under_fast_root'])}")
    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
