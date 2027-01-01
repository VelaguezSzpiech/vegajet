#!/usr/bin/env python3
"""Read-only structural manifest check for existing Mistral 5 Nano capture inputs.

Checks B/bench (.taps/.mtp pairs, .f32 teacher logits, .idx radix captures, .ids files)
and compares against torchspec-vegajet's registered `nano` fleet descriptor.
Emits structural metadata only (zero prompt/response text). Never mutates source files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Verified from /srv/dev/projects/m5n-fast/core/m5n_model.hpp, m5n_spec.hpp,
# /srv/ai/work/mistral5-nano-meta/params.json, and GGUF header inspection.
NANO_SPEC = {
    "dim": 3072,
    "vocab_size": 262144,
    "n_blocks": 40,
    "mtp_block": 40,
    "mtp_depth": 3,
    "taps_count": 6,
    "taps_mixer_blocks": [3, 12, 21, 22, 32],
    "taps_last_is_post_norm": True,
    "continuation_rows": 255,
    "f32_row_bytes": 8 + 262144 * 4,
    "f32_expected_rows": 640,
}

DEFAULT_BENCH = Path("/srv/dev-bulk/builds/m5n/fast/bench")
DEFAULT_FLEET = Path(
    "/srv/dev/projects/torchspec-vegajet/torchspec/vegajet/configs/vegajet_fleet.yaml"
)


def parse_taps_name(stem: str) -> tuple[int, str, str]:
    stop_str, rest = stem.split("-", 1)
    stop = int(stop_str)
    if rest.startswith("answer-"):
        return stop, "answer", rest.removeprefix("answer-")
    if rest.startswith("public-"):
        return stop, "public", rest.removeprefix("public-")
    return stop, "original", rest


def check_taps_mtp_pair(taps_path: Path, mtp_path: Path, *, check_values: bool = True) -> dict[str, Any]:
    D = NANO_SPEC["dim"]
    V = NANO_SPEC["vocab_size"]
    n_taps = NANO_SPEC["taps_count"]
    cont = NANO_SPEC["continuation_rows"]
    errors: list[str] = []

    stop, suite, kind = parse_taps_name(taps_path.stem)
    if not mtp_path.is_file():
        return {
            "name": taps_path.stem,
            "stop": stop,
            "suite": suite,
            "kind": kind,
            "ok": False,
            "errors": ["missing companion .mtp file"],
        }

    ids_chunks: list[np.ndarray] = []
    chunks = 0
    nonfinite_taps = 0
    zero_norm_taps = 0
    file_size = taps_path.stat().st_size
    bytes_read = 0

    try:
        with taps_path.open("rb") as f:
            while hdr := f.read(4):
                bytes_read += 4
                if len(hdr) != 4:
                    errors.append("truncated chunk length")
                    break
                n = struct.unpack("<I", hdr)[0]
                if not (1 <= n <= 32):
                    errors.append(f"invalid chunk length {n} at chunk {chunks}")
                    break
                id_arr = np.fromfile(f, dtype="<i4", count=n)
                bytes_read += n * 4
                if id_arr.size != n:
                    errors.append(f"truncated token ids in chunk {chunks}")
                    break
                ids_chunks.append(id_arr)
                feat_count = n * n_taps * D
                feat_bytes = feat_count * 4
                if check_values:
                    feats = np.fromfile(f, dtype="<f4", count=feat_count)
                    bytes_read += feats.size * 4
                    if feats.size != feat_count:
                        errors.append(f"truncated feature payload in chunk {chunks}")
                        break
                    feats = feats.reshape(n_taps, n, D)
                    if not np.isfinite(feats).all():
                        nonfinite_taps += 1
                    norms = np.linalg.norm(feats, axis=2)
                    if not (norms > 0).all():
                        zero_norm_taps += 1
                else:
                    f.seek(feat_bytes, 1)
                    bytes_read += feat_bytes
                chunks += 1
        if bytes_read != file_size:
            errors.append(f"size mismatch: read {bytes_read} != stat {file_size}")
    except Exception as exc:
        errors.append(f"taps read error: {type(exc).__name__}: {exc}")

    tokens = np.concatenate(ids_chunks).astype(np.int64) if ids_chunks else np.empty(0, dtype=np.int64)
    if len(tokens) <= cont:
        errors.append(f"too few tokens ({len(tokens)} <= {cont})")
    if tokens.size and not ((tokens >= 0) & (tokens < V)).all():
        errors.append("taps token id out of [0, V)")
    if nonfinite_taps:
        errors.append(f"non-finite values in {nonfinite_taps} chunks")
    if zero_norm_taps:
        errors.append(f"zero-norm rows in {zero_norm_taps} chunks")

    records = None
    try:
        records = np.loadtxt(mtp_path, ndmin=2)
    except Exception as exc:
        errors.append(f"mtp read error: {type(exc).__name__}: {exc}")

    if records is not None:
        if records.shape != (cont, 24):
            errors.append(f"mtp shape {list(records.shape)} != [{cont}, 24]")
        elif not np.isfinite(records).all():
            errors.append("mtp contains non-finite values")
        else:
            pos = records[:, 0]
            if not ((pos >= 0) & (pos < 1048576) & (pos == np.floor(pos))).all():
                errors.append("mtp absolute position out of range or non-integer")
            tok_cols = records[:, [1, 2, 5, 8, 11, 14, 17, 20, 23]]
            if not ((tok_cols >= 0) & (tok_cols < V) & (tok_cols == np.floor(tok_cols))).all():
                errors.append("mtp token column out of [0, V) or non-integer")
            if not ((records[:, 3:-1:3] >= 0).all() and (records[:, 4:-1:3] > 0).all()):
                errors.append("mtp negative margin or non-positive timing")
            if len(tokens) > cont:
                if not np.array_equal(records[:, 1], tokens[-cont:]):
                    errors.append("alignment mismatch: mtp[:,1] != taps tokens[-255:]")
                if not np.array_equal(records[:-1, -1], records[1:, 1]):
                    errors.append("alignment mismatch: mtp[:-1,-1] != mtp[1:,1]")
                if not (np.diff(pos) == 1).all():
                    errors.append("alignment mismatch: mtp positions not contiguous +1")
                expected_p0 = stop + len(tokens) - cont
                if int(pos[0]) != expected_p0:
                    errors.append(f"alignment mismatch: mtp pos[0]={int(pos[0])} != expected {expected_p0}")

    tok_sha = hashlib.sha256(tokens.tobytes()).hexdigest()[:16] if tokens.size else ""
    question_rows = int(len(tokens) - cont) if len(tokens) > cont else 0
    return {
        "name": taps_path.stem,
        "stop": stop,
        "suite": suite,
        "kind": kind,
        "prompt_group": f"{suite}:{kind}",
        "bytes": file_size,
        "chunks": chunks,
        "n_tokens": int(len(tokens)),
        "question_rows": question_rows,
        "seq_len_with_last": int(len(tokens) + 1) if len(tokens) else 0,
        "taps_shape": [n_taps, int(len(tokens)), D],
        "token_sha16": tok_sha,
        "usable_for_mtp_eval": len(errors) == 0,
        "usable_for_format_smoke": len(errors) == 0,
        "ok": len(errors) == 0,
        "errors": errors,
    }


def check_f32_logits(path: Path) -> dict[str, Any]:
    row_bytes = NANO_SPEC["f32_row_bytes"]
    expected_rows = NANO_SPEC["f32_expected_rows"]
    sz = path.stat().st_size
    errors: list[str] = []
    rows = sz // row_bytes
    if sz % row_bytes != 0:
        errors.append(f"size {sz} not divisible by row_bytes {row_bytes}")
    elif rows != expected_rows:
        errors.append(f"row count {rows} != expected {expected_rows}")
    first_meta = last_meta = None
    if sz >= row_bytes and sz % row_bytes == 0 and rows >= 1:
        with path.open("rb") as f:
            first_meta = list(struct.unpack("<II", f.read(8)))
            f.seek((rows - 1) * row_bytes)
            last_meta = list(struct.unpack("<II", f.read(8)))
        if first_meta != [0, 0]:
            errors.append(f"unexpected first row meta {first_meta}")
        if last_meta != [3, 159]:
            errors.append(f"unexpected last row meta {last_meta}")
    return {
        "name": path.name,
        "bytes": sz,
        "rows": rows,
        "first_meta": first_meta,
        "last_meta": last_meta,
        "ok": len(errors) == 0,
        "errors": errors,
    }


def check_ids_file(path: Path) -> dict[str, Any]:
    V = NANO_SPEC["vocab_size"]
    sz = path.stat().st_size
    errors: list[str] = []
    if sz == 0 or sz % 4 != 0:
        errors.append(f"invalid byte size {sz}")
        return {"name": path.name, "bytes": sz, "n_tokens": 0, "ok": False, "errors": errors}
    arr = np.fromfile(path, dtype="<i4")
    if not ((arr >= 0) & (arr < V)).all():
        errors.append("token id out of [0, V)")
    return {
        "name": path.name,
        "bytes": sz,
        "n_tokens": int(arr.size),
        "ok": len(errors) == 0,
        "errors": errors,
    }


def check_fleet_descriptor(fleet_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(fleet_path.read_text(encoding="utf-8")) or {}
    nano = (raw.get("engines") or {}).get("nano")
    if not nano:
        return {"ok": False, "errors": ["nano missing from fleet yaml"]}
    mismatches: list[dict[str, Any]] = []
    checks = {
        "hidden_size": (nano.get("hidden_size"), NANO_SPEC["dim"]),
        "vocab_size": (nano.get("vocab_size"), NANO_SPEC["vocab_size"]),
        "aux_layer_ids": (nano.get("aux_layer_ids"), [NANO_SPEC["mtp_block"]]),
        "depth": ((nano.get("extra") or {}).get("depth"), NANO_SPEC["mtp_depth"]),
    }
    for key, (actual, expected) in checks.items():
        if actual != expected:
            mismatches.append({"field": key, "fleet_value": actual, "real_nano_value": expected})
    return {
        "fleet_path": str(fleet_path),
        "preset": nano.get("preset"),
        "algorithm": nano.get("algorithm"),
        "repack_format": nano.get("repack_format"),
        "capture_format": nano.get("capture_format"),
        "read_only_workspace": nano.get("read_only_workspace"),
        "mismatches": mismatches,
        "ok": len(mismatches) == 0,
    }


def build_manifest(bench_dir: Path, fleet_path: Path, *, check_values: bool = True) -> dict[str, Any]:
    taps_files = sorted(bench_dir.glob("*.taps"))
    taps_results = [
        check_taps_mtp_pair(tp, tp.with_suffix(".mtp"), check_values=check_values)
        for tp in taps_files
    ]
    f32_results = [check_f32_logits(p) for p in sorted(bench_dir.glob("*.f32"))]
    ids_results = [check_ids_file(p) for p in sorted(bench_dir.glob("*.ids"))]
    idx_files = sorted(bench_dir.glob("*.idx"))

    valid_taps = [r for r in taps_results if r["ok"]]
    unique_prompt_groups = sorted({r["prompt_group"] for r in valid_taps})
    unique_token_shas = sorted({r["token_sha16"] for r in valid_taps})
    stops = sorted({r["stop"] for r in valid_taps})

    fleet = check_fleet_descriptor(fleet_path)
    return {
        "bench_dir": str(bench_dir),
        "nano_spec": NANO_SPEC,
        "fleet_check": fleet,
        "summary": {
            "taps_total": len(taps_results),
            "taps_valid": len(valid_taps),
            "taps_invalid": len(taps_results) - len(valid_taps),
            "taps_bytes_total": sum(r.get("bytes", 0) for r in taps_results),
            "unique_stops": stops,
            "unique_prompt_groups": unique_prompt_groups,
            "unique_token_sequences": len(unique_token_shas),
            "f32_total": len(f32_results),
            "f32_valid": sum(1 for r in f32_results if r["ok"]),
            "f32_bytes_total": sum(r["bytes"] for r in f32_results),
            "idx_total": len(idx_files),
            "idx_bytes_total": sum(p.stat().st_size for p in idx_files),
            "ids_total": len(ids_results),
            "ids_valid": sum(1 for r in ids_results if r["ok"]),
            "ids_bytes_total": sum(r["bytes"] for r in ids_results),
            "usable_for_full_qat_training": False,
            "recommendation": (
                f"Existing B/bench .taps/.mtp pairs ({len(valid_taps)} valid, "
                f"{len(unique_prompt_groups)} prompt-suite variants, 3 kinds, "
                f"{len(stops)} context stops) are usable ONLY for format/plumbing smoke checks and offline "
                "acceptance evaluation of existing drafts—NOT for real depth-3 QAT training "
                "(only 1 lane per prompt kind, 3 unique base tasks, wrong target format for "
                f"torchspec-vj capture). Teacher .f32 dumps ({len(f32_results)} files, stop=249984, quality.1..4) "
                "are unpaired with .taps. Before real Nano QAT: (1) fix vegajet_fleet.yaml "
                "(D=3072, V=262144, blk.40) and GGUF output_norm loading, (2) add a real "
                "Nano blk.40 model/repacker adapter (NoPE MQA + DSA indexer + 512E latent "
                "shortcut MoE + MXFP4/Q8_0) plus anchor-subsampled/chunked loss, and "
                "(3) capture a diverse multi-hundred-sample English dataset paired with final "
                "hidden states and loss masks."
            ),
        },
        "taps": taps_results,
        "f32_invalid": [r for r in f32_results if not r["ok"]],
        "ids_invalid": [r for r in ids_results if not r["ok"]],
    }


def run_self_test(tmp_root: Path) -> None:
    """Test parser/validator on synthetic valid and corrupted .taps/.mtp pairs."""
    D = NANO_SPEC["dim"]
    n_taps = NANO_SPEC["taps_count"]
    cont = NANO_SPEC["continuation_rows"]
    q_rows = 5
    n_tok = q_rows + cont
    stop = 8192

    with tempfile.TemporaryDirectory(dir=str(tmp_root), prefix="manifest-test-") as td:
        d = Path(td)
        taps = d / f"{stop}-code.taps"
        mtp = d / f"{stop}-code.mtp"

        tokens = np.arange(10, 10 + n_tok, dtype="<i4")
        feats = np.full((n_taps, n_tok, D), 0.25, dtype="<f4")
        with taps.open("wb") as f:
            pos = 0
            while pos < n_tok:
                chunk = min(16, n_tok - pos)
                f.write(struct.pack("<I", chunk))
                f.write(tokens[pos : pos + chunk].tobytes())
                f.write(feats[:, pos : pos + chunk, :].tobytes())
                pos += chunk

        rec = np.zeros((cont, 24), dtype=np.float64)
        rec[:, 0] = np.arange(stop + q_rows, stop + q_rows + cont)
        rec[:, 1] = tokens[-cont:]
        for k in range(7):
            rec[:, 2 + 3 * k] = tokens[-cont:]
            rec[:, 3 + 3 * k] = 0.5
            rec[:, 4 + 3 * k] = 0.25
        rec[:-1, -1] = rec[1:, 1]
        rec[-1, -1] = 999
        np.savetxt(mtp, rec, fmt="%.6f")

        good = check_taps_mtp_pair(taps, mtp, check_values=True)
        assert good["ok"], f"expected valid synthetic pair, got {good['errors']}"
        assert good["question_rows"] == q_rows and good["n_tokens"] == n_tok

        # Corrupt alignment (shift mtp position by +1)
        rec_bad = rec.copy()
        rec_bad[:, 0] += 1
        mtp_bad = d / f"{stop}-badpos.mtp"
        np.savetxt(mtp_bad, rec_bad, fmt="%.6f")
        bad1 = check_taps_mtp_pair(taps, mtp_bad, check_values=True)
        assert not bad1["ok"] and any("pos[0]" in e for e in bad1["errors"]), bad1

        # Corrupt trailing byte in .taps
        taps_bad = d / f"{stop}-edit.taps"
        taps_bad.write_bytes(taps.read_bytes() + b"\x00")
        bad2 = check_taps_mtp_pair(taps_bad, mtp, check_values=True)
        assert not bad2["ok"], bad2

        # Corrupt non-finite value in .taps
        feats_nan = feats.copy()
        feats_nan[0, 0, 0] = np.nan
        taps_nan = d / f"{stop}-prose.taps"
        with taps_nan.open("wb") as f:
            f.write(struct.pack("<I", n_tok) if n_tok <= 32 else struct.pack("<I", 16))
            c = min(16, n_tok)
            f.write(tokens[:c].tobytes())
            f.write(feats_nan[:, :c, :].tobytes())
            pos = c
            while pos < n_tok:
                chunk = min(16, n_tok - pos)
                f.write(struct.pack("<I", chunk))
                f.write(tokens[pos : pos + chunk].tobytes())
                f.write(feats[:, pos : pos + chunk, :].tobytes())
                pos += chunk
        bad3 = check_taps_mtp_pair(taps_nan, mtp, check_values=True)
        assert not bad3["ok"] and any("non-finite" in e for e in bad3["errors"]), bad3

        # Fleet check catches real Nano mismatches
        fleet_res = check_fleet_descriptor(DEFAULT_FLEET)
        assert not fleet_res["ok"] and len(fleet_res["mismatches"]) >= 3, fleet_res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    ap.add_argument("--fleet", type=Path, default=DEFAULT_FLEET)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-values", action="store_true", help="Skip float finite/norm scan of .taps")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tmp-dir", type=Path, default=Path(__file__).resolve().parent / "tmp")
    args = ap.parse_args()

    if args.self_test:
        args.tmp_dir.mkdir(parents=True, exist_ok=True)
        run_self_test(args.tmp_dir)
        print("SELF_TEST PASS")

    manifest = build_manifest(args.bench, args.fleet, check_values=not args.skip_values)
    text = json.dumps(manifest, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    s = manifest["summary"]
    print(
        f"TAPS valid={s['taps_valid']}/{s['taps_total']} "
        f"stops={s['unique_stops']} groups={len(s['unique_prompt_groups'])} "
        f"unique_token_seqs={s['unique_token_sequences']} "
        f"F32 valid={s['f32_valid']}/{s['f32_total']} "
        f"IDS valid={s['ids_valid']}/{s['ids_total']} "
        f"IDX={s['idx_total']} "
        f"fleet_ok={manifest['fleet_check']['ok']} "
        f"fleet_mismatches={len(manifest['fleet_check']['mismatches'])}"
    )
    return 0 if (s["taps_invalid"] == 0 and not manifest["f32_invalid"] and not manifest["ids_invalid"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
