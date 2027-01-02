#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Independent CPU NumPy audit for Track 5 Nano readout captures (VJN5CAP1).

Matches the binary format and invariants emitted by:
  P/tools/m5n/m5n_spec_capture.inc
  P/tools/m5n/m5n_concise.hpp
  P/tools/m5n/m5n_arena.hpp

Strictly CPU-only (NumPy + stdlib). Never prints raw text or token IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"VJN5CAP1"
VOCAB_SIZE = 262144
EXPECTED_DEPTH = 3
EXPECTED_DIM = 3072
EXPECTED_TOP = 64
ARENA_LIMIT = 1 << 20  # 2 * (1 << 19) for slot 0 in m5n_arena.hpp
THINK_OPEN = 34
THINK_CLOSE = 35
EOS_TOKEN = 2
HEADER_BYTES = 40  # 8-byte magic + 8 * uint32
ALLOWED_SCALES_F32 = (np.float32(0.0), np.float32(0.85))
NAME_RE = re.compile(r"^[a-z-]+$")
ALLOWED_SPLITS = ("train", "eval")
REQUIRED_MANIFEST_KEYS = (
    "id",
    "split",
    "stop",
    "scale",
    "rows",
    "tail",
    "capture",
    "anchors_sha256",
)


def float32_bits(value: float) -> int:
    return int(np.float32(value).view(np.uint32))


ALLOWED_SCALE_BITS = {float32_bits(float(v)): float(v) for v in ALLOWED_SCALES_F32}


def build_row_dtype(depth: int = EXPECTED_DEPTH, dim: int = EXPECTED_DIM, top: int = EXPECTED_TOP) -> np.dtype:
    top_dtype = np.dtype([("id", "<u4"), ("logit", "<f4")])
    draft_dtype = np.dtype([("token", "<u4"), ("margin", "<f4"), ("hidden", "<f4", (dim,))])
    return np.dtype(
        [
            ("pos", "<u4"),
            ("anchor", "<u4"),
            ("drafts", draft_dtype, (depth,)),
            ("gated", "<u4"),
            ("chosen", "<u4"),
            ("top", top_dtype, (top,)),
        ]
    )


def expected_file_size(n: int, depth: int = EXPECTED_DEPTH, dim: int = EXPECTED_DIM, top: int = EXPECTED_TOP) -> int:
    return HEADER_BYTES + n * build_row_dtype(depth, dim, top).itemsize


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ids_u32(path: Path) -> tuple[np.ndarray | None, list[str]]:
    errors: list[str] = []
    if not path.exists():
        return None, ["missing_ids_file"]
    size = path.stat().st_size
    if size <= 0 or size > 4 * 1048576 or (size % 4) != 0:
        return None, [f"bad_ids_file_size:{size}"]
    data = np.fromfile(path, dtype="<u4")
    if data.size * 4 != size:
        return None, ["short_ids_read"]
    return data, errors


def expected_thought_gate(anchor: np.ndarray, strength: float) -> np.ndarray:
    """Replicate m5n_concise::State::scan for single-lane sequential capture.

    inside = (tok == 34) or (prev_inside and tok != 35 and tok != 2)
    """
    n = anchor.shape[0]
    gated = np.zeros(n, dtype=np.uint32)
    if strength <= 0.0:
        return gated
    inside = False
    for t in range(n):
        tok = int(anchor[t])
        inside = (tok == THINK_OPEN) or (inside and tok != THINK_CLOSE and tok != EOS_TOKEN)
        gated[t] = 1 if inside else 0
    return gated


def compute_pre_eos_rows(chosen: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """True for rows with no prior EOS (2) in chosen and no EOS in anchor up to t."""
    n = chosen.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    prev_chosen_eos = np.zeros(n, dtype=bool)
    if n > 1:
        prev_chosen_eos[1:] = np.cumsum(chosen[:-1] == EOS_TOKEN) > 0
    anchor_eos_prefix = np.cumsum(anchor == EOS_TOKEN) > 0
    return (~prev_chosen_eos) & (~anchor_eos_prefix)


def compute_depth_eligibility(
    anchor: np.ndarray,
    chosen: np.ndarray,
    draft_tokens: np.ndarray,
    depth: int = EXPECTED_DEPTH,
) -> dict[str, np.ndarray]:
    """Compute strict depth 1/2/3 eligibility and diagnostic breakdown.

    For depth d (0-indexed j = d-1):
      - j == 0: pre-EOS row and anchor[t] != 2.
      - j >= 1: t + j < n, previous depth eligible, and for the step j-1:
          draft_tokens[t, j-1] == anchor[t + j]
          draft_tokens[t, j-1] == chosen[t + j - 1]
          chosen[t + j - 1] != 2
          anchor[t + j] != 2
    """
    n = anchor.shape[0]
    if draft_tokens.shape != (n, depth):
        raise ValueError(f"draft_tokens shape mismatch: {draft_tokens.shape} vs {(n, depth)}")
    pre_eos = compute_pre_eos_rows(chosen, anchor)
    elig = np.zeros((n, depth), dtype=bool)
    raw_anchor_only = np.zeros((n, depth), dtype=bool)
    raw_teacher_only = np.zeros((n, depth), dtype=bool)
    raw_both_no_eos = np.zeros((n, depth), dtype=bool)
    anchor_vs_teacher_gap = np.zeros((n, depth), dtype=bool)

    if depth >= 1:
        elig[:, 0] = pre_eos
        raw_anchor_only[:, 0] = True
        raw_teacher_only[:, 0] = True
        raw_both_no_eos[:, 0] = True

    for j in range(1, depth):
        m = n - j
        if m <= 0:
            break
        prev_draft = draft_tokens[:m, j - 1]
        next_anchor = anchor[j : j + m]
        prev_chosen = chosen[j - 1 : j - 1 + m]
        match_anchor = prev_draft == next_anchor
        match_teacher = prev_draft == prev_chosen

        raw_anchor_only[:m, j] = raw_anchor_only[:m, j - 1] & match_anchor
        raw_teacher_only[:m, j] = raw_teacher_only[:m, j - 1] & match_teacher
        raw_both_no_eos[:m, j] = raw_both_no_eos[:m, j - 1] & match_anchor & match_teacher
        anchor_vs_teacher_gap[:m, j] = match_anchor != match_teacher

        elig[:m, j] = (
            elig[:m, j - 1]
            & match_anchor
            & match_teacher
            & (prev_chosen != EOS_TOKEN)
            & (next_anchor != EOS_TOKEN)
        )

    return {
        "pre_eos_rows": pre_eos,
        "elig": elig,
        "raw_anchor_only": raw_anchor_only,
        "raw_teacher_only": raw_teacher_only,
        "raw_both_no_eos": raw_both_no_eos,
        "anchor_vs_teacher_gap": anchor_vs_teacher_gap,
    }


def verify_depth_mask(
    mask: np.ndarray,
    anchor: np.ndarray,
    chosen: np.ndarray,
    draft_tokens: np.ndarray,
    depth: int = EXPECTED_DEPTH,
) -> list[str]:
    """Verify an externally supplied boolean eligibility mask of shape (n, depth)."""
    errors: list[str] = []
    n = anchor.shape[0]
    if mask.ndim != 2 or mask.shape != (n, depth):
        return [f"depth_mask_bad_shape:{list(mask.shape)}:expected={[n, depth]}"]
    if mask.dtype != np.bool_:
        if np.issubdtype(mask.dtype, np.integer) and np.isin(mask, (0, 1)).all():
            mask_b = mask.astype(bool)
        else:
            return [f"depth_mask_bad_dtype:{mask.dtype}"]
    else:
        mask_b = mask

    info = compute_depth_eligibility(anchor, chosen, draft_tokens, depth=depth)
    exp = info["elig"]
    if np.array_equal(mask_b, exp):
        return []

    false_pos = mask_b & (~exp)
    false_neg = (~mask_b) & exp
    if false_pos.any():
        for j in range(depth):
            fp_j = np.flatnonzero(false_pos[:, j])
            if fp_j.size == 0:
                continue
            errors.append(f"depth_mask_false_positive_d{j + 1}:count={int(fp_j.size)}:first_row={int(fp_j[0])}")
            # Categorize root cause without leaking any token IDs.
            oob = int(np.sum(fp_j + j >= n))
            if oob:
                errors.append(f"depth_mask_oob_d{j + 1}:count={oob}")
            in_bounds = fp_j[fp_j + j < n]
            if j == 0:
                eos_bad = int(np.sum(~info["pre_eos_rows"][in_bounds]))
                if eos_bad:
                    errors.append(f"depth_mask_post_eos_d1:count={eos_bad}")
            elif in_bounds.size:
                anchor_bad = int(np.sum(draft_tokens[in_bounds, j - 1] != anchor[in_bounds + j]))
                teacher_bad = int(np.sum(draft_tokens[in_bounds, j - 1] != chosen[in_bounds + j - 1]))
                eos_bad = int(
                    np.sum(
                        (~info["pre_eos_rows"][in_bounds])
                        | (chosen[in_bounds + j - 1] == EOS_TOKEN)
                        | (anchor[in_bounds + j] == EOS_TOKEN)
                    )
                )
                chain_bad = int(np.sum(~mask_b[in_bounds, j - 1]))
                if anchor_bad:
                    errors.append(f"depth_mask_prev_draft_anchor_mismatch_d{j + 1}:count={anchor_bad}")
                if teacher_bad:
                    errors.append(f"depth_mask_prev_draft_teacher_mismatch_d{j + 1}:count={teacher_bad}")
                if eos_bad:
                    errors.append(f"depth_mask_post_eos_d{j + 1}:count={eos_bad}")
                if chain_bad:
                    errors.append(f"depth_mask_non_monotone_chain_d{j + 1}:count={chain_bad}")

    if false_neg.any():
        for j in range(depth):
            fn_j = np.flatnonzero(false_neg[:, j])
            if fn_j.size:
                errors.append(f"depth_mask_false_negative_d{j + 1}:count={int(fn_j.size)}:first_row={int(fn_j[0])}")

    return errors


def verify_top64(top_ids: np.ndarray, top_logits: np.ndarray, chosen: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Verify teacher top-64 ordering, tie-breaking, uniqueness, finiteness, and argmax."""
    errors: list[str] = []
    n, k = top_ids.shape
    stats: dict[str, Any] = {
        "top_argmax_mismatches": 0,
        "order_violations": 0,
        "tie_break_violations": 0,
        "duplicate_rows": 0,
        "equal_logit_pairs": 0,
        "nonfinite_logits": 0,
        "oob_ids": 0,
    }
    nonfinite = int(np.sum(~np.isfinite(top_logits)))
    if nonfinite:
        stats["nonfinite_logits"] = nonfinite
        errors.append(f"top64_nonfinite_logits:count={nonfinite}")
    oob = int(np.sum(top_ids >= VOCAB_SIZE))
    if oob:
        stats["oob_ids"] = oob
        errors.append(f"top64_oob_vocab:count={oob}")

    argmax_bad = int(np.sum(top_ids[:, 0] != chosen))
    if argmax_bad:
        stats["top_argmax_mismatches"] = argmax_bad
        first = int(np.flatnonzero(top_ids[:, 0] != chosen)[0])
        errors.append(f"top64_argmax_mismatch_chosen:count={argmax_bad}:first_row={first}")

    if k > 1 and nonfinite == 0:
        l_prev = top_logits[:, :-1]
        l_next = top_logits[:, 1:]
        i_prev = top_ids[:, :-1]
        i_next = top_ids[:, 1:]
        order_bad_mat = l_prev < l_next
        tie_mat = l_prev == l_next
        tie_bad_mat = tie_mat & (i_prev >= i_next)
        stats["equal_logit_pairs"] = int(np.sum(tie_mat))
        order_bad = int(np.sum(order_bad_mat))
        tie_bad = int(np.sum(tie_bad_mat))
        if order_bad:
            stats["order_violations"] = order_bad
            first_row = int(np.flatnonzero(order_bad_mat.any(axis=1))[0])
            errors.append(f"top64_order_violation:count={order_bad}:first_row={first_row}")
        if tie_bad:
            stats["tie_break_violations"] = tie_bad
            first_row = int(np.flatnonzero(tie_bad_mat.any(axis=1))[0])
            errors.append(f"top64_tie_break_violation:count={tie_bad}:first_row={first_row}")

        sorted_ids = np.sort(top_ids, axis=1)
        dup_rows = (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any(axis=1)
        dup_count = int(np.sum(dup_rows))
        if dup_count:
            stats["duplicate_rows"] = dup_count
            first_row = int(np.flatnonzero(dup_rows)[0])
            errors.append(f"top64_duplicate_ids:rows={dup_count}:first_row={first_row}")

    return errors, stats


def parse_manifest(manifest_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    entries: list[dict[str, Any]] = []
    if not manifest_path.exists():
        return entries, [f"missing_manifest:{manifest_path.name}"]
    seen_caps: set[str] = set()
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"manifest_invalid_json:line={line_no}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"manifest_not_object:line={line_no}")
            continue
        missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in obj]
        if missing:
            errors.append(f"manifest_missing_keys:line={line_no}:keys={','.join(missing)}")
            continue
        split = obj["split"]
        if split not in ALLOWED_SPLITS:
            errors.append(f"manifest_bad_split:line={line_no}")
            continue
        try:
            stop = int(obj["stop"])
            rows = int(obj["rows"])
            tail = int(obj["tail"])
            scale_f32 = np.float32(obj["scale"])
            scale_bits = float32_bits(float(scale_f32))
        except (TypeError, ValueError):
            errors.append(f"manifest_bad_numeric:line={line_no}")
            continue
        if not (1 <= rows <= 255):
            errors.append(f"manifest_bad_rows:line={line_no}:rows={rows}")
        if tail < 0:
            errors.append(f"manifest_bad_tail:line={line_no}:tail={tail}")
        if scale_bits not in ALLOWED_SCALE_BITS:
            errors.append(f"manifest_bad_scale:line={line_no}")
        if stop + tail + rows + EXPECTED_DEPTH > ARENA_LIMIT:
            errors.append(f"manifest_arena_overflow:line={line_no}")
        rid = str(obj["id"])
        cap = str(obj["capture"])
        prefix = f"{stop}-"
        if not rid.startswith(prefix) or not NAME_RE.match(rid[len(prefix) :]):
            errors.append(f"manifest_bad_id_format:line={line_no}")
        name = rid[len(prefix) :] if rid.startswith(prefix) else ""
        expected_cap = f"{rid}.{'think' if float(scale_f32) > 0.0 else 'base'}.cap"
        if cap != expected_cap:
            errors.append(f"manifest_cap_name_mismatch:line={line_no}:cap={cap}")
        if cap in seen_caps:
            errors.append(f"manifest_duplicate_capture:line={line_no}:cap={cap}")
        seen_caps.add(cap)
        if not re.fullmatch(r"[0-9a-f]{64}", str(obj["anchors_sha256"])):
            errors.append(f"manifest_bad_anchors_sha256:line={line_no}")

        norm = dict(obj)
        norm["_line"] = line_no
        norm["_name"] = name
        norm["_scale_f32"] = float(scale_f32)
        norm["_scale_bits"] = scale_bits
        norm["_arm"] = "think" if float(scale_f32) > 0.0 else "base"
        entries.append(norm)
    return entries, errors


@dataclass
class LoadedCapture:
    entry: dict[str, Any]
    header: dict[str, Any]
    pos: np.ndarray
    anchor: np.ndarray
    draft_tokens: np.ndarray
    draft_margins: np.ndarray
    gated: np.ndarray
    chosen: np.ndarray
    top_ids: np.ndarray
    top_logits: np.ndarray
    elig_info: dict[str, np.ndarray]
    metrics: dict[str, Any]


def safe_ratio(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(float(num) / float(den), 6)


def compute_acceptance_stats(
    anchor: np.ndarray,
    chosen: np.ndarray,
    draft_tokens: np.ndarray,
    gated: np.ndarray,
    elig_info: dict[str, np.ndarray],
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute draft prefix acceptance & eligibility counts (optionally restricted to row mask)."""
    n, depth = draft_tokens.shape
    assert depth == EXPECTED_DEPTH
    row_sel = np.ones(n, dtype=bool) if mask is None else mask.astype(bool)
    elig = elig_info["elig"]
    pre_eos = elig_info["pre_eos_rows"]

    hit1 = (draft_tokens[:, 0] == chosen) & row_sel
    hit2 = np.zeros(n, dtype=bool)
    hit3 = np.zeros(n, dtype=bool)
    raw_hit2 = np.zeros(n, dtype=bool)
    raw_hit3 = np.zeros(n, dtype=bool)
    if n >= 2:
        hit2[:-1] = elig[:-1, 1] & (draft_tokens[:-1, 1] == chosen[1:]) & row_sel[:-1]
        raw_hit2[:-1] = (
            (draft_tokens[:-1, 0] == chosen[:-1])
            & (draft_tokens[:-1, 1] == chosen[1:])
            & row_sel[:-1]
        )
    if n >= 3:
        hit3[:-2] = elig[:-2, 2] & (draft_tokens[:-2, 2] == chosen[2:]) & row_sel[:-2]
        raw_hit3[:-2] = (
            (draft_tokens[:-2, 0] == chosen[:-2])
            & (draft_tokens[:-2, 1] == chosen[1:-1])
            & (draft_tokens[:-2, 2] == chosen[2:])
            & row_sel[:-2]
        )

    h1_sel = np.flatnonzero(row_sel)
    h2_sel = np.flatnonzero(row_sel & (np.arange(n) + 1 < n))
    h3_sel = np.flatnonzero(row_sel & (np.arange(n) + 2 < n))

    elig_d1 = int(np.sum(elig[:, 0] & row_sel))
    elig_d2 = int(np.sum(elig[:, 1] & row_sel))
    elig_d3 = int(np.sum(elig[:, 2] & row_sel))

    d1_hits = int(np.sum(hit1))
    d1_pre_eos_hits = int(np.sum(hit1 & pre_eos))
    d2_hits = int(np.sum(hit2))
    d3_hits = int(np.sum(hit3))
    raw_d2_hits = int(np.sum(raw_hit2))
    raw_d3_hits = int(np.sum(raw_hit3))

    h3_sum = int(np.sum(hit1[h3_sel]) + np.sum(hit2[h3_sel]) + np.sum(hit3[h3_sel])) if h3_sel.size else 0
    raw_h3_sum = int(np.sum(hit1[h3_sel]) + np.sum(raw_hit2[h3_sel]) + np.sum(raw_hit3[h3_sel])) if h3_sel.size else 0

    return {
        "rows": int(h1_sel.size),
        "rows_h2": int(h2_sel.size),
        "rows_h3": int(h3_sel.size),
        "pre_eos_rows": int(np.sum(pre_eos & row_sel)),
        "gated_rows": int(np.sum((gated == 1) & row_sel)),
        "elig_d1": elig_d1,
        "elig_d2": elig_d2,
        "elig_d3": elig_d3,
        "raw_anchor_only_d2": int(np.sum(elig_info["raw_anchor_only"][:, 1] & row_sel)),
        "raw_teacher_only_d2": int(np.sum(elig_info["raw_teacher_only"][:, 1] & row_sel)),
        "raw_anchor_only_d3": int(np.sum(elig_info["raw_anchor_only"][:, 2] & row_sel)),
        "raw_teacher_only_d3": int(np.sum(elig_info["raw_teacher_only"][:, 2] & row_sel)),
        "anchor_vs_teacher_gap_d2": int(np.sum(elig_info["anchor_vs_teacher_gap"][:, 1] & row_sel)),
        "anchor_vs_teacher_gap_d3": int(np.sum(elig_info["anchor_vs_teacher_gap"][:, 2] & row_sel)),
        "d1_hits": d1_hits,
        "d1_pre_eos_hits": d1_pre_eos_hits,
        "d2_hits": d2_hits,
        "d3_hits": d3_hits,
        "raw_d2_hits": raw_d2_hits,
        "raw_d3_hits": raw_d3_hits,
        "h3_prefix_sum": h3_sum,
        "raw_h3_prefix_sum": raw_h3_sum,
        "d1_accept": safe_ratio(d1_hits, int(h1_sel.size)),
        "d1_pre_eos_accept": safe_ratio(d1_pre_eos_hits, int(np.sum(pre_eos & row_sel))),
        "d2_cond_accept": safe_ratio(d2_hits, elig_d2),
        "d3_cond_accept": safe_ratio(d3_hits, elig_d3),
        "d2_prefix_h2": safe_ratio(int(np.sum(hit2[h2_sel])) if h2_sel.size else 0, int(h2_sel.size)),
        "d3_prefix_h3": safe_ratio(int(np.sum(hit3[h3_sel])) if h3_sel.size else 0, int(h3_sel.size)),
        "mean_prefix_len_h3": safe_ratio(h3_sum, int(h3_sel.size)),
        "raw_mean_prefix_len_h3": safe_ratio(raw_h3_sum, int(h3_sel.size)),
    }


def merge_acceptance_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    sum_keys = (
        "rows",
        "rows_h2",
        "rows_h3",
        "pre_eos_rows",
        "gated_rows",
        "elig_d1",
        "elig_d2",
        "elig_d3",
        "raw_anchor_only_d2",
        "raw_teacher_only_d2",
        "raw_anchor_only_d3",
        "raw_teacher_only_d3",
        "anchor_vs_teacher_gap_d2",
        "anchor_vs_teacher_gap_d3",
        "d1_hits",
        "d1_pre_eos_hits",
        "d2_hits",
        "d3_hits",
        "raw_d2_hits",
        "raw_d3_hits",
        "h3_prefix_sum",
        "raw_h3_prefix_sum",
    )
    out: dict[str, Any] = {k: int(sum(x[k] for x in items)) for k in sum_keys}
    out["captures"] = len(items)
    out["d1_accept"] = safe_ratio(out["d1_hits"], out["rows"])
    out["d1_pre_eos_accept"] = safe_ratio(out["d1_pre_eos_hits"], out["pre_eos_rows"])
    out["d2_cond_accept"] = safe_ratio(out["d2_hits"], out["elig_d2"])
    out["d3_cond_accept"] = safe_ratio(out["d3_hits"], out["elig_d3"])
    out["d2_prefix_h2"] = safe_ratio(out["d2_hits"], out["rows_h2"])
    out["d3_prefix_h3"] = safe_ratio(out["d3_hits"], out["rows_h3"])
    out["mean_prefix_len_h3"] = safe_ratio(out["h3_prefix_sum"], out["rows_h3"])
    out["raw_mean_prefix_len_h3"] = safe_ratio(out["raw_h3_prefix_sum"], out["rows_h3"])
    return out


def audit_entry(
    entry: dict[str, Any],
    track_dir: Path,
    depth_mask_dir: Path | None = None,
    strict_base_alignment: bool = False,
) -> tuple[dict[str, Any], LoadedCapture | None]:
    rid = str(entry["id"])
    cap_name = str(entry["capture"])
    name = str(entry["_name"])
    stop = int(entry["stop"])
    exp_rows = int(entry["rows"])
    exp_tail = int(entry["tail"])
    exp_scale_bits = int(entry["_scale_bits"])
    exp_scale_f32 = float(entry["_scale_f32"])

    rec: dict[str, Any] = {
        "id": rid,
        "capture": cap_name,
        "split": entry["split"],
        "stop": stop,
        "scale": exp_scale_f32,
        "arm": entry["_arm"],
        "expected_rows": exp_rows,
        "expected_tail": exp_tail,
        "status": "unknown",
        "errors": [],
        "warnings": [],
        "anchor_check": {},
        "alignment": {},
        "eos": {},
        "thought_gate": {},
        "top64": {},
        "acceptance": {},
    }
    errors: list[str] = rec["errors"]
    warnings: list[str] = rec["warnings"]

    # 1. Verify anchor.ids (always checked even if .cap has not arrived yet)
    anchor_path = track_dir / f"{rid}.anchor.ids"
    expected_anchor, a_errs = load_ids_u32(anchor_path)
    errors.extend(a_errs)
    if expected_anchor is not None:
        anchor_sha = sha256_file(anchor_path)
        a_oob = int(np.sum(expected_anchor >= VOCAB_SIZE))
        a_eos = int(np.sum(expected_anchor == EOS_TOKEN))
        a_34 = int(np.sum(expected_anchor == THINK_OPEN))
        a_35 = int(np.sum(expected_anchor == THINK_CLOSE))
        rec["anchor_check"] = {
            "len": int(expected_anchor.size),
            "sha256_ok": anchor_sha == entry["anchors_sha256"],
            "oob_vocab": a_oob,
            "eos_count": a_eos,
            "open34_count": a_34,
            "close35_count": a_35,
        }
        if expected_anchor.size != exp_rows:
            errors.append(f"anchor_len_mismatch:got={expected_anchor.size}:expected={exp_rows}")
        if anchor_sha != entry["anchors_sha256"]:
            errors.append("anchor_sha256_mismatch")
        if a_oob:
            errors.append(f"anchor_oob_vocab:count={a_oob}")
        if a_eos:
            errors.append(f"eos_in_anchor:count={a_eos}")

    # Optional check of {name}.1.ids tail file if present
    tail_path = track_dir / f"{name}.1.ids"
    if tail_path.exists():
        tail_ids, t_errs = load_ids_u32(tail_path)
        errors.extend(t_errs)
        if tail_ids is not None:
            t_oob = int(np.sum(tail_ids >= VOCAB_SIZE))
            t_eos = int(np.sum(tail_ids == EOS_TOKEN))
            rec["anchor_check"]["tail_len"] = int(tail_ids.size)
            rec["anchor_check"]["tail_oob_vocab"] = t_oob
            rec["anchor_check"]["tail_eos_count"] = t_eos
            if tail_ids.size != exp_tail:
                errors.append(f"tail_len_mismatch:got={tail_ids.size}:expected={exp_tail}")
            if t_oob:
                errors.append(f"tail_oob_vocab:count={t_oob}")

    # 2. Check .cap arrival
    cap_path = track_dir / cap_name
    if not cap_path.exists():
        rec["status"] = "missing" if not errors else "fail"
        return rec, None

    file_size = cap_path.stat().st_size
    if file_size < HEADER_BYTES:
        errors.append(f"cap_truncated_header:size={file_size}")
        rec["status"] = "incomplete_or_truncated"
        return rec, None

    with cap_path.open("rb") as f:
        magic = f.read(8)
        hdr_raw = f.read(32)
    if magic != MAGIC:
        errors.append("cap_bad_magic")
        rec["status"] = "fail"
        return rec, None

    n, depth, dim, top, hdr_stop, hdr_tail, first, strength_bits = struct.unpack("<8I", hdr_raw)
    strength = float(np.frombuffer(struct.pack("<I", strength_bits), dtype="<f4")[0])
    header = {
        "n": int(n),
        "depth": int(depth),
        "dim": int(dim),
        "top": int(top),
        "stop": int(hdr_stop),
        "tail_len": int(hdr_tail),
        "strength": strength,
        "strength_bits": int(strength_bits),
    }
    rec["header"] = header

    if not (1 <= n <= 255) or n != exp_rows:
        errors.append(f"header_rows_mismatch:got={n}:expected={exp_rows}")
    if depth != EXPECTED_DEPTH:
        errors.append(f"header_depth_mismatch:got={depth}:expected={EXPECTED_DEPTH}")
    if dim != EXPECTED_DIM:
        errors.append(f"header_dim_mismatch:got={dim}:expected={EXPECTED_DIM}")
    if top != EXPECTED_TOP:
        errors.append(f"header_top_mismatch:got={top}:expected={EXPECTED_TOP}")
    if hdr_stop != stop:
        errors.append(f"header_stop_mismatch:got={hdr_stop}:expected={stop}")
    if hdr_tail != exp_tail:
        errors.append(f"header_tail_mismatch:got={hdr_tail}:expected={exp_tail}")
    if first >= VOCAB_SIZE:
        errors.append("header_first_oob_vocab")
    if strength_bits not in ALLOWED_SCALE_BITS or strength_bits != exp_scale_bits:
        errors.append("header_strength_mismatch")
    if hdr_stop + hdr_tail + n + depth > ARENA_LIMIT:
        errors.append("header_arena_overflow")

    # Bail out cleanly if geometry doesn't allow safe parsing
    if depth != EXPECTED_DEPTH or dim != EXPECTED_DIM or top != EXPECTED_TOP or n == 0 or n > 255:
        rec["status"] = "fail"
        return rec, None

    exp_size = expected_file_size(n, depth, dim, top)
    rec["file_size"] = int(file_size)
    rec["expected_size"] = int(exp_size)
    if file_size != exp_size:
        errors.append(f"cap_size_mismatch:got={file_size}:expected={exp_size}")
        rec["status"] = "incomplete_or_truncated" if file_size < exp_size else "fail"
        return rec, None

    # 3. Parse entire binary body via NumPy structured dtype
    row_dtype = build_row_dtype(depth, dim, top)
    with cap_path.open("rb") as f:
        f.seek(HEADER_BYTES)
        buf = np.fromfile(f, dtype=row_dtype, count=n)
    if buf.shape[0] != n:
        errors.append(f"cap_short_body:got={buf.shape[0]}:expected={n}")
        rec["status"] = "incomplete_or_truncated"
        return rec, None

    pos = buf["pos"].copy()
    anchor = buf["anchor"].copy()
    draft_tokens = buf["drafts"]["token"].copy()
    draft_margins = buf["drafts"]["margin"].copy()
    draft_hidden = buf["drafts"]["hidden"]
    gated = buf["gated"].copy()
    chosen = buf["chosen"].copy()
    top_ids = buf["top"]["id"].copy()
    top_logits = buf["top"]["logit"].copy()

    # 4. Structural vocab and finiteness checks
    cap_a_oob = int(np.sum(anchor >= VOCAB_SIZE))
    d_oob = int(np.sum(draft_tokens >= VOCAB_SIZE))
    c_oob = int(np.sum(chosen >= VOCAB_SIZE))
    if cap_a_oob:
        errors.append(f"cap_anchor_oob_vocab:count={cap_a_oob}")
    if d_oob:
        errors.append(f"draft_token_oob_vocab:count={d_oob}")
    if c_oob:
        errors.append(f"chosen_oob_vocab:count={c_oob}")

    m_nonfinite = int(np.sum(~np.isfinite(draft_margins)))
    m_neg = int(np.sum(np.isfinite(draft_margins) & (draft_margins < 0.0)))
    h_nonfinite = int(np.sum(~np.isfinite(draft_hidden)))
    if m_nonfinite:
        errors.append(f"draft_margin_nonfinite:count={m_nonfinite}")
    if m_neg:
        errors.append(f"draft_margin_negative:count={m_neg}")
    if h_nonfinite:
        errors.append(f"draft_hidden_nonfinite:count={h_nonfinite}")

    # Hidden norm diagnostics (aggregate only)
    if h_nonfinite == 0:
        h_norms = np.linalg.norm(draft_hidden.astype(np.float64), axis=-1)
        rec["hidden_stats"] = {
            "norm_min": round(float(np.min(h_norms)), 4),
            "norm_mean": round(float(np.mean(h_norms)), 4),
            "norm_max": round(float(np.max(h_norms)), 4),
            "zero_rows": int(np.sum(h_norms == 0.0)),
        }

    # 5. Anchor & position alignment
    expected_pos = (np.uint64(hdr_stop) + np.uint64(hdr_tail) + np.arange(n, dtype=np.uint64)).astype(np.uint32)
    pos_bad = int(np.sum(pos != expected_pos))
    if pos_bad:
        first_bad = int(np.flatnonzero(pos != expected_pos)[0])
        errors.append(f"pos_misalignment:count={pos_bad}:first_row={first_bad}")

    cap_anchor_eq_file: bool | None = None
    if expected_anchor is not None and expected_anchor.size == n:
        anchor_bad = int(np.sum(anchor != expected_anchor))
        cap_anchor_eq_file = anchor_bad == 0
        if anchor_bad:
            first_bad = int(np.flatnonzero(anchor != expected_anchor)[0])
            errors.append(f"anchor_token_mismatch:count={anchor_bad}:first_row={first_bad}")

    first_matches_anchor0 = bool(first == int(anchor[0]))
    teacher_anchor_eq = (chosen[:-1] == anchor[1:]) if n >= 2 else np.zeros(0, dtype=bool)
    ta_matches = int(np.sum(teacher_anchor_eq))
    ta_total = int(teacher_anchor_eq.size)
    rec["alignment"] = {
        "pos_exact": pos_bad == 0,
        "cap_anchor_matches_ids_file": cap_anchor_eq_file,
        "first_matches_anchor0": first_matches_anchor0,
        "chosen_matches_next_anchor": ta_matches,
        "chosen_vs_next_anchor_total": ta_total,
        "chosen_matches_next_anchor_rate": safe_ratio(ta_matches, ta_total),
    }
    if strict_base_alignment and exp_scale_f32 == 0.0:
        if not first_matches_anchor0:
            errors.append("base_first_anchor0_mismatch")
        if ta_matches != ta_total:
            first_bad = int(np.flatnonzero(~teacher_anchor_eq)[0])
            errors.append(f"base_chosen_next_anchor_mismatch:count={ta_total - ta_matches}:first_row={first_bad}")
    elif exp_scale_f32 == 0.0 and (not first_matches_anchor0 or ta_matches != ta_total):
        warnings.append(
            f"base_teacher_anchor_divergence:first_ok={int(first_matches_anchor0)}:"
            f"step_mismatches={ta_total - ta_matches}/{ta_total}"
        )

    # 6. Thought gating (34/35/2)
    bad_gate_vals = int(np.sum((gated != 0) & (gated != 1)))
    if bad_gate_vals:
        errors.append(f"gated_invalid_value:count={bad_gate_vals}")
    exp_gated = expected_thought_gate(anchor, exp_scale_f32)
    gate_bad = int(np.sum(gated != exp_gated))
    if gate_bad:
        first_bad = int(np.flatnonzero(gated != exp_gated)[0])
        errors.append(f"thought_gate_mismatch:count={gate_bad}:first_row={first_bad}")
    active_count = int(np.sum(gated == 1))
    if exp_scale_f32 > 0.0 and active_count == 0:
        errors.append("think_gate_never_active")
    if exp_scale_f32 == 0.0 and active_count > 0:
        errors.append(f"base_gate_unexpectedly_active:count={active_count}")
    rec["thought_gate"] = {
        "expected_active_rows": int(np.sum(exp_gated == 1)),
        "actual_active_rows": active_count,
        "mismatch_rows": gate_bad,
        "open34_in_anchor": int(np.sum(anchor == THINK_OPEN)),
        "close35_in_anchor": int(np.sum(anchor == THINK_CLOSE)),
        "eos2_in_anchor": int(np.sum(anchor == EOS_TOKEN)),
    }

    # 7. Pre-EOS trimming diagnostics and checks
    eos_in_anchor = int(np.sum(anchor == EOS_TOKEN))
    if eos_in_anchor:
        errors.append(f"cap_eos_in_anchor:count={eos_in_anchor}")
    chosen_eos_idx = np.flatnonzero(chosen == EOS_TOKEN)
    first_chosen_eos = int(chosen_eos_idx[0]) if chosen_eos_idx.size else None
    post_eos_chosen_rows = int(n - 1 - first_chosen_eos) if first_chosen_eos is not None else 0
    rec["eos"] = {
        "eos_in_anchor": eos_in_anchor,
        "eos_in_chosen_count": int(chosen_eos_idx.size),
        "first_chosen_eos_row": first_chosen_eos,
        "post_eos_chosen_rows": post_eos_chosen_rows,
        "eos_in_draft_d1": int(np.sum(draft_tokens[:, 0] == EOS_TOKEN)),
        "eos_in_draft_d2": int(np.sum(draft_tokens[:, 1] == EOS_TOKEN)),
        "eos_in_draft_d3": int(np.sum(draft_tokens[:, 2] == EOS_TOKEN)),
    }
    if post_eos_chosen_rows > 0:
        warnings.append(f"chosen_eos_before_end:first_row={first_chosen_eos}:post_rows={post_eos_chosen_rows}")

    # 8. Top-64 teacher order and chosen
    top_errs, top_stats = verify_top64(top_ids, top_logits, chosen)
    errors.extend(top_errs)
    rec["top64"] = top_stats

    # 9. Depth 2/3 eligible rows & draft prefix acceptance
    elig_info = compute_depth_eligibility(anchor, chosen, draft_tokens, depth=depth)
    rec["acceptance"] = compute_acceptance_stats(anchor, chosen, draft_tokens, gated, elig_info)
    if active_count > 0:
        rec["acceptance_gated_off"] = compute_acceptance_stats(
            anchor, chosen, draft_tokens, gated, elig_info, mask=(gated == 0)
        )
        rec["acceptance_gated_on"] = compute_acceptance_stats(
            anchor, chosen, draft_tokens, gated, elig_info, mask=(gated == 1)
        )

    # Optional external depth mask verification
    if depth_mask_dir is not None:
        mask_path = depth_mask_dir / f"{cap_name}.depth_mask.npy"
        if not mask_path.exists():
            alt_path = depth_mask_dir / f"{rid}.depth_mask.npy"
            mask_path = alt_path if alt_path.exists() else mask_path
        if mask_path.exists():
            ext_mask = np.load(mask_path)
            mask_errs = verify_depth_mask(ext_mask, anchor, chosen, draft_tokens, depth=depth)
            errors.extend(mask_errs)
            rec["external_depth_mask"] = {"checked": True, "ok": len(mask_errs) == 0}
        else:
            rec["external_depth_mask"] = {"checked": False, "ok": None}

    rec["status"] = "pass" if not errors else "fail"
    loaded = LoadedCapture(
        entry=entry,
        header=header,
        pos=pos,
        anchor=anchor,
        draft_tokens=draft_tokens,
        draft_margins=draft_margins,
        gated=gated,
        chosen=chosen,
        top_ids=top_ids,
        top_logits=top_logits,
        elig_info=elig_info,
        metrics=rec["acceptance"],
    )
    return rec, loaded


def compare_pair(base: LoadedCapture, think: LoadedCapture) -> dict[str, Any]:
    """Compare a base (scale=0) and active (scale=0.85) capture sharing the same id."""
    errors: list[str] = []
    if base.header["n"] != think.header["n"]:
        errors.append("pair_row_count_mismatch")
        return {"id": base.entry["id"], "split": base.entry["split"], "status": "fail", "errors": errors}
    if base.header["stop"] != think.header["stop"] or base.header["tail_len"] != think.header["tail_len"]:
        errors.append("pair_prefix_geometry_mismatch")
    if not np.array_equal(base.pos, think.pos):
        errors.append("pair_pos_mismatch")
    if not np.array_equal(base.anchor, think.anchor):
        errors.append("pair_anchor_mismatch")

    n = base.header["n"]
    top1_eq = base.chosen == think.chosen
    draft1_eq = base.draft_tokens[:, 0] == think.draft_tokens[:, 0]
    g_on = think.gated == 1
    g_off = ~g_on
    first_on_idx = np.flatnonzero(g_on)
    if first_on_idx.size:
        pre_gate = np.arange(n) < int(first_on_idx[0])
    else:
        pre_gate = np.ones(n, dtype=bool)

    # Recall of base top-1 inside think top-64, and think top-1 inside base top-64
    base_in_think_top64 = (think.top_ids == base.chosen[:, None]).any(axis=1)
    think_in_base_top64 = (base.top_ids == think.chosen[:, None]).any(axis=1)

    return {
        "id": base.entry["id"],
        "split": base.entry["split"],
        "stop": base.header["stop"],
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "rows": int(n),
        "gated_on_rows": int(np.sum(g_on)),
        "gated_off_rows": int(np.sum(g_off)),
        "pre_gate_rows": int(np.sum(pre_gate)),
        "top1_agree_all": int(np.sum(top1_eq)),
        "top1_agree_all_rate": safe_ratio(int(np.sum(top1_eq)), n),
        "top1_agree_pre_gate": int(np.sum(top1_eq & pre_gate)),
        "top1_agree_pre_gate_rate": safe_ratio(int(np.sum(top1_eq & pre_gate)), int(np.sum(pre_gate))),
        "top1_agree_gated_off": int(np.sum(top1_eq & g_off)),
        "top1_agree_gated_off_rate": safe_ratio(int(np.sum(top1_eq & g_off)), int(np.sum(g_off))),
        "top1_agree_gated_on": int(np.sum(top1_eq & g_on)),
        "top1_agree_gated_on_rate": safe_ratio(int(np.sum(top1_eq & g_on)), int(np.sum(g_on))),
        "draft1_agree_all": int(np.sum(draft1_eq)),
        "draft1_agree_all_rate": safe_ratio(int(np.sum(draft1_eq)), n),
        "draft1_agree_pre_gate": int(np.sum(draft1_eq & pre_gate)),
        "draft1_agree_pre_gate_rate": safe_ratio(int(np.sum(draft1_eq & pre_gate)), int(np.sum(pre_gate))),
        "base_top1_in_think_top64": int(np.sum(base_in_think_top64)),
        "base_top1_in_think_top64_rate": safe_ratio(int(np.sum(base_in_think_top64)), n),
        "think_top1_in_base_top64": int(np.sum(think_in_base_top64)),
        "think_top1_in_base_top64_rate": safe_ratio(int(np.sum(think_in_base_top64)), n),
        "base_d1_hits": int(np.sum(base.draft_tokens[:, 0] == base.chosen)),
        "think_d1_hits": int(np.sum(think.draft_tokens[:, 0] == think.chosen)),
    }


def summarize_pairs(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [p for p in pairs if p.get("status") == "pass"]
    if not valid:
        return {"pairs": 0}
    sum_keys = (
        "rows",
        "gated_on_rows",
        "gated_off_rows",
        "pre_gate_rows",
        "top1_agree_all",
        "top1_agree_pre_gate",
        "top1_agree_gated_off",
        "top1_agree_gated_on",
        "draft1_agree_all",
        "draft1_agree_pre_gate",
        "base_top1_in_think_top64",
        "think_top1_in_base_top64",
        "base_d1_hits",
        "think_d1_hits",
    )
    out: dict[str, Any] = {"pairs": len(valid)}
    for k in sum_keys:
        out[k] = int(sum(p[k] for p in valid))
    out["top1_agree_all_rate"] = safe_ratio(out["top1_agree_all"], out["rows"])
    out["top1_agree_pre_gate_rate"] = safe_ratio(out["top1_agree_pre_gate"], out["pre_gate_rows"])
    out["top1_agree_gated_off_rate"] = safe_ratio(out["top1_agree_gated_off"], out["gated_off_rows"])
    out["top1_agree_gated_on_rate"] = safe_ratio(out["top1_agree_gated_on"], out["gated_on_rows"])
    out["draft1_agree_all_rate"] = safe_ratio(out["draft1_agree_all"], out["rows"])
    out["draft1_agree_pre_gate_rate"] = safe_ratio(out["draft1_agree_pre_gate"], out["pre_gate_rows"])
    out["base_top1_in_think_top64_rate"] = safe_ratio(out["base_top1_in_think_top64"], out["rows"])
    out["think_top1_in_base_top64_rate"] = safe_ratio(out["think_top1_in_base_top64"], out["rows"])
    return out


def audit_track5(
    track_dir: Path,
    manifest_path: Path | None = None,
    depth_mask_dir: Path | None = None,
    strict_base_alignment: bool = False,
) -> dict[str, Any]:
    if manifest_path is None:
        manifest_path = track_dir / "paired.jsonl"
    entries, manifest_errors = parse_manifest(manifest_path)

    expected_caps = {str(e["capture"]) for e in entries}
    actual_caps = sorted(p.name for p in track_dir.glob("*.cap")) if track_dir.exists() else []
    unexpected_caps = sorted(c for c in actual_caps if c not in expected_caps)

    capture_results: list[dict[str, Any]] = []
    loaded_by_key: dict[tuple[str, str], LoadedCapture] = {}

    for entry in entries:
        rec, loaded = audit_entry(
            entry,
            track_dir,
            depth_mask_dir=depth_mask_dir,
            strict_base_alignment=strict_base_alignment,
        )
        capture_results.append(rec)
        if loaded is not None:
            loaded_by_key[(str(entry["id"]), str(entry["_arm"]))] = loaded

    # Acceptance summaries by split and (split, arm)
    by_split_arm: dict[str, Any] = {}
    by_split: dict[str, Any] = {}
    for split in ALLOWED_SPLITS:
        split_items = [c.metrics for c in loaded_by_key.values() if c.entry["split"] == split]
        if split_items:
            by_split[split] = merge_acceptance_stats(split_items)
        for arm in ("base", "think"):
            items = [c.metrics for c in loaded_by_key.values() if c.entry["split"] == split and c.entry["_arm"] == arm]
            if items:
                by_split_arm[f"{split}/{arm}"] = merge_acceptance_stats(items)

    think_gated_on_by_split: dict[str, Any] = {}
    think_gated_off_by_split: dict[str, Any] = {}
    for split in ALLOWED_SPLITS:
        on_items = [
            r["acceptance_gated_on"]
            for r in capture_results
            if r["status"] in ("pass", "fail") and r["split"] == split and "acceptance_gated_on" in r
        ]
        off_items = [
            r["acceptance_gated_off"]
            for r in capture_results
            if r["status"] in ("pass", "fail") and r["split"] == split and "acceptance_gated_off" in r
        ]
        if on_items:
            think_gated_on_by_split[split] = merge_acceptance_stats(on_items)
        if off_items:
            think_gated_off_by_split[split] = merge_acceptance_stats(off_items)

    # Base vs active (think) pair comparisons
    pair_ids = sorted({str(e["id"]) for e in entries if e["_arm"] == "think"})
    pair_results: list[dict[str, Any]] = []
    for rid in pair_ids:
        b = loaded_by_key.get((rid, "base"))
        t = loaded_by_key.get((rid, "think"))
        if b is not None and t is not None:
            pair_results.append(compare_pair(b, t))
        else:
            pair_results.append(
                {
                    "id": rid,
                    "split": next((e["split"] for e in entries if e["id"] == rid), "unknown"),
                    "status": "incomplete_pair",
                    "has_base": b is not None,
                    "has_think": t is not None,
                    "errors": [],
                }
            )

    pair_summary = {
        "all": summarize_pairs(pair_results),
        "train": summarize_pairs([p for p in pair_results if p.get("split") == "train"]),
        "eval": summarize_pairs([p for p in pair_results if p.get("split") == "eval"]),
    }

    counts = {
        "manifest_entries": len(entries),
        "expected_pairs": len(pair_ids),
        "present_cap_files": len(actual_caps),
        "unexpected_cap_files": len(unexpected_caps),
        "pass": sum(1 for r in capture_results if r["status"] == "pass"),
        "fail": sum(1 for r in capture_results if r["status"] == "fail"),
        "incomplete_or_truncated": sum(1 for r in capture_results if r["status"] == "incomplete_or_truncated"),
        "missing": sum(1 for r in capture_results if r["status"] == "missing"),
        "pair_pass": sum(1 for p in pair_results if p["status"] == "pass"),
        "pair_fail": sum(1 for p in pair_results if p["status"] == "fail"),
        "pair_incomplete": sum(1 for p in pair_results if p["status"] == "incomplete_pair"),
    }

    has_failures = (
        bool(manifest_errors)
        or bool(unexpected_caps)
        or counts["fail"] > 0
        or counts["incomplete_or_truncated"] > 0
        or counts["pair_fail"] > 0
    )
    complete = counts["missing"] == 0 and counts["incomplete_or_truncated"] == 0

    return {
        "schema": "s5oracle_audit_v1",
        "track_dir": str(track_dir),
        "manifest": str(manifest_path),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_errors": manifest_errors,
        "unexpected_cap_files": unexpected_caps,
        "counts": counts,
        "complete": complete,
        "ok": not has_failures,
        "acceptance_by_split": by_split,
        "acceptance_by_split_arm": by_split_arm,
        "think_acceptance_gated_off_by_split": think_gated_off_by_split,
        "think_acceptance_gated_on_by_split": think_gated_on_by_split,
        "pair_summary": pair_summary,
        "pairs": pair_results,
        "captures": capture_results,
    }


def fmt_pct(val: float | None) -> str:
    return "-" if val is None else f"{val * 100.0:.2f}%"


def fmt_num(val: float | None) -> str:
    return "-" if val is None else f"{val:.3f}"


def print_summary(report: dict[str, Any]) -> None:
    c = report["counts"]
    print(f"S5_AUDIT_STATUS ok={report['ok']} complete={report['complete']} utc={report['timestamp_utc']}")
    print(
        f"COUNTS manifest={c['manifest_entries']} pass={c['pass']} fail={c['fail']} "
        f"truncated={c['incomplete_or_truncated']} missing={c['missing']} "
        f"unexpected={c['unexpected_cap_files']} "
        f"pairs_ok={c['pair_pass']}/{c['expected_pairs']} pairs_fail={c['pair_fail']}"
    )
    if report["manifest_errors"]:
        print(f"MANIFEST_ERRORS: {'; '.join(report['manifest_errors'])}")
    if report["unexpected_cap_files"]:
        print(f"UNEXPECTED_CAP_FILES: {', '.join(report['unexpected_cap_files'])}")

    if report["acceptance_by_split_arm"]:
        print("\nDRAFT PREFIX ACCEPTANCE BY SPLIT / ARM (strict anchor+teacher+pre-EOS eligible):")
        print("group         caps  rows   d1%     elig2  d2_c%   elig3  d3_c%   meanL_h3  rawL_h3")
        for key in sorted(report["acceptance_by_split_arm"]):
            s = report["acceptance_by_split_arm"][key]
            print(
                f"{key:13s} {s['captures']:4d} {s['rows']:5d} {fmt_pct(s['d1_accept']):>7s} "
                f"{s['elig_d2']:6d} {fmt_pct(s['d2_cond_accept']):>7s} "
                f"{s['elig_d3']:6d} {fmt_pct(s['d3_cond_accept']):>7s} "
                f"{fmt_num(s['mean_prefix_len_h3']):>8s} {fmt_num(s['raw_mean_prefix_len_h3']):>8s}"
            )

    if report["acceptance_by_split"]:
        print("\nDRAFT PREFIX ACCEPTANCE BY SPLIT (all arms combined):")
        for split in sorted(report["acceptance_by_split"]):
            s = report["acceptance_by_split"][split]
            print(
                f"  {split:5s}: caps={s['captures']} rows={s['rows']} d1={fmt_pct(s['d1_accept'])} "
                f"d2_cond={fmt_pct(s['d2_cond_accept'])} ({s['d2_hits']}/{s['elig_d2']}) "
                f"d3_cond={fmt_pct(s['d3_cond_accept'])} ({s['d3_hits']}/{s['elig_d3']}) "
                f"meanL_h3={fmt_num(s['mean_prefix_len_h3'])} rawL_h3={fmt_num(s['raw_mean_prefix_len_h3'])}"
            )

    if report["think_acceptance_gated_on_by_split"] or report["think_acceptance_gated_off_by_split"]:
        print("\nTHINK CAPTURE ACCEPTANCE BY THOUGHT GATE:")
        for split in ALLOWED_SPLITS:
            if split in report["think_acceptance_gated_off_by_split"]:
                s = report["think_acceptance_gated_off_by_split"][split]
                print(
                    f"  {split:5s} gate=0: rows={s['rows']} d1={fmt_pct(s['d1_accept'])} "
                    f"d2_cond={fmt_pct(s['d2_cond_accept'])} d3_cond={fmt_pct(s['d3_cond_accept'])} "
                    f"meanL_h3={fmt_num(s['mean_prefix_len_h3'])}"
                )
            if split in report["think_acceptance_gated_on_by_split"]:
                s = report["think_acceptance_gated_on_by_split"][split]
                print(
                    f"  {split:5s} gate=1: rows={s['rows']} d1={fmt_pct(s['d1_accept'])} "
                    f"d2_cond={fmt_pct(s['d2_cond_accept'])} d3_cond={fmt_pct(s['d3_cond_accept'])} "
                    f"meanL_h3={fmt_num(s['mean_prefix_len_h3'])}"
                )

    ps = report["pair_summary"]
    if ps["all"].get("pairs", 0) > 0:
        print("\nBASE VS ACTIVE (THINK) TOP-1 AGREEMENT:")
        for grp in ("all", "train", "eval"):
            p = ps[grp]
            if p.get("pairs", 0) == 0:
                continue
            print(
                f"  {grp:5s}: pairs={p['pairs']} rows={p['rows']} "
                f"top1_all={fmt_pct(p['top1_agree_all_rate'])} "
                f"pre_gate={fmt_pct(p['top1_agree_pre_gate_rate'])} ({p['top1_agree_pre_gate']}/{p['pre_gate_rows']}) "
                f"gate_off={fmt_pct(p['top1_agree_gated_off_rate'])} "
                f"gate_on={fmt_pct(p['top1_agree_gated_on_rate'])} ({p['top1_agree_gated_on']}/{p['gated_on_rows']}) "
                f"draft1={fmt_pct(p['draft1_agree_all_rate'])}"
            )
            print(
                f"         top64_recall base_in_think={fmt_pct(p['base_top1_in_think_top64_rate'])} "
                f"think_in_base={fmt_pct(p['think_top1_in_base_top64_rate'])}"
            )

    bad_caps = [r for r in report["captures"] if r["status"] in ("fail", "incomplete_or_truncated")]
    if bad_caps:
        print("\nFAILED / TRUNCATED CAPTURES:")
        for r in bad_caps:
            print(f"  {r['capture']} [{r['status']}]: {'; '.join(r['errors'])}")

    warn_caps = [r for r in report["captures"] if r["warnings"]]
    if warn_caps:
        print("\nWARNINGS:")
        for r in warn_caps:
            print(f"  {r['capture']}: {'; '.join(r['warnings'])}")

    present_ok = [r for r in report["captures"] if r["status"] == "pass"]
    if present_ok:
        print("\nPER-CAPTURE PASS SUMMARY:")
        for r in present_ok:
            a = r["acceptance"]
            al = r["alignment"]
            tg = r["thought_gate"]
            eos = r["eos"]
            print(
                f"  {r['capture']:30s} {r['split']:5s} rows={a['rows']:3d} "
                f"gate_on={tg['actual_active_rows']:3d} "
                f"ch==nextA={al['chosen_matches_next_anchor']}/{al['chosen_vs_next_anchor_total']} "
                f"eos_ch={eos['eos_in_chosen_count']} "
                f"d1={fmt_pct(a['d1_accept'])} d2_c={fmt_pct(a['d2_cond_accept'])} "
                f"d3_c={fmt_pct(a['d3_cond_accept'])} L3={fmt_num(a['mean_prefix_len_h3'])}"
            )

    bad_pairs = [p for p in report["pairs"] if p["status"] == "fail"]
    if bad_pairs:
        print("\nFAILED PAIRS:")
        for p in bad_pairs:
            print(f"  {p['id']}: {'; '.join(p['errors'])}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent CPU NumPy audit for Track 5 VJN5CAP1 captures.")
    ap.add_argument(
        "--track-dir",
        type=Path,
        default=Path("/srv/dev-bulk/datasets/torchspec/nano-english/track5"),
        help="Directory holding paired.jsonl, *anchor.ids, and *.cap files.",
    )
    ap.add_argument("--manifest", type=Path, default=None, help="Override path to paired.jsonl.")
    ap.add_argument("--depth-mask-dir", type=Path, default=None, help="Optional dir of *.depth_mask.npy to verify.")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report (no raw tokens/text).")
    ap.add_argument(
        "--require-complete",
        action="store_true",
        help="Exit non-zero if any manifest capture is missing or truncated.",
    )
    ap.add_argument(
        "--strict-base-alignment",
        action="store_true",
        help="Fail base captures if chosen[t] != anchor[t+1] or first != anchor[0].",
    )
    ap.add_argument(
        "--wait-sec",
        type=int,
        default=0,
        help="Optional max seconds (capped at 420) to wait for at least one .cap file if none exist yet.",
    )
    ap.add_argument("--poll-sec", type=int, default=15, help="Poll interval when --wait-sec > 0.")
    args = ap.parse_args(argv)

    os.environ["VJ_ALLOW_GPU"] = "0"
    wait_cap = min(max(args.wait_sec, 0), 420)
    if wait_cap > 0 and args.track_dir.exists() and not list(args.track_dir.glob("*.cap")):
        deadline = time.monotonic() + wait_cap
        while time.monotonic() < deadline:
            if list(args.track_dir.glob("*.cap")):
                break
            rem = deadline - time.monotonic()
            time.sleep(min(max(args.poll_sec, 1), max(rem, 0.0)))

    if not args.track_dir.exists():
        print(f"ERROR: track dir not found: {args.track_dir}", file=sys.stderr)
        return 2

    report = audit_track5(
        args.track_dir,
        manifest_path=args.manifest,
        depth_mask_dir=args.depth_mask_dir,
        strict_base_alignment=args.strict_base_alignment,
    )
    print_summary(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not report["ok"]:
        return 1
    if args.require_complete and not report["complete"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
