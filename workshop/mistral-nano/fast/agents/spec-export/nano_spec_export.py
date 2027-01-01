#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone CPU converter: Mistral 5 Nano (.taps + .mtp) -> TorchSpec OfflineDataset.

Features:
- Strictly CPU-only and offline. Never imports or initializes GPU runtimes.
  Pure stdlib + numpy are used for inspection, alignment verification, English
  filtering, workload clustering, leakage auditing, and the ``npz`` backend.
  ``torch`` (CPU-only, ``OMP_NUM_THREADS=1``) is imported lazily only for the
  ``offline-pt`` backend (TorchSpec ``OfflineDataset`` schema version 1 ``pt``).
- Verifies true position and tap alignment between ``.taps`` and ``.mtp`` against
  ``m5n_fast_offline.inc``, ``fast_drafts.py``, and ``MTPDepthModel.forward``.
  Omits unaligned, corrupted, or non-English captures.
- Never synthesizes missing hidden states or target logits. Stores ``input_ids``
  of length ``T = question_rows + cont_rows`` so every token has a real captured
  hidden state in ``hidden_states`` and ``last_hidden_states``; preserves the
  final verified token ``mtp[-1, 23]`` (with ``has_last_verified_tap=False``) and
  every real captured draft token, margin, timing, and acceptance label in
  ``metadata["mtp"]``.
- Enforces strictly disjoint train/eval splits by workload/question cluster
  across all context lengths and wrapper suites (``original``, ``answer``,
  ``public``), and audits/flags any cross-split leakage (workload label, exact
  question, question prefix, cluster ID, question token n-gram Jaccard, full
  sequence).
- Never prints private tokens or decoded text to stdout, stderr, or reports.
- Refuses to write without an explicit ``--out`` destination and refuses known
  read-only source/evidence/release directories.
"""

from __future__ import annotations

import os

# Disable GPU device visibility and cap CPU BLAS/OpenMP threads before any
# numeric library loads.
os.environ["VJ_ALLOW_GPU"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import base64
import hashlib
import json
import math
import random
import re
import struct
import sys
import tempfile
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Verified Mistral 5 Nano constants
# (core/m5n_model.hpp, m5n_spec.hpp, m5n_fast_capture.inc, m5n_fast_offline.inc)
# ---------------------------------------------------------------------------
NANO_DIM = 3072
NANO_VOCAB = 262144
NANO_MAX_CONTEXT = 1048576
NANO_TAPS_COUNT = 6
NANO_TAP_LAYER_IDS = (3, 12, 21, 22, 32, 40)  # 5 mixer inputs + post-norm head_in
NANO_DEFAULT_AUX_TAP_INDICES = (0, 1, 2, 3, 4)  # blocks [3, 12, 21, 22, 32]
NANO_LAST_HIDDEN_TAP_INDEX = 5  # post-norm head_in (last_hidden_states_prenorm=False)
NANO_CONT_ROWS = 255
NANO_MTP_COLS = 24
NANO_CAPTURED_DRAFT_WIDTH = 7
NANO_MODEL_MTP_DEPTH = 3
NANO_MAX_CHUNK = 32
DEFAULT_TOKENIZER = Path("/srv/dev-bulk/builds/m5n/engine/work/tekken.json")
DEFAULT_TARGET_MODEL_PATH = "/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4"

# Read-only trees that CLI must never write into.
FORBIDDEN_WRITE_ROOTS = (
    Path("/srv/dev/projects/m5n-fast"),
    Path("/srv/dev/projects/torchspec-vegajet"),
    Path("/srv/dev-bulk/builds/m5n/release"),
    Path("/srv/dev-bulk/builds/m5n/fast/bench"),
    Path("/srv/dev-bulk/builds/m5n/fast/agents/spec-helium"),
)

# Language detection stopwords (aligned with torchspec/vegajet/capture.py).
_EN_STOPWORDS = frozenset(
    {
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
        "be", "before", "between", "but", "by", "can", "do", "does", "each", "first",
        "for", "from", "has", "have", "how", "if", "in", "into", "is", "it", "its",
        "more", "most", "new", "not", "of", "on", "one", "only", "or", "over", "should",
        "some", "such", "than", "that", "the", "their", "then", "there", "these", "this",
        "those", "to", "two", "under", "use", "used", "using", "value", "values", "was",
        "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
        "you", "your", "return", "implement", "function", "file", "files", "code",
    }
)
_FOREIGN_STOPWORDS = frozenset(
    {
        "el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "es", "por",
        "con", "para", "se", "del", "al", "como", "pero", "más", "este", "esta",
        "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "von", "zu",
        "den", "dem", "des", "sich", "auf", "für", "auch", "oder", "werden", "wird",
        "le", "les", "une", "est", "dans", "pour", "qui", "sur", "pas", "avec", "ce",
        "il", "elle", "nous", "vous", "ils", "sont", "mais", "comme", "plus",
        "o", "os", "um", "uma", "em", "não", "com", "por", "para", "que", "como",
    }
)
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EXACT_INT_RE = re.compile(r"^[+-]?\d+$")
_STEM_RE = re.compile(r"^(\d+)-(.+)$")


# ---------------------------------------------------------------------------
# Lightweight Tekken decoder (no text ever printed or persisted)
# ---------------------------------------------------------------------------


class TekkenDecoder:
    """Minimal read-only Tekken token-ID -> text decoder for English checks."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        nspec = int(data["config"]["default_num_special_tokens"])
        self.nspec = nspec
        self.special_ids = {int(t["rank"]) for t in data["special_tokens"]}
        self.ranks_by_id: dict[int, bytes] = {
            int(t["rank"]) + nspec: base64.b64decode(t["token_bytes"])
            for t in data["vocab"]
        }

    def decode_non_special(self, token_ids: Sequence[int] | np.ndarray) -> str:
        buf = bytearray()
        ranks = self.ranks_by_id
        specials = self.special_ids
        for raw in token_ids:
            tid = int(raw)
            piece = ranks.get(tid)
            if piece is not None:
                buf.extend(piece)
            elif tid in specials:
                # Separate segments around control tokens without inventing words.
                buf.extend(b" ")
        return buf.decode("utf-8", errors="replace")


def _has_non_latin_script(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (
            0x0400 <= cp <= 0x052F  # Cyrillic
            or 0x0590 <= cp <= 0x05FF  # Hebrew
            or 0x0600 <= cp <= 0x06FF  # Arabic
            or 0x0900 <= cp <= 0x097F  # Devanagari
            or 0x0E00 <= cp <= 0x0E7F  # Thai
            or 0x3040 <= cp <= 0x30FF  # Hiragana / Katakana
            or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
            or 0xAC00 <= cp <= 0xD7AF  # Hangul
        ):
            return True
    return False


def check_text_english(text: str, *, min_latin_frac: float = 0.92) -> dict[str, Any]:
    """Return privacy-safe numeric/boolean English check results (zero text)."""
    stripped = text.strip()
    if not stripped:
        return {
            "passed": False,
            "reason": "empty_text",
            "n_letters": 0,
            "latin_frac": 0.0,
            "non_latin_script": False,
            "n_words": 0,
            "en_hits": 0,
            "foreign_hits": 0,
        }
    letters = [ch for ch in stripped if ch.isalpha()]
    bad_script = _has_non_latin_script(stripped)
    if not letters:
        return {
            "passed": not bad_script,
            "reason": "non_latin_script" if bad_script else "no_letters",
            "n_letters": 0,
            "latin_frac": 0.0 if bad_script else 1.0,
            "non_latin_script": bad_script,
            "n_words": 0,
            "en_hits": 0,
            "foreign_hits": 0,
        }
    latin = 0
    for ch in letters:
        cp = ord(ch)
        if cp < 128 or "LATIN" in unicodedata.name(ch, ""):
            latin += 1
    latin_frac = latin / len(letters)
    words = _WORD_RE.findall(stripped.lower())
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    foreign_hits = sum(1 for w in words if w in _FOREIGN_STOPWORDS)

    reason = "ok"
    passed = True
    if bad_script:
        passed = False
        reason = "non_latin_script"
    elif latin_frac < min_latin_frac:
        passed = False
        reason = "low_latin_frac"
    elif len(words) >= 5 and foreign_hits >= 2 and en_hits <= foreign_hits:
        passed = False
        reason = "foreign_stopwords"

    return {
        "passed": passed,
        "reason": reason,
        "n_letters": len(letters),
        "latin_frac": round(latin_frac, 4),
        "non_latin_script": bad_script,
        "n_words": len(words),
        "en_hits": en_hits,
        "foreign_hits": foreign_hits,
    }


def _is_en_tag(value: str | None) -> bool:
    if value is None:
        return True
    norm = value.strip().lower().replace("_", "-")
    return norm in ("en", "eng", "english") or norm.startswith("en-")


def check_sample_language(
    question_ids: np.ndarray,
    continuation_ids: np.ndarray,
    decoder: TekkenDecoder | None,
    *,
    explicit_language: str | None = None,
    min_latin_frac: float = 0.92,
    require_tokenizer: bool = True,
) -> dict[str, Any]:
    """Check English-only eligibility without returning or printing any text."""
    if not _is_en_tag(explicit_language):
        return {
            "passed": False,
            "reason": "explicit_non_english_tag",
            "explicit_language": str(explicit_language).lower(),
            "tokenizer_used": False,
        }
    if decoder is None:
        if require_tokenizer:
            return {
                "passed": False,
                "reason": "missing_tokenizer",
                "tokenizer_used": False,
            }
        return {
            "passed": True,
            "reason": "unchecked_no_tokenizer",
            "tokenizer_used": False,
        }

    q_text = decoder.decode_non_special(question_ids)
    c_text = decoder.decode_non_special(continuation_ids)
    q_res = check_text_english(q_text, min_latin_frac=min_latin_frac)
    c_res = check_text_english(c_text, min_latin_frac=min_latin_frac)
    comb_res = check_text_english(q_text + "\n" + c_text, min_latin_frac=min_latin_frac)

    passed = q_res["passed"] and c_res["passed"] and comb_res["passed"]
    if passed:
        reason = "ok"
    elif not q_res["passed"]:
        reason = f"question_{q_res['reason']}"
    elif not c_res["passed"]:
        reason = f"continuation_{c_res['reason']}"
    else:
        reason = f"combined_{comb_res['reason']}"

    return {
        "passed": passed,
        "reason": reason,
        "tokenizer_used": True,
        "explicit_language": explicit_language,
        "question": q_res,
        "continuation": c_res,
        "combined": comb_res,
    }


# ---------------------------------------------------------------------------
# Hashing, stem parsing, and path safety
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(chunk_bytes):
            h.update(buf)
    return h.hexdigest()


def sha256_int64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<i8").tobytes()).hexdigest()


def question_ngram_hashes(tokens: np.ndarray, n: int = 12) -> set[int]:
    """Return compact 64-bit hashes of sliding token n-grams (never raw tokens)."""
    length = int(tokens.shape[0])
    if n <= 0 or length == 0:
        return set()
    eff_n = min(n, length)
    arr = np.ascontiguousarray(tokens, dtype="<i4")
    out: set[int] = set()
    for i in range(length - eff_n + 1):
        digest = hashlib.blake2b(arr[i : i + eff_n].tobytes(), digest_size=8).digest()
        out.add(int.from_bytes(digest, "little"))
    return out


def parse_capture_stem(stem: str) -> dict[str, Any]:
    """Parse ``<stop>-[answer-|public-]<workload>`` into structured fields."""
    m = _STEM_RE.fullmatch(stem)
    if not m:
        raise ValueError(f"cannot parse capture stem {stem!r}: expected '<stop>-<name>'")
    stop = int(m.group(1))
    rest = m.group(2)
    if rest.startswith("answer-"):
        suite = "answer"
        workload = rest[len("answer-") :]
    elif rest.startswith("public-"):
        suite = "public"
        workload = rest[len("public-") :]
    else:
        suite = "original"
        workload = rest
    if not workload:
        raise ValueError(f"empty workload name in stem {stem!r}")
    return {
        "stem": stem,
        "stop": stop,
        "suite": suite,
        "workload_label": workload,
    }


def sanitize_id(text: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return clean or "sample"


def check_destination_safe(out_dir: Path, *, overwrite: bool) -> None:
    resolved = out_dir.expanduser().resolve()
    for root in FORBIDDEN_WRITE_ROOTS:
        forbidden = root.resolve()
        if resolved == forbidden or forbidden in resolved.parents:
            raise ValueError(
                f"refusing to write inside protected read-only path: {resolved}"
            )
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"destination exists and is not a directory: {resolved}")
        if any(resolved.iterdir()) and not overwrite:
            raise ValueError(
                f"destination directory is non-empty ({resolved}); pass --overwrite to replace"
            )


# ---------------------------------------------------------------------------
# Strict binary readers & alignment verification
# ---------------------------------------------------------------------------


def _parse_int_field(raw: str) -> int:
    if _EXACT_INT_RE.fullmatch(raw):
        return int(raw)
    val = float(raw)
    if not math.isfinite(val) or val != math.floor(val):
        raise ValueError("non-integer token/position field in .mtp")
    return int(val)


def read_mtp_file(
    mtp_path: Path,
    *,
    expected_rows: int = NANO_CONT_ROWS,
    draft_width: int = NANO_CAPTURED_DRAFT_WIDTH,
    vocab_size: int = NANO_VOCAB,
    max_context: int = NANO_MAX_CONTEXT,
) -> dict[str, Any]:
    """Read and strictly validate a ``.mtp`` draft trace file."""
    expected_cols = 2 + 3 * draft_width + 1
    int_cols = {0, 1, expected_cols - 1}
    for k in range(draft_width):
        int_cols.add(2 + 3 * k)

    abs_pos: list[int] = []
    anchors: list[int] = []
    draft_toks: list[list[int]] = []
    draft_margins: list[list[float]] = []
    draft_ms: list[list[float]] = []
    verified_next: list[int] = []

    with mtp_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != expected_cols:
                raise ValueError(
                    f"mtp line {line_no}: got {len(parts)} columns, expected {expected_cols}"
                )
            p = _parse_int_field(parts[0])
            if not (0 <= p < max_context):
                raise ValueError(f"mtp line {line_no}: abs position out of [0, {max_context})")
            anchor = _parse_int_field(parts[1])
            if not (0 <= anchor < vocab_size):
                raise ValueError(f"mtp line {line_no}: anchor token out of [0, {vocab_size})")
            dt_row: list[int] = []
            dm_row: list[float] = []
            ms_row: list[float] = []
            for k in range(draft_width):
                base = 2 + 3 * k
                dt = _parse_int_field(parts[base])
                if not (0 <= dt < vocab_size):
                    raise ValueError(f"mtp line {line_no}: draft token k={k} out of range")
                margin = float(parts[base + 1])
                ms = float(parts[base + 2])
                if not (math.isfinite(margin) and margin >= 0.0):
                    raise ValueError(f"mtp line {line_no}: invalid margin at k={k}")
                if not (math.isfinite(ms) and ms > 0.0):
                    raise ValueError(f"mtp line {line_no}: invalid timing at k={k}")
                dt_row.append(dt)
                dm_row.append(margin)
                ms_row.append(ms)
            vn = _parse_int_field(parts[expected_cols - 1])
            if not (0 <= vn < vocab_size):
                raise ValueError(f"mtp line {line_no}: verified next token out of range")
            abs_pos.append(p)
            anchors.append(anchor)
            draft_toks.append(dt_row)
            draft_margins.append(dm_row)
            draft_ms.append(ms_row)
            verified_next.append(vn)

    if len(abs_pos) != expected_rows:
        raise ValueError(f"mtp row count {len(abs_pos)} != expected {expected_rows}")

    return {
        "abs_positions": np.asarray(abs_pos, dtype=np.int64),
        "anchor_tokens": np.asarray(anchors, dtype=np.int64),
        "draft_tokens": np.asarray(draft_toks, dtype=np.int64),
        "draft_margins": np.asarray(draft_margins, dtype=np.float64),
        "draft_ms": np.asarray(draft_ms, dtype=np.float64),
        "verified_next_tokens": np.asarray(verified_next, dtype=np.int64),
    }


def read_taps_file(
    taps_path: Path,
    *,
    dim: int = NANO_DIM,
    n_taps: int = NANO_TAPS_COUNT,
    vocab_size: int = NANO_VOCAB,
    max_chunk: int = NANO_MAX_CHUNK,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Read and strictly validate a ``.taps`` binary chunk stream.

    Returns ``(tokens[T], taps[n_taps, T, dim], n_chunks)``.
    """
    file_size = taps_path.stat().st_size
    if file_size <= 0:
        raise ValueError("empty .taps file")
    bytes_read = 0
    chunks = 0
    id_parts: list[np.ndarray] = []
    tap_parts: list[np.ndarray] = []

    with taps_path.open("rb") as f:
        while hdr := f.read(4):
            bytes_read += len(hdr)
            if len(hdr) != 4:
                raise ValueError(f"truncated chunk header at chunk {chunks}")
            n = struct.unpack("<I", hdr)[0]
            if not (1 <= n <= max_chunk):
                raise ValueError(f"invalid chunk length {n} at chunk {chunks}")
            ids = np.fromfile(f, dtype="<i4", count=n)
            bytes_read += ids.size * 4
            if ids.size != n:
                raise ValueError(f"truncated token ids at chunk {chunks}")
            if not ((ids >= 0) & (ids < vocab_size)).all():
                raise ValueError(f"token id out of [0, {vocab_size}) at chunk {chunks}")
            feat_count = n * n_taps * dim
            feats = np.fromfile(f, dtype="<f4", count=feat_count)
            bytes_read += feats.size * 4
            if feats.size != feat_count:
                raise ValueError(f"truncated feature payload at chunk {chunks}")
            feats = feats.reshape(n_taps, n, dim)
            if not np.isfinite(feats).all():
                raise ValueError(f"non-finite feature value at chunk {chunks}")
            norms = np.linalg.norm(feats, axis=2)
            if not (norms > 0.0).all():
                raise ValueError(f"zero-norm feature row at chunk {chunks}")
            id_parts.append(ids)
            tap_parts.append(feats)
            chunks += 1

    if bytes_read != file_size:
        raise ValueError(f"taps byte mismatch: read {bytes_read} != size {file_size}")
    if not id_parts:
        raise ValueError("no chunks found in .taps file")
    tokens = np.concatenate(id_parts).astype(np.int64, copy=False)
    taps = np.concatenate(tap_parts, axis=1).astype(np.float32, copy=False)
    return tokens, taps, chunks


def compute_acceptance_labels(
    draft_tokens: np.ndarray,
    full_continuation: np.ndarray,
) -> dict[str, Any]:
    """Compute exact greedy acceptance labels matching ``fast_drafts.py:lengths``.

    ``draft_tokens`` has shape ``[cont, width]``.
    ``full_continuation`` has shape ``[cont + 1]``:
    ``[anchor_0, verified_next_0, ..., verified_next_{cont-1}]``.
    """
    cont, width = draft_tokens.shape
    if full_continuation.shape != (cont + 1,):
        raise ValueError("full_continuation length must equal cont + 1")

    truth_matrix = np.stack(
        [np.pad(full_continuation[1 + d :], (0, d), constant_values=-2) for d in range(width)],
        axis=1,
    )
    valid_target_mask = (truth_matrix >= 0).astype(np.int8)
    token_match_flags = ((draft_tokens == truth_matrix) & (truth_matrix >= 0)).astype(np.int8)
    accept_flags = np.cumprod(token_match_flags, axis=1, dtype=np.int8)
    accepted_len_k7 = accept_flags.sum(axis=1, dtype=np.int64)
    k3 = min(NANO_MODEL_MTP_DEPTH, width)
    accepted_len_k3 = accept_flags[:, :k3].sum(axis=1, dtype=np.int64)

    return {
        "valid_target_mask_k7": valid_target_mask,
        "token_match_flags_k7": token_match_flags,
        "accept_flags_k7": accept_flags,
        "accepted_len_k7": accepted_len_k7,
        "accepted_len_k3": accepted_len_k3,
        "by_depth_k7": [int(np.count_nonzero(accepted_len_k7 >= d)) for d in range(1, width + 1)],
        "by_depth_k3": [int(np.count_nonzero(accepted_len_k3 >= d)) for d in range(1, k3 + 1)],
        "baseline_mean_accept_k7": float(accepted_len_k7.mean()),
        "baseline_mean_accept_k3": float(accepted_len_k3.mean()),
    }


def verify_nano_mtp_alignment(
    tokens: np.ndarray,
    taps: np.ndarray,
    mtp: Mapping[str, np.ndarray],
    *,
    stop: int,
    cont_rows: int = NANO_CONT_ROWS,
    model_depth: int = NANO_MODEL_MTP_DEPTH,
    max_context: int = NANO_MAX_CONTEXT,
) -> dict[str, Any]:
    """Verify exact position/tap alignment with ``m5n_fast_offline.inc`` and ``MTPDepthModel``."""
    n_tok = int(tokens.shape[0])
    if taps.ndim != 3 or taps.shape[1] != n_tok:
        raise ValueError("taps time axis does not match token length")
    if n_tok <= cont_rows:
        raise ValueError(f"missing prompt/question rows: n_tokens={n_tok} <= {cont_rows}")
    question_rows = n_tok - cont_rows
    if stop < 0 or stop + n_tok >= max_context:
        raise ValueError("stop + n_tokens exceeds model context capacity")

    abs_pos = mtp["abs_positions"]
    anchors = mtp["anchor_tokens"]
    verified_next = mtp["verified_next_tokens"]

    # 1. Anchor tokens in .mtp match the last `cont_rows` tokens in .taps.
    if not np.array_equal(anchors, tokens[-cont_rows:]):
        raise ValueError("alignment mismatch: mtp anchor tokens != taps tokens[-cont:]")
    # 2. Greedy target chain consistency: verified_next[t] == anchor[t+1].
    if not np.array_equal(verified_next[:-1], anchors[1:]):
        raise ValueError("alignment mismatch: mtp verified_next[:-1] != anchor[1:]")
    # 3. Absolute positions advance strictly by +1 and start at stop + question_rows.
    if cont_rows > 1 and not (np.diff(abs_pos) == 1).all():
        raise ValueError("alignment mismatch: mtp abs_positions not contiguous +1")
    expected_p0 = stop + question_rows
    if int(abs_pos[0]) != expected_p0:
        raise ValueError(f"alignment mismatch: mtp pos[0]={int(abs_pos[0])} != {expected_p0}")

    # 4. MTPDepthModel.forward indexing check on input_ids[0:T] (no synthesized states):
    #    h = last_hidden_states[:span]
    #    for d in range(k_depth):
    #      in_toks  = input_ids[d+1 : d+1+span]
    #      tgt_toks = input_ids[d+2 : d+2+span]
    #      tgt_h    = last_hidden_states[d+1 : d+1+span]
    k_depth = min(model_depth, max(1, n_tok - 2))
    span = n_tok - k_depth - 1
    if span <= 0:
        raise ValueError(f"sequence too short for MTPDepthModel depth={model_depth}: n_tok={n_tok}")

    mtp_depth_checked_slots = 0
    for d in range(k_depth):
        in_toks = tokens[d + 1 : d + 1 + span]
        tgt_toks = tokens[d + 2 : d + 2 + span]
        # Positions inside input_ids corresponding to `in_toks`
        idx = np.arange(d + 1, d + 1 + span, dtype=np.int64)
        in_cont = idx >= question_rows
        if np.any(in_cont):
            rel = idx[in_cont] - question_rows
            if not np.array_equal(in_toks[in_cont], anchors[rel]):
                raise ValueError(f"MTPDepthModel d={d}: in_toks != mtp anchors")
            if not np.array_equal(tgt_toks[in_cont], verified_next[rel]):
                raise ValueError(f"MTPDepthModel d={d}: tgt_toks != mtp verified_next")
            if not np.array_equal(stop + idx[in_cont], abs_pos[rel]):
                raise ValueError(f"MTPDepthModel d={d}: absolute position mismatch")
            mtp_depth_checked_slots += int(in_cont.sum())

    # Note: full_continuation has length cont_rows + 1; the final token
    # verified_next[-1] has NO captured tap and is NOT appended to input_ids.
    return {
        "aligned": True,
        "question_rows": int(question_rows),
        "continuation_rows": int(cont_rows),
        "n_tokens": int(n_tok),
        "seq_len_with_last_verified": int(n_tok + 1),
        "stop": int(stop),
        "pos_start": int(stop),
        "pos_end": int(stop + n_tok - 1),
        "first_continuation_pos": int(abs_pos[0]),
        "last_continuation_pos": int(abs_pos[-1]),
        "last_verified_pos": int(abs_pos[-1] + 1),
        "mtp_depth_k": int(k_depth),
        "mtp_depth_span": int(span),
        "mtp_depth_checked_slots": mtp_depth_checked_slots,
        "checks": {
            "anchors_match_taps_tail": True,
            "verified_chain_contiguous": True,
            "abs_positions_contiguous": True,
            "abs_position_start_matches_stop_plus_q": True,
            "mtp_depth_model_alignment_verified": True,
        },
    }


def build_packed_loss_mask(question_rows: int, cont_rows: int, mask_mode: str) -> str:
    """Build canonical TorchSpec RLE ``packed_loss_mask`` (``prompt_len,resp_len``)."""
    if mask_mode == "continuation":
        # Supervise all `cont_rows` continuation tokens (starting at `first`).
        return f"{question_rows},{cont_rows}"
    if mask_mode == "mtp_targets":
        # Supervise only tokens predicted by an actual recorded MTP step
        # (excludes `first` which was emitted by target prefill, not MTP).
        if cont_rows < 2:
            raise ValueError("cont_rows < 2 cannot use mask_mode='mtp_targets'")
        return f"{question_rows + 1},{cont_rows - 1}"
    raise ValueError(f"unknown mask_mode {mask_mode!r}")


def unpack_loss_mask_np(packed: str, seq_len: int) -> np.ndarray:
    """Pure-numpy mirror of TorchSpec's canonical RLE ``unpack_loss_mask``."""
    mask = np.zeros(seq_len, dtype=np.float32)
    parts = [int(x) for x in packed.split(",") if x.strip()]
    pos = 0
    val = 0.0
    for count in parts:
        end = min(seq_len, pos + count)
        if val > 0.5 and end > pos:
            mask[pos:end] = 1.0
        pos = end
        val = 1.0 - val
        if pos >= seq_len:
            break
    return mask


# ---------------------------------------------------------------------------
# Workload clustering, disjoint splitting, and leakage auditing
# ---------------------------------------------------------------------------


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def cluster_records(
    records: Sequence[dict[str, Any]],
    *,
    group_by_workload_label: bool = True,
    cluster_ngram_jaccard: float = 0.5,
    min_prefix_for_link: int = 8,
) -> list[str]:
    """Group samples into disjoint workload/question clusters across all stops & suites."""
    n = len(records)
    if n == 0:
        return []
    uf = _UnionFind(n)

    by_prefix: dict[str, int] = {}
    by_question: dict[str, int] = {}
    by_label: dict[str, int] = {}

    for i, rec in enumerate(records):
        qsha = rec["hashes"]["question_sha256"]
        if qsha in by_question:
            uf.union(i, by_question[qsha])
        else:
            by_question[qsha] = i

        if rec["alignment"]["question_rows"] >= min_prefix_for_link:
            psha = rec["hashes"]["question_prefix_sha256"]
            if psha in by_prefix:
                uf.union(i, by_prefix[psha])
            else:
                by_prefix[psha] = i

        if group_by_workload_label:
            label = rec["workload_label"]
            if label in by_label:
                uf.union(i, by_label[label])
            else:
                by_label[label] = i

    if cluster_ngram_jaccard > 0.0:
        for i in range(n):
            gi = rec_ngrams_i = records[i]["_q_ngrams"]
            if not gi:
                continue
            for j in range(i + 1, n):
                if uf.find(i) == uf.find(j):
                    continue
                if _jaccard(rec_ngrams_i, records[j]["_q_ngrams"]) >= cluster_ngram_jaccard:
                    uf.union(i, j)

    # Canonical stable cluster IDs derived from sorted member workload labels + prefix hash.
    members: dict[int, list[int]] = {}
    for i in range(n):
        members.setdefault(uf.find(i), []).append(i)

    cluster_ids = [""] * n
    for idxs in members.values():
        labels = sorted({records[i]["workload_label"] for i in idxs})
        prefixes = sorted({records[i]["hashes"]["question_prefix_sha256"][:12] for i in idxs})
        digest = hashlib.sha256(
            "|".join(labels + prefixes).encode("utf-8")
        ).hexdigest()[:10]
        cid = f"wl-{sanitize_id(labels[0])}-{digest}"
        for i in idxs:
            cluster_ids[i] = cid
    return cluster_ids


def assign_splits(
    records: Sequence[dict[str, Any]],
    *,
    eval_fraction: float = 0.34,
    seed: int = 0,
    eval_workloads: Sequence[str] | None = None,
    split_map: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Assign ``train``/``eval`` splits strictly by workload cluster (unless overridden)."""
    warnings: list[str] = []
    n = len(records)
    if n == 0:
        return [], warnings

    if split_map is not None:
        splits: list[str] = []
        for rec in records:
            sp = (
                split_map.get(rec["data_id"])
                or split_map.get(rec["stem"])
                or split_map.get(rec["workload_id"])
                or split_map.get(rec["workload_label"])
            )
            if sp not in ("train", "eval"):
                raise ValueError(
                    f"split-map missing valid 'train'/'eval' entry for {rec['data_id']!r}"
                )
            splits.append(sp)
        return splits, warnings

    unique_clusters = sorted({rec["workload_id"] for rec in records})
    if eval_workloads:
        wanted = {w.strip() for w in eval_workloads if w.strip()}
        eval_clusters = {
            rec["workload_id"]
            for rec in records
            if rec["workload_id"] in wanted or rec["workload_label"] in wanted
        }
        splits = ["eval" if rec["workload_id"] in eval_clusters else "train" for rec in records]
        if not any(s == "eval" for s in splits):
            warnings.append("eval_workloads_matched_nothing")
        if not any(s == "train" for s in splits):
            warnings.append("all_clusters_assigned_to_eval")
        return splits, warnings

    if len(unique_clusters) <= 1:
        warnings.append("single_cluster_no_eval")
        return ["train"] * n, warnings

    frac = float(eval_fraction)
    if frac <= 0.0:
        warnings.append("eval_fraction_zero_no_eval")
        return ["train"] * n, warnings
    if frac >= 1.0:
        warnings.append("eval_fraction_one_no_train")
        return ["eval"] * n, warnings

    order = list(unique_clusters)
    random.Random(seed).shuffle(order)
    n_eval = max(1, min(len(unique_clusters) - 1, int(round(len(unique_clusters) * frac))))
    eval_set = set(order[:n_eval])
    return ["eval" if rec["workload_id"] in eval_set else "train" for rec in records], warnings


def audit_leakage(
    records: Sequence[dict[str, Any]],
    splits: Sequence[str],
    *,
    ngram_jaccard_threshold: float = 0.30,
    min_prefix_for_check: int = 8,
) -> dict[str, Any]:
    """Audit cross-split leakage across workload IDs, questions, prefixes, and n-grams."""
    train_idx = [i for i, sp in enumerate(splits) if sp == "train"]
    eval_idx = [i for i, sp in enumerate(splits) if sp == "eval"]

    cluster_overlaps: list[dict[str, Any]] = []
    label_overlaps: list[dict[str, Any]] = []
    question_overlaps: list[dict[str, Any]] = []
    prefix_overlaps: list[dict[str, Any]] = []
    full_seq_overlaps: list[dict[str, Any]] = []
    ngram_overlaps: list[dict[str, Any]] = []
    cont_overlaps: list[dict[str, Any]] = []
    max_q_jaccard = 0.0

    for i in train_idx:
        ri = records[i]
        for j in eval_idx:
            rj = records[j]
            pair_info = {"train": ri["data_id"], "eval": rj["data_id"]}
            if ri["workload_id"] == rj["workload_id"]:
                cluster_overlaps.append({**pair_info, "workload_id": ri["workload_id"]})
            if ri["workload_label"] == rj["workload_label"]:
                label_overlaps.append({**pair_info, "workload_label": ri["workload_label"]})
            if ri["hashes"]["question_sha256"] == rj["hashes"]["question_sha256"]:
                question_overlaps.append(
                    {**pair_info, "question_sha16": ri["hashes"]["question_sha256"][:16]}
                )
            if (
                ri["alignment"]["question_rows"] >= min_prefix_for_check
                and rj["alignment"]["question_rows"] >= min_prefix_for_check
                and ri["hashes"]["question_prefix_sha256"]
                == rj["hashes"]["question_prefix_sha256"]
            ):
                prefix_overlaps.append(
                    {
                        **pair_info,
                        "question_prefix_sha16": ri["hashes"]["question_prefix_sha256"][:16],
                    }
                )
            if ri["hashes"]["full_seq_sha256"] == rj["hashes"]["full_seq_sha256"]:
                full_seq_overlaps.append(
                    {**pair_info, "full_seq_sha16": ri["hashes"]["full_seq_sha256"][:16]}
                )
            if ri["hashes"]["continuation_sha256"] == rj["hashes"]["continuation_sha256"]:
                cont_overlaps.append(
                    {**pair_info, "continuation_sha16": ri["hashes"]["continuation_sha256"][:16]}
                )
            jac = _jaccard(ri["_q_ngrams"], rj["_q_ngrams"])
            if jac > max_q_jaccard:
                max_q_jaccard = jac
            if jac >= ngram_jaccard_threshold:
                ngram_overlaps.append({**pair_info, "jaccard": round(jac, 4)})

    leakage_detected = bool(
        cluster_overlaps
        or label_overlaps
        or question_overlaps
        or prefix_overlaps
        or full_seq_overlaps
        or ngram_overlaps
    )

    return {
        "leakage_detected": leakage_detected,
        "train_samples": len(train_idx),
        "eval_samples": len(eval_idx),
        "train_workloads": sorted({records[i]["workload_id"] for i in train_idx}),
        "eval_workloads": sorted({records[i]["workload_id"] for i in eval_idx}),
        "ngram_jaccard_threshold": float(ngram_jaccard_threshold),
        "max_cross_split_question_jaccard": round(max_q_jaccard, 4),
        "counts": {
            "cluster_overlaps": len(cluster_overlaps),
            "workload_label_overlaps": len(label_overlaps),
            "exact_question_overlaps": len(question_overlaps),
            "question_prefix_overlaps": len(prefix_overlaps),
            "full_seq_overlaps": len(full_seq_overlaps),
            "question_ngram_overlaps": len(ngram_overlaps),
            "continuation_exact_overlaps_info": len(cont_overlaps),
        },
        "examples": {
            "cluster_overlaps": cluster_overlaps[:10],
            "workload_label_overlaps": label_overlaps[:10],
            "exact_question_overlaps": question_overlaps[:10],
            "question_prefix_overlaps": prefix_overlaps[:10],
            "full_seq_overlaps": full_seq_overlaps[:10],
            "question_ngram_overlaps": ngram_overlaps[:10],
            "continuation_exact_overlaps_info": cont_overlaps[:10],
        },
    }


# ---------------------------------------------------------------------------
# Sample loading, conversion, and dataset writers
# ---------------------------------------------------------------------------


def process_pair(
    taps_path: Path,
    *,
    decoder: TekkenDecoder | None,
    dim: int = NANO_DIM,
    n_taps: int = NANO_TAPS_COUNT,
    cont_rows: int = NANO_CONT_ROWS,
    vocab_size: int = NANO_VOCAB,
    max_context: int = NANO_MAX_CONTEXT,
    draft_width: int = NANO_CAPTURED_DRAFT_WIDTH,
    model_depth: int = NANO_MODEL_MTP_DEPTH,
    aux_tap_indices: Sequence[int] = NANO_DEFAULT_AUX_TAP_INDICES,
    last_hidden_tap_index: int = NANO_LAST_HIDDEN_TAP_INDEX,
    mask_mode: str = "continuation",
    english_filter: bool = True,
    min_latin_frac: float = 0.92,
    require_tokenizer: bool = True,
    prefix_tokens: int = 20,
    ngram_n: int = 12,
    explicit_language: str | None = None,
    keep_arrays: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and parse one ``.taps/.mtp`` pair.

    Returns ``(record, None)`` on accept or ``(None, omission_info)`` on omit.
    """
    mtp_path = taps_path.with_suffix(".mtp")
    stem = taps_path.stem

    def omit(category: str, reason: str) -> tuple[None, dict[str, Any]]:
        return None, {
            "stem": stem,
            "source_taps": taps_path.name,
            "category": category,
            "reason": reason,
        }

    try:
        stem_info = parse_capture_stem(stem)
    except ValueError as exc:
        return omit("invalid_name", str(exc))

    if not taps_path.is_file():
        return omit("missing_file", "missing .taps file")
    if not mtp_path.is_file():
        return omit("missing_file", "missing companion .mtp file")

    try:
        tokens, taps, n_chunks = read_taps_file(
            taps_path, dim=dim, n_taps=n_taps, vocab_size=vocab_size
        )
    except Exception as exc:
        return omit("unaligned_or_corrupt", f"taps: {exc}")

    try:
        mtp = read_mtp_file(
            mtp_path,
            expected_rows=cont_rows,
            draft_width=draft_width,
            vocab_size=vocab_size,
            max_context=max_context,
        )
    except Exception as exc:
        return omit("unaligned_or_corrupt", f"mtp: {exc}")

    try:
        alignment = verify_nano_mtp_alignment(
            tokens,
            taps,
            mtp,
            stop=stem_info["stop"],
            cont_rows=cont_rows,
            model_depth=model_depth,
            max_context=max_context,
        )
    except Exception as exc:
        return omit("unaligned", str(exc))

    q_rows = alignment["question_rows"]
    last_verified_tok = int(mtp["verified_next_tokens"][-1])
    full_cont = np.concatenate(
        [tokens[q_rows:], np.asarray([last_verified_tok], dtype=np.int64)]
    )
    question_ids = tokens[:q_rows]

    if english_filter:
        lang = check_sample_language(
            question_ids,
            full_cont,
            decoder,
            explicit_language=explicit_language,
            min_latin_frac=min_latin_frac,
            require_tokenizer=require_tokenizer,
        )
        if not lang["passed"]:
            return omit("non_english", lang["reason"])
    else:
        lang = {
            "passed": True,
            "reason": "english_filter_disabled",
            "tokenizer_used": False,
        }

    # Verify tap indices before extracting.
    for idx in (*aux_tap_indices, last_hidden_tap_index):
        if not (0 <= idx < n_taps):
            return omit("invalid_config", f"tap index {idx} out of [0, {n_taps})")

    packed_mask = build_packed_loss_mask(q_rows, cont_rows, mask_mode)
    unpacked_mask = unpack_loss_mask_np(packed_mask, int(tokens.shape[0]))
    if float(unpacked_mask.sum()) <= 0.0:
        return omit("unaligned", "empty supervised loss mask")

    acc = compute_acceptance_labels(mtp["draft_tokens"], full_cont)

    full_seq = np.concatenate([tokens, np.asarray([last_verified_tok], dtype=np.int64)])
    p_len = min(q_rows, prefix_tokens)
    hashes = {
        "taps_sha256": sha256_file(taps_path),
        "mtp_sha256": sha256_file(mtp_path),
        "question_sha256": sha256_int64(question_ids),
        "question_prefix_sha256": sha256_int64(question_ids[:p_len]),
        "question_prefix_len": int(p_len),
        "continuation_sha256": sha256_int64(full_cont),
        "full_seq_sha256": sha256_int64(full_seq),
    }
    input_digest = hashlib.sha256(
        json.dumps([packed_mask, hashes["question_sha256"], hashes["continuation_sha256"]]).encode(
            "utf-8"
        )
        + tokens.astype("<i8").tobytes()
    ).hexdigest()[:32]

    aux_layer_ids = [
        NANO_TAP_LAYER_IDS[i] if i < len(NANO_TAP_LAYER_IDS) else i for i in aux_tap_indices
    ]
    last_layer_id = (
        NANO_TAP_LAYER_IDS[last_hidden_tap_index]
        if last_hidden_tap_index < len(NANO_TAP_LAYER_IDS)
        else last_hidden_tap_index
    )

    rec: dict[str, Any] = {
        "data_id": sanitize_id(stem),
        "stem": stem,
        "source_taps": taps_path.name,
        "source_mtp": mtp_path.name,
        "stop": stem_info["stop"],
        "suite": stem_info["suite"],
        "workload_label": stem_info["workload_label"],
        "workload_id": "",  # populated by cluster_records
        "n_chunks": n_chunks,
        "aux_tap_indices": list(aux_tap_indices),
        "aux_layer_ids": aux_layer_ids,
        "last_hidden_tap_index": int(last_hidden_tap_index),
        "last_hidden_layer_id": int(last_layer_id),
        "last_hidden_states_prenorm": last_hidden_tap_index != 5,
        "mask_mode": mask_mode,
        "packed_loss_mask": packed_mask,
        "supervised_tokens": int(unpacked_mask.sum()),
        "last_verified_token": last_verified_tok,
        "has_last_verified_tap": False,
        "has_target_logits": False,
        "alignment": alignment,
        "language_check": lang,
        "hashes": hashes,
        "input_digest": input_digest,
        "mtp_summary": {
            "rows": int(cont_rows),
            "captured_draft_width": int(draft_width),
            "model_mtp_depth": int(model_depth),
            "by_depth_k7": acc["by_depth_k7"],
            "by_depth_k3": acc["by_depth_k3"],
            "baseline_mean_accept_k7": round(acc["baseline_mean_accept_k7"], 6),
            "baseline_mean_accept_k3": round(acc["baseline_mean_accept_k3"], 6),
        },
        "_q_ngrams": question_ngram_hashes(question_ids, n=ngram_n),
    }

    if keep_arrays:
        # hidden_states: [T, len(aux_tap_indices) * dim] (never synthesizes missing states)
        aux_arr = np.transpose(taps[list(aux_tap_indices)], (1, 0, 2)).reshape(
            int(tokens.shape[0]), len(aux_tap_indices) * dim
        )
        last_arr = taps[last_hidden_tap_index]
        rec["_tensors"] = {
            "input_ids": np.ascontiguousarray(tokens, dtype=np.int64),
            "hidden_states": np.ascontiguousarray(aux_arr, dtype=np.float32),
            "last_hidden_states": np.ascontiguousarray(last_arr, dtype=np.float32),
            "loss_mask": np.ascontiguousarray(unpacked_mask, dtype=np.float32),
        }
        rec["_mtp_full"] = {
            "abs_positions": [int(v) for v in mtp["abs_positions"]],
            "anchor_tokens": [int(v) for v in mtp["anchor_tokens"]],
            "draft_tokens": [[int(v) for v in row] for row in mtp["draft_tokens"]],
            "draft_margins": [[float(v) for v in row] for row in mtp["draft_margins"]],
            "draft_ms": [[float(v) for v in row] for row in mtp["draft_ms"]],
            "verified_next_tokens": [int(v) for v in mtp["verified_next_tokens"]],
            "accepted_len_k7": [int(v) for v in acc["accepted_len_k7"]],
            "accepted_len_k3": [int(v) for v in acc["accepted_len_k3"]],
            "accept_flags_k7": [[int(v) for v in row] for row in acc["accept_flags_k7"]],
            "token_match_flags_k7": [
                [int(v) for v in row] for row in acc["token_match_flags_k7"]
            ],
            "valid_target_mask_k7": [
                [int(v) for v in row] for row in acc["valid_target_mask_k7"]
            ],
            "by_depth_k7": acc["by_depth_k7"],
            "by_depth_k3": acc["by_depth_k3"],
            "baseline_mean_accept_k7": acc["baseline_mean_accept_k7"],
            "baseline_mean_accept_k3": acc["baseline_mean_accept_k3"],
        }

    return rec, None


def _sample_metadata(rec: dict[str, Any], storage_dtype: str, split: str) -> dict[str, Any]:
    meta = {
        "language": "en",
        "source": "m5n-fast-bench",
        "capture_format": "taps_mtp",
        "split": split,
        "source_taps": rec["source_taps"],
        "source_mtp": rec["source_mtp"],
        "stop": rec["stop"],
        "suite": rec["suite"],
        "workload_label": rec["workload_label"],
        "workload_id": rec["workload_id"],
        "n_chunks": rec["n_chunks"],
        "aux_tap_indices": rec["aux_tap_indices"],
        "aux_layer_ids": rec["aux_layer_ids"],
        "last_hidden_tap_index": rec["last_hidden_tap_index"],
        "last_hidden_layer_id": rec["last_hidden_layer_id"],
        "last_hidden_states_prenorm": rec["last_hidden_states_prenorm"],
        "mask_mode": rec["mask_mode"],
        "supervised_tokens": rec["supervised_tokens"],
        "storage_dtype": storage_dtype,
        "last_verified_token": rec["last_verified_token"],
        "has_last_verified_tap": False,
        "has_target_logits": False,
        "alignment": rec["alignment"],
        "language_check": rec["language_check"],
        "hashes": rec["hashes"],
        "mtp": rec["_mtp_full"],
    }
    return meta


def _write_offline_pt_dataset(
    out_dir: Path,
    records: Sequence[dict[str, Any]],
    splits: Sequence[str],
    *,
    target_model_path: str,
    storage_dtype: str,
    overwrite: bool,
) -> dict[str, Any]:
    """Write a TorchSpec ``OfflineDataset`` (schema version 1, ``pt`` backend) on CPU."""
    import torch

    torch.set_num_threads(1)
    if hasattr(torch, "cuda") and torch.cuda.is_initialized():
        raise RuntimeError("GPU runtime unexpectedly initialized during CPU-only export")

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if storage_dtype not in dtype_map:
        raise ValueError(f"unsupported storage_dtype {storage_dtype!r}")
    tdtype = dtype_map[storage_dtype]

    if overwrite and out_dir.exists():
        # Remove only prior dataset files inside explicitly authorized destination.
        samples_dir = out_dir / "samples"
        if samples_dir.is_dir():
            for child in samples_dir.iterdir():
                if child.is_file() or child.is_symlink():
                    child.unlink()
        for name in ("dataset.json", "manifest.jsonl", "conversion_report.json"):
            p = out_dir / name
            if p.is_file() or p.is_symlink():
                p.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    aux_layer_ids = records[0]["aux_layer_ids"]
    prenorm = bool(records[0]["last_hidden_states_prenorm"])
    dataset_meta = {
        "version": 1,
        "last_hidden_states_prenorm": prenorm,
        "capture": {
            "target_model_path": str(target_model_path),
            "aux_hidden_states_layers": list(aux_layer_ids),
            "store_last_hidden_states": True,
            "engine": {
                "type": "vegajet",
                "layer_limit": None,
                "extra_args": {},
            },
        },
        "id": uuid.uuid4().hex,
        "source_format": "m5n_taps_mtp",
        "language": "en",
        "synthesized_states": False,
        "synthesized_logits": False,
    }

    manifest_rows: list[dict[str, Any]] = []
    for rec, split in zip(records, splits):
        data_id = rec["data_id"]
        rel = Path("samples") / f"{hashlib.sha1(data_id.encode('utf-8')).hexdigest()}.pt"
        dst = out_dir / rel
        tensors = rec["_tensors"]
        record_obj = {
            "input_ids": torch.from_numpy(tensors["input_ids"]).to(torch.int64).contiguous(),
            "hidden_states": torch.from_numpy(tensors["hidden_states"]).to(tdtype).contiguous(),
            "last_hidden_states": torch.from_numpy(tensors["last_hidden_states"])
            .to(tdtype)
            .contiguous(),
            "data_id": data_id,
            "packed_loss_mask": rec["packed_loss_mask"],
            "metadata": _sample_metadata(rec, storage_dtype, split),
        }
        fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.")
        os.close(fd)
        try:
            torch.save(record_obj, tmp_name)
            os.replace(tmp_name, dst)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        manifest_rows.append(
            {
                "split": split,
                "data_id": data_id,
                "file": rel.as_posix(),
                "seq_len": int(tensors["input_ids"].size),
                "input_digest": rec["input_digest"],
            }
        )

    (out_dir / "dataset.json").write_text(json.dumps(dataset_meta, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as mf:
        for row in manifest_rows:
            mf.write(json.dumps(row) + "\n")

    return {
        "backend": "offline-pt",
        "written_samples": len(manifest_rows),
        "storage_dtype": storage_dtype,
        "torch_cuda_initialized": bool(hasattr(torch, "cuda") and torch.cuda.is_initialized()),
    }


def _write_npz_dataset(
    out_dir: Path,
    records: Sequence[dict[str, Any]],
    splits: Sequence[str],
    *,
    target_model_path: str,
    storage_dtype: str,
    overwrite: bool,
) -> dict[str, Any]:
    """Write a pure-numpy ``.npz`` offline dataset (zero ``torch`` import)."""
    dtype_map = {
        "float32": np.float32,
        "float16": np.float16,
    }
    if storage_dtype not in dtype_map:
        raise ValueError(
            f"npz backend supports float32/float16 only, got {storage_dtype!r}"
        )
    ndtype = dtype_map[storage_dtype]

    if overwrite and out_dir.exists():
        samples_dir = out_dir / "samples"
        if samples_dir.is_dir():
            for child in samples_dir.iterdir():
                if child.is_file() or child.is_symlink():
                    child.unlink()
        for name in ("dataset.json", "manifest.jsonl", "conversion_report.json"):
            p = out_dir / name
            if p.is_file() or p.is_symlink():
                p.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    dataset_meta = {
        "version": 1,
        "storage": "npz",
        "last_hidden_states_prenorm": bool(records[0]["last_hidden_states_prenorm"]),
        "capture": {
            "target_model_path": str(target_model_path),
            "aux_hidden_states_layers": list(records[0]["aux_layer_ids"]),
            "store_last_hidden_states": True,
            "engine": {
                "type": "vegajet",
                "layer_limit": None,
                "extra_args": {},
            },
        },
        "id": uuid.uuid4().hex,
        "source_format": "m5n_taps_mtp",
        "language": "en",
        "synthesized_states": False,
        "synthesized_logits": False,
    }

    manifest_rows: list[dict[str, Any]] = []
    for rec, split in zip(records, splits):
        data_id = rec["data_id"]
        rel = Path("samples") / f"{hashlib.sha1(data_id.encode('utf-8')).hexdigest()}.npz"
        dst = out_dir / rel
        tensors = rec["_tensors"]
        mtp_full = rec["_mtp_full"]
        meta_json = json.dumps(_sample_metadata(rec, storage_dtype, split))
        fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".npz")
        os.close(fd)
        try:
            np.savez(
                tmp_name,
                input_ids=tensors["input_ids"].astype(np.int64, copy=False),
                hidden_states=tensors["hidden_states"].astype(ndtype, copy=False),
                last_hidden_states=tensors["last_hidden_states"].astype(ndtype, copy=False),
                loss_mask=tensors["loss_mask"].astype(np.float32, copy=False),
                mtp_abs_positions=np.asarray(mtp_full["abs_positions"], dtype=np.int64),
                mtp_anchor_tokens=np.asarray(mtp_full["anchor_tokens"], dtype=np.int64),
                mtp_draft_tokens=np.asarray(mtp_full["draft_tokens"], dtype=np.int64),
                mtp_draft_margins=np.asarray(mtp_full["draft_margins"], dtype=np.float64),
                mtp_draft_ms=np.asarray(mtp_full["draft_ms"], dtype=np.float64),
                mtp_verified_next_tokens=np.asarray(
                    mtp_full["verified_next_tokens"], dtype=np.int64
                ),
                mtp_accepted_len_k7=np.asarray(mtp_full["accepted_len_k7"], dtype=np.int64),
                mtp_accepted_len_k3=np.asarray(mtp_full["accepted_len_k3"], dtype=np.int64),
                mtp_accept_flags_k7=np.asarray(mtp_full["accept_flags_k7"], dtype=np.int8),
                mtp_token_match_flags_k7=np.asarray(
                    mtp_full["token_match_flags_k7"], dtype=np.int8
                ),
                mtp_valid_target_mask_k7=np.asarray(
                    mtp_full["valid_target_mask_k7"], dtype=np.int8
                ),
                metadata_json=np.asarray(meta_json),
            )
            os.replace(tmp_name, dst)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        manifest_rows.append(
            {
                "split": split,
                "data_id": data_id,
                "file": rel.as_posix(),
                "seq_len": int(tensors["input_ids"].size),
                "input_digest": rec["input_digest"],
                "packed_loss_mask": rec["packed_loss_mask"],
            }
        )

    (out_dir / "dataset.json").write_text(json.dumps(dataset_meta, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as mf:
        for row in manifest_rows:
            mf.write(json.dumps(row) + "\n")

    return {
        "backend": "npz",
        "written_samples": len(manifest_rows),
        "storage_dtype": storage_dtype,
        "torch_imported": "torch" in sys.modules,
    }


def _strip_private(rec: dict[str, Any], split: str) -> dict[str, Any]:
    return {
        "data_id": rec["data_id"],
        "split": split,
        "source_taps": rec["source_taps"],
        "source_mtp": rec["source_mtp"],
        "stop": rec["stop"],
        "suite": rec["suite"],
        "workload_label": rec["workload_label"],
        "workload_id": rec["workload_id"],
        "n_tokens": rec["alignment"]["n_tokens"],
        "question_rows": rec["alignment"]["question_rows"],
        "continuation_rows": rec["alignment"]["continuation_rows"],
        "supervised_tokens": rec["supervised_tokens"],
        "packed_loss_mask": rec["packed_loss_mask"],
        "mask_mode": rec["mask_mode"],
        "aux_layer_ids": rec["aux_layer_ids"],
        "last_hidden_layer_id": rec["last_hidden_layer_id"],
        "last_hidden_states_prenorm": rec["last_hidden_states_prenorm"],
        "has_last_verified_tap": False,
        "has_target_logits": False,
        "alignment_ok": rec["alignment"]["aligned"],
        "mtp_depth_checked_slots": rec["alignment"]["mtp_depth_checked_slots"],
        "language_check": rec["language_check"],
        "hashes": rec["hashes"],
        "mtp_summary": rec["mtp_summary"],
    }


def _parse_int_list(raw: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("integer list must not be empty")
    if len(set(vals)) != len(vals):
        raise ValueError(f"duplicate values in list: {vals}")
    return tuple(vals)


def collect_taps_inputs(inputs: Sequence[Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for p in inputs:
        if p.is_dir():
            for child in sorted(p.glob("*.taps")):
                rp = child.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(child)
        elif p.is_file():
            if p.suffix == ".mtp":
                candidate = p.with_suffix(".taps")
            else:
                candidate = p
            rp = candidate.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(candidate)
        else:
            found.append(p)
    return found


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Offline CPU converter from Mistral 5 Nano .taps/.mtp captures to "
            "TorchSpec OfflineDataset (or pure-numpy .npz). Never prints private "
            "tokens or text. Always requires an explicit --out destination."
        )
    )
    ap.add_argument(
        "--input",
        nargs="+",
        type=Path,
        required=True,
        help="One or more .taps files or directories containing .taps/.mtp pairs.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Explicit output directory (required unless --dry-run is specified).",
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional explicit JSON report path (for --dry-run or separate log).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate alignment, English filter, clustering, and leakage without writing a dataset.",
    )
    ap.add_argument(
        "--backend",
        choices=("offline-pt", "npz"),
        default="offline-pt",
        help="Dataset writer backend: offline-pt (TorchSpec v1 pt) or npz (pure numpy, no torch).",
    )
    ap.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="bfloat16",
        help="Storage dtype for hidden_states and last_hidden_states (npz supports float32/float16).",
    )
    ap.add_argument(
        "--aux-tap-indices",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated .taps indices for hidden_states (default: 0,1,2,3,4 = blocks 3,12,21,22,32).",
    )
    ap.add_argument(
        "--last-hidden-tap-index",
        type=int,
        default=NANO_LAST_HIDDEN_TAP_INDEX,
        help="Tap index for last_hidden_states (default: 5 = post-norm blk.40 head_in).",
    )
    ap.add_argument(
        "--mask-mode",
        choices=("continuation", "mtp_targets"),
        default="continuation",
        help="Loss mask mode: continuation ([0]*Q + [1]*255) or mtp_targets ([0]*(Q+1) + [1]*254).",
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER,
        help="Path to tekken.json for privacy-safe English filtering.",
    )
    ap.add_argument(
        "--english-filter",
        choices=("on", "off"),
        default="on",
        help="Filter out non-English captures (default: on).",
    )
    ap.add_argument(
        "--min-latin-frac",
        type=float,
        default=0.92,
        help="Minimum Latin letter fraction for English filter (default: 0.92).",
    )
    ap.add_argument(
        "--allow-no-tokenizer",
        action="store_true",
        help="Allow running with --english-filter on if tokenizer file is absent (marks unchecked).",
    )
    ap.add_argument(
        "--target-model-path",
        type=str,
        default=DEFAULT_TARGET_MODEL_PATH,
        help="Recorded in dataset.json capture metadata (read-only string, never loaded).",
    )
    ap.add_argument("--dim", type=int, default=NANO_DIM, help=argparse.SUPPRESS)
    ap.add_argument("--n-taps", type=int, default=NANO_TAPS_COUNT, help=argparse.SUPPRESS)
    ap.add_argument("--cont-rows", type=int, default=NANO_CONT_ROWS, help=argparse.SUPPRESS)
    ap.add_argument("--vocab-size", type=int, default=NANO_VOCAB, help=argparse.SUPPRESS)
    ap.add_argument("--max-context", type=int, default=NANO_MAX_CONTEXT, help=argparse.SUPPRESS)
    ap.add_argument(
        "--eval-fraction",
        type=float,
        default=0.34,
        help="Fraction of workload clusters assigned to eval split (default: 0.34).",
    )
    ap.add_argument(
        "--eval-workloads",
        type=str,
        default=None,
        help="Comma-separated workload labels or cluster IDs to place in eval.",
    )
    ap.add_argument(
        "--split-map",
        type=Path,
        default=None,
        help="Optional explicit JSON mapping data_id/stem/workload -> train|eval (still leakage-checked).",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix-tokens", type=int, default=20)
    ap.add_argument("--ngram-n", type=int, default=12)
    ap.add_argument("--cluster-ngram-jaccard", type=float, default=0.50)
    ap.add_argument("--leakage-ngram-jaccard", type=float, default=0.30)
    ap.add_argument("--no-group-by-workload-label", action="store_true")
    ap.add_argument(
        "--fail-on-leakage",
        action="store_true",
        help="Return non-zero and skip writing dataset if cross-split leakage is detected.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing prior dataset files in an existing explicit --out directory.",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on accepted samples to process (for small smoke checks).",
    )
    return ap


def run_cli(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if not args.dry_run and args.out is None:
        ap.error("--out is required unless --dry-run is specified (no default output path)")

    if args.out is not None and not args.dry_run:
        check_destination_safe(args.out, overwrite=args.overwrite)
    if args.report is not None:
        rep_resolved = args.report.expanduser().resolve()
        for root in FORBIDDEN_WRITE_ROOTS:
            fr = root.resolve()
            if rep_resolved == fr or fr in rep_resolved.parents:
                raise ValueError(f"refusing to write report inside protected path: {rep_resolved}")

    aux_tap_indices = _parse_int_list(args.aux_tap_indices)
    taps_paths = collect_taps_inputs(args.input)
    if not taps_paths:
        raise ValueError("no .taps inputs found")

    english_filter = args.english_filter == "on"
    decoder: TekkenDecoder | None = None
    if english_filter:
        if args.tokenizer and args.tokenizer.is_file():
            decoder = TekkenDecoder(args.tokenizer)
        elif not args.allow_no_tokenizer:
            raise FileNotFoundError(
                f"tokenizer not found for English filter: {args.tokenizer} "
                "(pass --tokenizer PATH, --allow-no-tokenizer, or --english-filter off)"
            )

    split_map: dict[str, str] | None = None
    if args.split_map is not None:
        split_map = json.loads(args.split_map.read_text(encoding="utf-8"))

    eval_workloads = (
        [x.strip() for x in args.eval_workloads.split(",") if x.strip()]
        if args.eval_workloads
        else None
    )

    accepted: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    seen_data_ids: set[str] = set()
    keep_arrays = not args.dry_run

    for tp in taps_paths:
        if args.max_samples is not None and len(accepted) >= args.max_samples:
            break
        rec, om = process_pair(
            tp,
            decoder=decoder,
            dim=args.dim,
            n_taps=args.n_taps,
            cont_rows=args.cont_rows,
            vocab_size=args.vocab_size,
            max_context=args.max_context,
            aux_tap_indices=aux_tap_indices,
            last_hidden_tap_index=args.last_hidden_tap_index,
            mask_mode=args.mask_mode,
            english_filter=english_filter,
            min_latin_frac=args.min_latin_frac,
            require_tokenizer=not args.allow_no_tokenizer,
            prefix_tokens=args.prefix_tokens,
            ngram_n=args.ngram_n,
            keep_arrays=keep_arrays,
        )
        if om is not None:
            omitted.append(om)
            continue
        assert rec is not None
        if rec["data_id"] in seen_data_ids:
            omitted.append(
                {
                    "stem": rec["stem"],
                    "source_taps": rec["source_taps"],
                    "category": "duplicate_id",
                    "reason": "duplicate sanitized data_id",
                }
            )
            continue
        seen_data_ids.add(rec["data_id"])
        accepted.append(rec)

    cluster_ids = cluster_records(
        accepted,
        group_by_workload_label=not args.no_group_by_workload_label,
        cluster_ngram_jaccard=args.cluster_ngram_jaccard,
    )
    for rec, cid in zip(accepted, cluster_ids):
        rec["workload_id"] = cid

    splits, split_warnings = assign_splits(
        accepted,
        eval_fraction=args.eval_fraction,
        seed=args.seed,
        eval_workloads=eval_workloads,
        split_map=split_map,
    )
    leakage = audit_leakage(
        accepted,
        splits,
        ngram_jaccard_threshold=args.leakage_ngram_jaccard,
    )

    # Identify exact duplicate sequences across all accepted samples (informational).
    full_sha_groups: dict[str, list[str]] = {}
    for rec in accepted:
        full_sha_groups.setdefault(rec["hashes"]["full_seq_sha256"][:16], []).append(
            rec["data_id"]
        )
    duplicate_full_seqs = {k: v for k, v in full_sha_groups.items() if len(v) > 1}

    write_info: dict[str, Any] = {"backend": "dry-run", "written_samples": 0}
    exit_code = 0
    if leakage["leakage_detected"] and args.fail_on_leakage:
        exit_code = 2
    elif not args.dry_run and accepted:
        assert args.out is not None
        if args.backend == "offline-pt":
            write_info = _write_offline_pt_dataset(
                args.out,
                accepted,
                splits,
                target_model_path=args.target_model_path,
                storage_dtype=args.dtype,
                overwrite=args.overwrite,
            )
        else:
            write_info = _write_npz_dataset(
                args.out,
                accepted,
                splits,
                target_model_path=args.target_model_path,
                storage_dtype=args.dtype,
                overwrite=args.overwrite,
            )
    elif not args.dry_run and not accepted:
        exit_code = 1

    omitted_by_cat: dict[str, int] = {}
    for item in omitted:
        omitted_by_cat[item["category"]] = omitted_by_cat.get(item["category"], 0) + 1

    report = {
        "schema": "nano-spec-export/v1",
        "dry_run": bool(args.dry_run),
        "target_model_path": str(args.target_model_path),
        "privacy": "no_private_tokens_or_text_emitted",
        "synthesized_states": False,
        "synthesized_logits": False,
        "config": {
            "backend": args.backend,
            "dtype": args.dtype,
            "aux_tap_indices": list(aux_tap_indices),
            "last_hidden_tap_index": int(args.last_hidden_tap_index),
            "mask_mode": args.mask_mode,
            "english_filter": english_filter,
            "min_latin_frac": float(args.min_latin_frac),
            "eval_fraction": float(args.eval_fraction),
            "seed": int(args.seed),
            "group_by_workload_label": not args.no_group_by_workload_label,
            "cluster_ngram_jaccard": float(args.cluster_ngram_jaccard),
            "leakage_ngram_jaccard": float(args.leakage_ngram_jaccard),
        },
        "summary": {
            "inputs_scanned": len(taps_paths),
            "accepted": len(accepted),
            "omitted": len(omitted),
            "omitted_by_category": omitted_by_cat,
            "unique_workloads": len(set(cluster_ids)),
            "unique_stops": sorted({rec["stop"] for rec in accepted}),
            "unique_suites": sorted({rec["suite"] for rec in accepted}),
            "train_samples": sum(1 for sp in splits if sp == "train"),
            "eval_samples": sum(1 for sp in splits if sp == "eval"),
            "split_warnings": split_warnings,
            "duplicate_full_seq_groups": duplicate_full_seqs,
            "leakage_detected": leakage["leakage_detected"],
            "torch_imported": "torch" in sys.modules,
        },
        "write": write_info,
        "leakage": leakage,
        "samples": [_strip_private(rec, sp) for rec, sp in zip(accepted, splits)],
        "omitted": omitted,
    }

    report_text = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        args.report.expanduser().parent.mkdir(parents=True, exist_ok=True)
        args.report.expanduser().write_text(report_text, encoding="utf-8")
    elif not args.dry_run and args.out is not None and exit_code == 0 and accepted:
        (args.out / "conversion_report.json").write_text(report_text, encoding="utf-8")

    s = report["summary"]
    print(
        f"NANO_SPEC_EXPORT mode={'dry-run' if args.dry_run else args.backend} "
        f"accepted={s['accepted']} omitted={s['omitted']} "
        f"workloads={s['unique_workloads']} train={s['train_samples']} eval={s['eval_samples']} "
        f"leakage={s['leakage_detected']} written={write_info['written_samples']} "
        f"torch_imported={s['torch_imported']} rc={exit_code}"
    )
    if split_warnings:
        print(f"WARNINGS {','.join(split_warnings)}")
    if leakage["leakage_detected"]:
        print(f"LEAKAGE_COUNTS {json.dumps(leakage['counts'], sort_keys=True)}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_cli())
