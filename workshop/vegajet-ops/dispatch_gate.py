#!/usr/bin/env python3
"""dispatch_gate.py: per-(shape, M) kernel auto-dispatch plus quality-gated parity.

Two independent pieces used by the fast loop:

1. build_dispatch_table(measurements) groups benchmark rows (shape_key, M, kernel_name, us)
   and picks the fastest kernel independently for every (shape_key, M) bucket, so e.g.
   Split-K on small-N and Wave-Split-M on large-N can both win their regimes instead of one
   kernel having to beat all 40 shape-width cases. Exportable to JSON and a C++ constexpr header.

2. check_quality_parity(base_tokens, cand_tokens, ...) verifies semantic parity with
   token-ID match >= 630/640, KL < 0.002 (when logits are provided), and 3/3 recall,
   instead of brittle bit-exact / 0-ULP FP32 sum-order equality.

CLI:
  python3 dispatch_gate.py --measurements rows.json --json-out table.json --header-out table.hpp
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Per-(shape, M) dispatch table
# ---------------------------------------------------------------------------
class _MKeyDict(dict):
    """Bucket dict that accepts both int and string M keys (JSON uses strings)."""

    @staticmethod
    def _k(key):
        if isinstance(key, str) and key.isdigit():
            return int(key)
        return key

    def __getitem__(self, key):
        return super().__getitem__(self._k(key))

    def get(self, key, default=None):
        return super().get(self._k(key), default)

    def __contains__(self, key):
        return super().__contains__(self._k(key))


class DispatchTable(dict):
    """Dict result of build_dispatch_table; also supports table[(shape_key, M)] -> kernel."""

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            entry = self.entry(key[0], key[1])
            if entry is None:
                raise KeyError(key)
            return entry["kernel"]
        return super().__getitem__(key)

    def get(self, key, default=None):
        if isinstance(key, tuple) and len(key) == 2:
            entry = self.entry(key[0], key[1])
            return entry["kernel"] if entry is not None else default
        return super().get(key, default)

    def __contains__(self, key):
        if isinstance(key, tuple) and len(key) == 2:
            return self.entry(key[0], key[1]) is not None
        return super().__contains__(key)

    def entry(self, shape_key, M):
        buckets = super().get("buckets", {})
        shape_bucket = buckets.get(str(shape_key))
        if shape_bucket is None:
            return None
        try:
            mkey = int(M)
        except (TypeError, ValueError):
            mkey = M
        return shape_bucket.get(mkey)

    def select(self, shape_key, M):
        e = self.entry(shape_key, M)
        return e["kernel"] if e else None


def _coerce_rows(measurements):
    if isinstance(measurements, (str, os.PathLike)):
        p = Path(measurements)
        text = p.read_text(errors="replace")
        if p.suffix.lower() == ".json":
            data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("measurements", data.get("rows", []))
            measurements = data
        else:
            rows = []
            for line in text.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "," in line:
                    parts = next(csv.reader([line]))
                else:
                    parts = line.split()
                if parts and parts[0].lower() in ("shape", "shape_key"):
                    continue
                if len(parts) >= 4:
                    rows.append(parts[:4])
            measurements = rows
    rows = []
    for i, r in enumerate(measurements):
        if isinstance(r, dict):
            shape = r.get("shape_key", r.get("shape", r.get("bucket")))
            M = r.get("M", r.get("m", r.get("N", r.get("n"))))
            kernel = r.get("kernel", r.get("kernel_name", r.get("name")))
            us = r.get("us", r.get("time_us", r.get("latency_us", r.get("ms"))))
            if us is not None and "us" not in r and "time_us" not in r and "latency_us" not in r and "ms" in r:
                us = float(us) * 1000.0
        else:
            if len(r) < 4:
                raise ValueError(f"measurement row {i} needs (shape_key, M, kernel_name, us)")
            shape, M, kernel, us = r[0], r[1], r[2], r[3]
        if shape is None or kernel is None or us is None:
            raise ValueError(f"measurement row {i} is missing shape/M/kernel/us")
        try:
            m_int = int(M)
        except (TypeError, ValueError):
            m_int = M
        try:
            us_f = float(us)
        except (TypeError, ValueError) as e:
            raise ValueError(f"measurement row {i} has bad us={us!r}") from e
        if not math.isfinite(us_f) or us_f < 0:
            raise ValueError(f"measurement row {i} has invalid us={us_f!r}")
        rows.append((str(shape), m_int, str(kernel), us_f))
    return rows


def build_dispatch_table(measurements) -> DispatchTable:
    """Pick the fastest kernel for every (shape_key, M) bucket.

    measurements: iterable of (shape_key, M, kernel_name, us) tuples/lists/dicts or a
    path to a JSON/CSV/whitespace file. Repeated rows for the same kernel in a bucket
    are aggregated by their best (minimum) latency.
    Returns DispatchTable: {'version', 'buckets', 'entries', 'lookup', 'shapes', 'kernels'}.
    """
    rows = _coerce_rows(measurements)
    # Aggregate best latency per (shape, M, kernel).
    agg = {}
    for shape, M, kernel, us in rows:
        key = (shape, M, kernel)
        if key not in agg:
            agg[key] = {"us": us, "samples": 1}
        else:
            agg[key]["us"] = min(agg[key]["us"], us)
            agg[key]["samples"] += 1

    by_bucket = {}
    for (shape, M, kernel), rec in agg.items():
        by_bucket.setdefault((shape, M), []).append({
            "kernel": kernel,
            "us": rec["us"],
            "samples": rec["samples"],
        })

    buckets = {}
    entries = []
    lookup = {}
    for (shape, M) in sorted(by_bucket, key=lambda k: (str(k[0]), str(k[1]))):
        candidates = sorted(by_bucket[(shape, M)], key=lambda x: (x["us"], x["kernel"]))
        best = candidates[0]
        runner_up = candidates[1] if len(candidates) > 1 else None
        speedup = None
        if runner_up and best["us"] > 0:
            speedup = runner_up["us"] / best["us"]
        entry = {
            "shape_key": shape,
            "M": M,
            "kernel": best["kernel"],
            "us": best["us"],
            "runner_up": runner_up["kernel"] if runner_up else None,
            "runner_up_us": runner_up["us"] if runner_up else None,
            "speedup_vs_runner_up": speedup,
            "candidates": candidates,
        }
        buckets.setdefault(shape, _MKeyDict())[M] = entry
        entries.append(entry)
        lookup[f"{shape}:{M}"] = best["kernel"]

    table = DispatchTable()
    table.update({
        "version": 1,
        "buckets": {k: _MKeyDict(v) for k, v in sorted(buckets.items())},
        "entries": entries,
        "lookup": lookup,
        "shapes": sorted({e["shape_key"] for e in entries}),
        "kernels": sorted({e["kernel"] for e in entries}),
        "measurement_count": len(rows),
    })
    return table


def export_json(table, path=None):
    """Serialize the dispatch table to JSON; optionally write to path. Returns the JSON text."""
    text = json.dumps(table, indent=2, sort_keys=True)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text + "\n")
    return text


def _cpp_escape(s: str) -> str:
    return (str(s).replace("\\", "\\\\").replace('"', '\\"')
            .replace("\n", "\\n").replace("\r", "\\r"))


def export_cpp_header(table, path=None, table_name="kVjDispatchTable",
                      lookup_name="vj_dispatch_lookup") -> str:
    """Render a C++ constexpr lookup header (and optionally write it). Returns the header text."""
    entries = list(table.get("entries", []))
    if not entries and "buckets" in table:
        entries = [e for shape in sorted(table["buckets"])
                   for e in table["buckets"][shape].values()]
    entries.sort(key=lambda e: (str(e["shape_key"]), int(e["M"])))
    count = len(entries)
    cap = count if count else 1
    rows = []
    for e in entries:
        rows.append(
            f'    {{"{_cpp_escape(e["shape_key"])}", {int(e["M"])}, '
            f'"{_cpp_escape(e["kernel"])}"}},'
        )
    if not rows:
        rows = ['    {"", -1, ""},  // empty table sentinel (size constant is 0)']
    arr_rows = "\n".join(rows)
    text = f"""// Generated by dispatch_gate.py -- do not edit by hand.
#pragma once

#include <cstddef>

struct VjDispatchEntry {{
    const char* shape_key;
    int M;
    const char* kernel;
}};

inline constexpr VjDispatchEntry {table_name}[{cap}] = {{
{arr_rows}
}};
inline constexpr std::size_t {table_name}Size = {count};

inline constexpr bool vj_dispatch_streq(const char* a, const char* b) {{
    while (*a && *b) {{
        if (*a++ != *b++) return false;
    }}
    return *a == *b;
}}

inline constexpr const char* {lookup_name}(const char* shape_key, int M) {{
    for (std::size_t i = 0; i < {table_name}Size; ++i) {{
        if ({table_name}[i].M == M &&
            vj_dispatch_streq({table_name}[i].shape_key, shape_key)) {{
            return {table_name}[i].kernel;
        }}
    }}
    return nullptr;
}}
"""
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text)
    return text


# Friendly aliases for callers that prefer write_* / to_* names.
def write_json(table, path):
    return export_json(table, path)


def write_cpp_header(table, path, **kwargs):
    return export_cpp_header(table, path, **kwargs)


def to_cpp_header(table, **kwargs):
    return export_cpp_header(table, None, **kwargs)


# ---------------------------------------------------------------------------
# Quality-gated parity verifier
# ---------------------------------------------------------------------------
class QualityResult(dict):
    """Dict result with truthiness == result['ok'] and attribute access."""

    def __bool__(self):
        return bool(self.get("ok"))

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


def _as_nested_list(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return [(_as_nested_list(v) if isinstance(v, (list, tuple)) or hasattr(v, "tolist") else v)
                for v in x]
    return [x]


def _log_softmax(row):
    vals = [float(v) for v in row]
    if not vals:
        raise ValueError("empty logits row")
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("non-finite logits")
    m = max(vals)
    s = sum(math.exp(v - m) for v in vals)
    lse = m + math.log(s)
    return [v - lse for v in vals]


def _mean_kl(base_logits, cand_logits):
    b = _as_nested_list(base_logits)
    c = _as_nested_list(cand_logits)
    # A flat list of numbers is a single position; a list of lists is positions x vocab.
    if b and not isinstance(b[0], list):
        b_rows = [b]
    else:
        b_rows = b
    if c and not isinstance(c[0], list):
        c_rows = [c]
    else:
        c_rows = c
    if len(b_rows) != len(c_rows):
        raise ValueError(f"logits position count mismatch: {len(b_rows)} != {len(c_rows)}")
    if not b_rows:
        raise ValueError("empty logits")
    total = 0.0
    for idx, (br, cr) in enumerate(zip(b_rows, c_rows)):
        if not isinstance(br, list) or not isinstance(cr, list):
            raise ValueError(f"logits row {idx} is not a vector")
        if len(br) != len(cr):
            raise ValueError(f"logits vocab mismatch at position {idx}: {len(br)} != {len(cr)}")
        lp = _log_softmax(br)
        lq = _log_softmax(cr)
        total += sum(math.exp(a) * (a - b) for a, b in zip(lp, lq))
    return total / len(b_rows)


def check_quality_parity(base_tokens, cand_tokens, *, base_logits=None, cand_logits=None,
                         recall_hits=3, recall_total=3, min_token_match=630,
                         total_tokens=640, max_kl=0.002) -> QualityResult:
    """Quality-gated parity: token-ID match >= min_token_match/total_tokens,
    mean KL(base||cand) < max_kl when logits are supplied, and recall hits == total.

    Returns a QualityResult (dict with 'ok', per-check flags, values, errors, notes).
    No FP32 bit-exact or 0-ULP sum-order requirement is imposed.
    """
    errors, notes = [], []
    bt = list(base_tokens) if not isinstance(base_tokens, (list, tuple)) else list(base_tokens)
    ct = list(cand_tokens) if not isinstance(cand_tokens, (list, tuple)) else list(cand_tokens)
    try:
        total = int(total_tokens)
        min_match = int(min_token_match)
    except (TypeError, ValueError):
        total, min_match = 640, 630
    if total <= 0:
        errors.append(f"total_tokens={total_tokens} must be positive")
        total = max(1, total)
    if len(bt) != total or len(ct) != total:
        notes.append(f"token lengths base={len(bt)} cand={len(ct)} expected={total}; "
                     "missing positions count as mismatches")
    # zip() only covers the common length; explicitly cap at total_tokens.
    matched = sum(1 for i in range(min(len(bt), len(ct), total)) if bt[i] == ct[i])
    match_ok = matched >= min_match
    match_ratio = matched / total
    if not match_ok:
        errors.append(f"token-ID parity {matched}/{total} < {min_match}/{total}")

    kl = None
    kl_ok = True
    if (base_logits is None) != (cand_logits is None):
        errors.append("base_logits and cand_logits must be provided together")
        kl_ok = False
    elif base_logits is not None and cand_logits is not None:
        try:
            kl = _mean_kl(base_logits, cand_logits)
            kl_ok = kl < float(max_kl)
            if not kl_ok:
                errors.append(f"KL={kl:.6g} >= max_kl={max_kl}")
        except (ValueError, TypeError, OverflowError) as e:
            kl_ok = False
            errors.append(f"KL check failed: {e}")
    else:
        notes.append("KL not checked: no logits supplied")

    try:
        rh = int(recall_hits)
        rt = int(recall_total)
    except (TypeError, ValueError):
        rh, rt = 0, 1
        errors.append(f"invalid recall counts {recall_hits}/{recall_total}")
    recall_ok = rh >= rt and rt > 0
    if not recall_ok:
        errors.append(f"recall {rh}/{rt} < {rt}/{rt}")

    return QualityResult({
        "ok": not errors,
        "passed": not errors,
        "token_match": matched,
        "total_tokens": total,
        "token_match_ratio": match_ratio,
        "min_token_match": min_match,
        "match_ok": match_ok,
        "kl": kl,
        "max_kl": max_kl,
        "kl_ok": kl_ok,
        "recall_hits": rh,
        "recall_total": rt,
        "recall_ok": recall_ok,
        "errors": errors,
        "notes": notes,
    })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measurements", required=True,
                    help="JSON/CSV/txt measurement rows: shape_key,M,kernel_name,us")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--header-out", default=None)
    ap.add_argument("--header-symbol", default="kVjDispatchTable")
    a = ap.parse_args(argv)
    table = build_dispatch_table(a.measurements)
    jtext = export_json(table, a.json_out)
    if not a.json_out:
        print(jtext)
    if a.header_out:
        export_cpp_header(table, a.header_out, table_name=a.header_symbol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
