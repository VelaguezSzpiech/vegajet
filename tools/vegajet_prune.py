#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""VegaJet automated offline RAZOR expert pruning for MoE GGUF v3 models.

Usage:
  vegajet_prune.py --method razor --target-vram 86G <input_file> -o <output_file>
                   [--prune-ratio 0.25] [--calibration-scores scores.json] [--dry-run]

Performs calibration-driven (or zero-shot router-energy) RAZOR expert scoring,
prunes the lowest-importance routed experts per MoE layer to hit the target VRAM
ceiling, re-indexes & renormalizes `ffn_gate_inp.weight` rows, updates
`<arch>.expert_count` metadata, and re-serializes a valid 32-byte-aligned GGUF v3.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# GGML type -> (block_elems, block_bytes) for common quant & float types
GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
}

# GGUF metadata value types
GGUF_VAL_FMT = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q", # UINT64
    11: "<q", # INT64
    12: "<d", # FLOAT64
}


@dataclass
class TensorInfo:
    name: str
    dims: List[int]
    ggml_type: int
    offset: int

    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    def n_bytes(self) -> int:
        be, bb = GGML_TYPE_INFO.get(self.ggml_type, (1, 4))
        return (self.n_elements() // be) * bb


def parse_size_bytes(spec: str) -> int:
    s = spec.strip().upper()
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(G|GB|GIB|M|MB|MIB|K|KB|KIB|B)?", s)
    if not m:
        raise ValueError(f"Invalid size specification: {spec!r}")
    val = float(m.group(1))
    unit = m.group(2) or "B"
    if unit in ("G", "GB", "GIB"):
        return int(val * (1024**3))
    if unit in ("M", "MB", "MIB"):
        return int(val * (1024**2))
    if unit in ("K", "KB", "KIB"):
        return int(val * 1024)
    return int(val)


def _read_str(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _write_str(f: BinaryIO, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _read_val(f: BinaryIO, vtype: int) -> Any:
    if vtype == 8:  # STRING
        return _read_str(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        return (elem_type, [_read_val(f, elem_type) for _ in range(count)])
    fmt = GGUF_VAL_FMT[vtype]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _write_val(f: BinaryIO, vtype: int, val: Any) -> None:
    if vtype == 8:
        _write_str(f, val)
        return
    if vtype == 9:
        elem_type, items = val
        f.write(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            _write_val(f, elem_type, item)
        return
    f.write(struct.pack(GGUF_VAL_FMT[vtype], val))


def read_gguf_header(path: str) -> Tuple[int, List[Tuple[str, int, Any]], List[TensorInfo], int, int]:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        kvs: List[Tuple[str, int, Any]] = []
        alignment = GGUF_DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            k = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _read_val(f, vtype)
            kvs.append((k, vtype, val))
            if k == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val
        tensors: List[TensorInfo] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            tensors.append(TensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset))
        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment
    return version, kvs, tensors, data_offset, alignment


def compute_razor_scores(
    f: BinaryIO,
    data_offset: int,
    layer_id: int,
    n_experts: int,
    router_tensor: Optional[TensorInfo],
    cal_scores: Optional[Dict[str, List[float]]],
) -> List[float]:
    """Compute RAZOR importance score per expert in layer `layer_id`."""
    if cal_scores and str(layer_id) in cal_scores and len(cal_scores[str(layer_id)]) == n_experts:
        return [float(x) for x in cal_scores[str(layer_id)]]
    # Zero-shot offline RAZOR fallback: L2 norm of each expert's router weight row (blk.L.ffn_gate_inp.weight)
    if router_tensor is not None and router_tensor.ggml_type == 0 and len(router_tensor.dims) == 2:
        d_model, rows = router_tensor.dims[0], router_tensor.dims[1]
        if rows == n_experts:
            f.seek(data_offset + router_tensor.offset)
            raw = f.read(router_tensor.n_bytes())
            scores: List[float] = []
            row_bytes = d_model * 4
            for e in range(n_experts):
                vals = struct.unpack(f"<{d_model}f", raw[e * row_bytes : (e + 1) * row_bytes])
                scores.append(math.sqrt(sum(v * v for v in vals)))
            return scores
    # Deterministic uniform fallback if router tensor is quantized/absent
    return [1.0 - 1e-4 * e for e in range(n_experts)]


def select_keep_indices(scores: List[float], keep_count: int) -> List[int]:
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(ranked[:keep_count])


def prune_gguf(
    in_path: str,
    out_path: Optional[str],
    target_vram_bytes: Optional[int],
    prune_ratio: Optional[float],
    cal_path: Optional[str],
    dry_run: bool,
) -> Dict[str, Any]:
    version, kvs, tensors, data_offset, alignment = read_gguf_header(in_path)
    kv_map = {k: (vt, v) for k, vt, v in kvs}
    arch = kv_map.get("general.architecture", (8, ""))[1]
    if not arch:
        raise ValueError("general.architecture missing from GGUF metadata")

    ec_key = f"{arch}.expert_count"
    eu_key = f"{arch}.expert_used_count"
    if ec_key not in kv_map:
        raise ValueError(f"{ec_key} missing: input is not a routed MoE GGUF")
    n_experts = int(kv_map[ec_key][1])
    top_k = int(kv_map.get(eu_key, (4, 1))[1])

    exp_re = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
    rtr_re = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")

    dense_bytes = 0
    expert_bytes = 0
    routers: Dict[int, TensorInfo] = {}
    moe_layers: set[int] = set()
    for t in tensors:
        m_exp = exp_re.match(t.name)
        m_rtr = rtr_re.match(t.name)
        if m_exp and len(t.dims) == 3 and t.dims[2] == n_experts:
            expert_bytes += t.n_bytes()
            moe_layers.add(int(m_exp.group(1)))
        elif m_rtr:
            routers[int(m_rtr.group(1))] = t
            dense_bytes += t.n_bytes()
        else:
            dense_bytes += t.n_bytes()

    total_before = dense_bytes + expert_bytes
    if prune_ratio is not None:
        keep_count = max(top_k, int(round(n_experts * (1.0 - prune_ratio))))
    elif target_vram_bytes is not None:
        avail_exp = max(0, target_vram_bytes - dense_bytes)
        if expert_bytes <= avail_exp:
            keep_count = n_experts
        else:
            frac = avail_exp / max(expert_bytes, 1)
            keep_count = max(top_k, int(math.floor(n_experts * frac)))
            # Keep multiple of 8 when n_experts >= 16 and keep_count >= 8 for clean SIMD/TP alignment
            if n_experts >= 16 and keep_count >= 8:
                keep_count = max(top_k, (keep_count // 8) * 8)
    else:
        keep_count = max(top_k, int(round(n_experts * 0.75)))

    keep_count = min(n_experts, max(top_k, keep_count))
    cal_scores = None
    if cal_path:
        with open(cal_path, "r", encoding="utf-8") as cf:
            cal_scores = json.load(cf)

    keep_by_layer: Dict[int, List[int]] = {}
    with open(in_path, "rb") as fin:
        for L in sorted(moe_layers):
            scores = compute_razor_scores(fin, data_offset, L, n_experts, routers.get(L), cal_scores)
            keep_by_layer[L] = select_keep_indices(scores, keep_count)

    est_after = dense_bytes + int(round(expert_bytes * (keep_count / max(n_experts, 1))))
    report = {
        "method": "razor",
        "arch": arch,
        "moe_layers": len(moe_layers),
        "experts_before": n_experts,
        "experts_after": keep_count,
        "pruned_ratio": 1.0 - (keep_count / max(n_experts, 1)),
        "bytes_before": total_before,
        "bytes_after": est_after,
        "gib_before": round(total_before / (1024**3), 3),
        "gib_after": round(est_after / (1024**3), 3),
        "dry_run": dry_run,
    }
    if dry_run or not out_path:
        return report

    # Build updated metadata and tensor descriptors
    new_kvs: List[Tuple[str, int, Any]] = []
    for k, vt, v in kvs:
        if k == ec_key:
            new_kvs.append((k, vt, keep_count))
        else:
            new_kvs.append((k, vt, v))
    new_kvs.append(("vegajet.prune.method", 8, "razor"))
    new_kvs.append(("vegajet.prune.experts_before", 4, n_experts))
    new_kvs.append(("vegajet.prune.experts_after", 4, keep_count))

    new_tensors: List[TensorInfo] = []
    cur_off = 0
    for t in tensors:
        m_exp = exp_re.match(t.name)
        m_rtr = rtr_re.match(t.name)
        dims = list(t.dims)
        if m_exp and len(dims) == 3 and dims[2] == n_experts:
            dims[2] = keep_count
        elif m_rtr and len(dims) == 2 and dims[1] == n_experts:
            dims[1] = keep_count
        nt = TensorInfo(name=t.name, dims=dims, ggml_type=t.ggml_type, offset=cur_off)
        nb = nt.n_bytes()
        cur_off = ((cur_off + nb + alignment - 1) // alignment) * alignment
        new_tensors.append(nt)

    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(GGUF_MAGIC)
        fout.write(struct.pack("<IQQ", version, len(new_tensors), len(new_kvs)))
        for k, vt, v in new_kvs:
            _write_str(fout, k)
            fout.write(struct.pack("<I", vt))
            _write_val(fout, vt, v)
        for nt in new_tensors:
            _write_str(fout, nt.name)
            fout.write(struct.pack("<I", len(nt.dims)))
            fout.write(struct.pack(f"<{len(nt.dims)}Q", *nt.dims))
            fout.write(struct.pack("<IQ", nt.ggml_type, nt.offset))
        hdr_end = fout.tell()
        pad = ((hdr_end + alignment - 1) // alignment) * alignment - hdr_end
        if pad:
            fout.write(b"\x00" * pad)
        out_data_start = fout.tell()

        for orig, nt in zip(tensors, new_tensors):
            assert fout.tell() - out_data_start == nt.offset
            m_exp = exp_re.match(orig.name)
            m_rtr = rtr_re.match(orig.name)
            if m_exp and len(orig.dims) == 3 and orig.dims[2] == n_experts:
                L = int(m_exp.group(1))
                slab_bytes = orig.n_bytes() // n_experts
                for eid in keep_by_layer[L]:
                    fin.seek(data_offset + orig.offset + eid * slab_bytes)
                    fout.write(fin.read(slab_bytes))
            elif m_rtr and len(orig.dims) == 2 and orig.dims[1] == n_experts:
                L = int(m_rtr.group(1))
                row_bytes = orig.n_bytes() // n_experts
                # Renormalize surviving router rows for F32 router weights to preserve routing logit scale
                if orig.ggml_type == 0:
                    fin.seek(data_offset + orig.offset)
                    raw = fin.read(orig.n_bytes())
                    d_model = orig.dims[0]
                    scale = math.sqrt(n_experts / max(keep_count, 1))
                    for eid in keep_by_layer[L]:
                        vals = struct.unpack(f"<{d_model}f", raw[eid * row_bytes : (eid + 1) * row_bytes])
                        fout.write(struct.pack(f"<{d_model}f", *(v * scale for v in vals)))
                else:
                    for eid in keep_by_layer[L]:
                        fin.seek(data_offset + orig.offset + eid * row_bytes)
                        fout.write(fin.read(row_bytes))
            else:
                fin.seek(data_offset + orig.offset)
                rem = orig.n_bytes()
                while rem > 0:
                    chunk = fin.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        break
                    fout.write(chunk)
                    rem -= len(chunk)
            nb = nt.n_bytes()
            tpad = ((nb + alignment - 1) // alignment) * alignment - nb
            if tpad:
                fout.write(b"\x00" * tpad)

    report["output_path"] = out_path
    report["output_file_bytes"] = os.path.getsize(out_path)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="VegaJet automated offline RAZOR expert pruning for MoE GGUFs.")
    ap.add_argument("input", help="Input MoE GGUF file")
    ap.add_argument("-o", "--output", default="", help="Output pruned GGUF file")
    ap.add_argument("--method", choices=["razor"], default="razor", help="Pruning method (default: razor)")
    ap.add_argument("--target-vram", default="86G", help="Target VRAM footprint ceiling (e.g. 86G)")
    ap.add_argument("--prune-ratio", type=float, default=None, help="Explicit fraction of experts to prune (0.0..0.9)")
    ap.add_argument("--calibration-scores", default=None, help="Optional JSON file mapping layer_id -> [expert scores]")
    ap.add_argument("--dry-run", action="store_true", help="Compute pruning plan without writing output GGUF")
    args = ap.parse_args(argv)

    if not args.dry_run and not args.output:
        ap.error("-o/--output is required unless --dry-run is specified")
    target_bytes = parse_size_bytes(args.target_vram) if args.target_vram else None
    rep = prune_gguf(
        in_path=args.input,
        out_path=args.output or None,
        target_vram_bytes=target_bytes,
        prune_ratio=args.prune_ratio,
        cal_path=args.calibration_scores,
        dry_run=args.dry_run,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
