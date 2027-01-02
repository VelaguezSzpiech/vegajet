#!/usr/bin/env python3
"""Independent CPU oracle (numpy only, no torch) for the rdsm Swift LoRA adapter.

Implements the exact LowRankAdapter / SwiftLoRAUpperPack math from
/srv/dev-bulk/builds/m5n/fast/agents/rdsm/inspection/upstream.txt:
  out = ((inp @ lora_a) @ lora_b) * (scaling * scale_mult)
where:
  layer_scaling   = lora_alpha / rank          (32.0 / 32 = 1.0)
  readout_scaling = readout_alpha / readout_rank (64.0 / 64 = 1.0)
  scale_mult      = 1.0 (default evaluation)
  no base weights added.

Exports:
  - ref.bin       : little-endian float32 residuals, ordered blocks 32..39 then readout,
                    each [4, 3072] (total [9, 4, 3072] = 110,592 floats = 442,368 bytes).
  - manifest.json : provenance, tensor metadata, dead pairs, orientation/scaling checks,
                    sharded TP=3 vs unsharded verification, float64 cross-check, and
                    negative rejection test results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

if "torch" in sys.modules:
    raise RuntimeError("torch must not be imported by reference.py")

DEFAULT_PATH_A_DIR_FILE = Path("/srv/dev-bulk/builds/m5n/fast/path-a/dir")
DEFAULT_OUT_DIR = Path("/srv/dev-bulk/builds/m5n/fast/agents/aref")
EXPECTED_LAYERS = tuple(range(32, 40))
EXPECTED_SEQ_LEN = 4
EXPECTED_HIDDEN = 3072
EXPECTED_SHARED_INTER = 4096
EXPECTED_RANK = 32
EXPECTED_READOUT_RANK = 64
DEFAULT_X_SHARDS = (1024, 1024, 1024)
DEFAULT_H_SHARDS = (1376, 1376, 1344)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_bytes_to_f32(buf: bytes) -> np.ndarray:
    if len(buf) % 2 != 0:
        raise ValueError(f"BF16 buffer byte length must be even, got {len(buf)}")
    u16 = np.frombuffer(buf, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view("<f4").copy()


def parse_safetensors_bytes(raw: bytes) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], dict[str, Any] | None]:
    if len(raw) < 8:
        raise ValueError(f"safetensors too small: {len(raw)} bytes")
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    data_base = 8 + header_len
    if header_len == 0 or data_base > len(raw):
        raise ValueError(f"invalid safetensors header_len={header_len} for file size {len(raw)}")
    try:
        header = json.loads(raw[8:data_base].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")

    metadata = header.pop("__metadata__", None)
    data_size = len(raw) - data_base

    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, np.ndarray] = {}
    tensor_info: dict[str, dict[str, Any]] = {}

    for key, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"tensor {key!r}: metadata entry must be object")
        for req in ("dtype", "shape", "data_offsets"):
            if req not in info:
                raise ValueError(f"tensor {key!r}: missing field {req!r}")
        dtype = info["dtype"]
        shape = info["shape"]
        offsets = info["data_offsets"]
        if dtype != "BF16":
            raise ValueError(f"tensor {key!r}: expected dtype BF16, got {dtype!r}")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d > 0 for d in shape):
            raise ValueError(f"tensor {key!r}: invalid shape {shape!r}")
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(isinstance(x, int) for x in offsets):
            raise ValueError(f"tensor {key!r}: invalid data_offsets {offsets!r}")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"tensor {key!r}: out-of-bounds offsets [{start}, {end}] (data_size={data_size})")
        expected_nbytes = math.prod(shape) * 2
        if end - start != expected_nbytes:
            raise ValueError(
                f"tensor {key!r}: byte span {end - start} != expected {expected_nbytes} for shape {shape} BF16"
            )
        spans.append((start, end, key))
        arr = bf16_bytes_to_f32(raw[data_base + start : data_base + end]).reshape(tuple(shape))
        if not np.all(np.isfinite(arr)):
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            raise ValueError(f"tensor {key!r}: non-finite values detected (nan={n_nan}, inf={n_inf})")
        tensors[key] = arr
        tensor_info[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
            "num_elements": int(arr.size),
            "num_bytes_bf16": int(end - start),
        }

    # Check contiguous non-overlapping coverage of tensor data region
    spans.sort()
    cursor = 0
    for start, end, key in spans:
        if start != cursor:
            raise ValueError(f"tensor {key!r}: gap or overlap in data_offsets (expected {cursor}, got {start})")
        cursor = end
    if cursor != data_size:
        raise ValueError(f"safetensors trailing bytes: covered {cursor} != data_size {data_size}")

    return tensors, tensor_info, metadata


def load_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], dict[str, Any] | None, str]:
    raw = path.read_bytes()
    tensors, info, meta = parse_safetensors_bytes(raw)
    return tensors, info, meta, sha256_bytes(raw)


def validate_config(cfg: dict[str, Any]) -> None:
    if cfg.get("model_type") != "mistral_large5":
        raise ValueError(f"unexpected model_type: {cfg.get('model_type')!r}")
    layers = tuple(int(x) for x in cfg.get("layers", ()))
    if layers != EXPECTED_LAYERS:
        raise ValueError(f"expected layers {list(EXPECTED_LAYERS)}, got {list(layers)}")
    if int(cfg["hidden_size"]) != EXPECTED_HIDDEN:
        raise ValueError(f"expected hidden_size={EXPECTED_HIDDEN}, got {cfg['hidden_size']}")
    if int(cfg["shared_intermediate_size"]) != EXPECTED_SHARED_INTER:
        raise ValueError(
            f"expected shared_intermediate_size={EXPECTED_SHARED_INTER}, got {cfg['shared_intermediate_size']}"
        )
    if int(cfg["rank"]) != EXPECTED_RANK:
        raise ValueError(f"expected rank={EXPECTED_RANK}, got {cfg['rank']}")
    if int(cfg["readout_rank"]) != EXPECTED_READOUT_RANK:
        raise ValueError(f"expected readout_rank={EXPECTED_READOUT_RANK}, got {cfg['readout_rank']}")
    for k in ("lora_alpha", "readout_alpha", "default_scale"):
        v = float(cfg[k])
        if not math.isfinite(v):
            raise ValueError(f"config field {k} must be finite, got {v}")


def expected_tensor_shapes(cfg: dict[str, Any]) -> dict[str, tuple[int, int]]:
    h = int(cfg["hidden_size"])
    inter = int(cfg["shared_intermediate_size"])
    r = int(cfg["rank"])
    rr = int(cfg["readout_rank"])
    shapes: dict[str, tuple[int, int]] = {}
    for lid in cfg["layers"]:
        k = str(int(lid))
        shapes[f"layers.{k}.shared_in.lora_a"] = (h, r)
        shapes[f"layers.{k}.shared_in.lora_b"] = (r, h)
        shapes[f"layers.{k}.shared_w2.lora_a"] = (inter, r)
        shapes[f"layers.{k}.shared_w2.lora_b"] = (r, h)
    shapes["readout.lora_a"] = (h, rr)
    shapes["readout.lora_b"] = (rr, h)
    return shapes


def validate_tensors(tensors: dict[str, np.ndarray], cfg: dict[str, Any]) -> None:
    expected = expected_tensor_shapes(cfg)
    actual_keys = set(tensors.keys())
    expected_keys = set(expected.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"tensor key mismatch: missing={missing}, extra={extra}")
    for key, exp_shape in sorted(expected.items()):
        arr = tensors[key]
        if arr.ndim != 2 or tuple(arr.shape) != exp_shape:
            raise ValueError(f"tensor {key!r}: expected shape {exp_shape}, got {tuple(arr.shape)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"tensor {key!r}: contains NaN/Inf")


def compute_adapter_fingerprint(weights: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(weights):
        h.update(f"{k}:".encode("utf-8"))
        arr = np.asarray(weights[k], dtype="<f4")
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def verify_sha256sums(model_dir: Path) -> dict[str, dict[str, Any]]:
    sums_path = model_dir / "SHA256SUMS.txt"
    results: dict[str, dict[str, Any]] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_sha, filename = line.split()
        actual_sha = sha256_file(model_dir / filename)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}")
        results[filename] = {"expected": expected_sha, "actual": actual_sha, "match": True}
    return results


def validate_shards(shards: tuple[int, ...], expected_total: int, name: str) -> list[tuple[int, int]]:
    if len(shards) == 0:
        raise ValueError(f"{name}: shards must be non-empty")
    for idx, s in enumerate(shards):
        if not isinstance(s, int) or isinstance(s, bool) or s <= 0:
            raise ValueError(f"{name}: shard[{idx}] must be positive int, got {s!r}")
    total = sum(shards)
    if total != expected_total:
        raise ValueError(f"{name}: shard sum {total} != expected {expected_total} (shards={shards})")
    ranges: list[tuple[int, int]] = []
    pos = 0
    for s in shards:
        ranges.append((pos, pos + s))
        pos += s
    return ranges


def validate_inputs(x: np.ndarray, h: np.ndarray, hidden: int = EXPECTED_HIDDEN, inter: int = EXPECTED_SHARED_INTER) -> None:
    if x.ndim != 2 or x.shape[1] != hidden:
        raise ValueError(f"x must have shape [T, {hidden}], got {x.shape}")
    if h.ndim != 2 or h.shape[1] != inter:
        raise ValueError(f"h must have shape [T, {inter}], got {h.shape}")
    if x.shape[0] != h.shape[0] or x.shape[0] <= 0:
        raise ValueError(f"x and h row counts must match and be > 0, got x={x.shape}, h={h.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN/Inf")
    if not np.all(np.isfinite(h)):
        raise ValueError("h contains NaN/Inf")


def make_inputs(seq_len: int = EXPECTED_SEQ_LEN, hidden: int = EXPECTED_HIDDEN, inter: int = EXPECTED_SHARED_INTER) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(seq_len, dtype=np.int64)[:, None]
    i_x = np.arange(hidden, dtype=np.int64)[None, :]
    i_h = np.arange(inter, dtype=np.int64)[None, :]
    x = (((t * 177 + i_x * 13) % 109) - 54).astype(np.float32) / np.float32(64.0)
    h = ((t * 37 + i_h * 73) % 91).astype(np.float32) / np.float32(128.0)
    validate_inputs(x, h, hidden=hidden, inter=inter)
    return x, h


def lora_forward(
    inp: np.ndarray,
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    *,
    alpha: float,
    rank: int,
    scale_mult: float = 1.0,
    compute_dtype: Any = np.float32,
) -> np.ndarray:
    if not math.isfinite(scale_mult) or not math.isfinite(alpha):
        raise ValueError(f"non-finite scaling: alpha={alpha}, scale_mult={scale_mult}")
    if rank <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    if inp.ndim != 2 or lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError(f"expected 2D tensors, got inp={inp.shape}, A={lora_a.shape}, B={lora_b.shape}")
    if inp.shape[1] != lora_a.shape[0] or lora_a.shape[1] != lora_b.shape[0] or lora_a.shape[1] != rank:
        raise ValueError(f"incompatible shapes: inp={inp.shape}, A={lora_a.shape}, B={lora_b.shape}, rank={rank}")
    if not (np.all(np.isfinite(inp)) and np.all(np.isfinite(lora_a)) and np.all(np.isfinite(lora_b))):
        raise ValueError("non-finite values in lora_forward inputs")

    scaling = float(alpha) / float(rank)
    eff = scaling * float(scale_mult)
    if eff == 0.0:
        return np.zeros((inp.shape[0], lora_b.shape[1]), dtype=compute_dtype)
    z = np.matmul(inp.astype(compute_dtype, copy=False), lora_a.astype(compute_dtype, copy=False))
    out = np.matmul(z, lora_b.astype(compute_dtype, copy=False))
    if eff != 1.0:
        out = out * compute_dtype(eff)
    if not np.all(np.isfinite(out)):
        raise ValueError("non-finite values in lora_forward output")
    return out


def compute_unsharded_residuals(
    tensors: dict[str, np.ndarray],
    cfg: dict[str, Any],
    x: np.ndarray,
    h: np.ndarray,
    *,
    scale_mult: float = 1.0,
    compute_dtype: Any = np.float32,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    validate_config(cfg)
    validate_tensors(tensors, cfg)
    validate_inputs(x, h, hidden=int(cfg["hidden_size"]), inter=int(cfg["shared_intermediate_size"]))

    rank = int(cfg["rank"])
    readout_rank = int(cfg["readout_rank"])
    lora_alpha = float(cfg["lora_alpha"])
    readout_alpha = float(cfg["readout_alpha"])

    order: list[str] = []
    residuals: dict[str, np.ndarray] = {}
    parts: dict[str, dict[str, np.ndarray]] = {}

    for lid in cfg["layers"]:
        k = f"layers.{int(lid)}"
        r_in = lora_forward(
            x,
            tensors[f"{k}.shared_in.lora_a"],
            tensors[f"{k}.shared_in.lora_b"],
            alpha=lora_alpha,
            rank=rank,
            scale_mult=scale_mult,
            compute_dtype=compute_dtype,
        )
        r_w2 = lora_forward(
            h,
            tensors[f"{k}.shared_w2.lora_a"],
            tensors[f"{k}.shared_w2.lora_b"],
            alpha=lora_alpha,
            rank=rank,
            scale_mult=scale_mult,
            compute_dtype=compute_dtype,
        )
        r_tot = r_in + r_w2
        if not np.all(np.isfinite(r_tot)):
            raise ValueError(f"{k}: non-finite residual")
        order.append(k)
        residuals[k] = r_tot
        parts[k] = {"shared_in": r_in, "shared_w2": r_w2}

    r_ro = lora_forward(
        x,
        tensors["readout.lora_a"],
        tensors["readout.lora_b"],
        alpha=readout_alpha,
        rank=readout_rank,
        scale_mult=scale_mult,
        compute_dtype=compute_dtype,
    )
    order.append("readout")
    residuals["readout"] = r_ro
    parts["readout"] = {"readout": r_ro}
    return order, residuals, parts


def compute_sharded_residuals(
    tensors: dict[str, np.ndarray],
    cfg: dict[str, Any],
    x: np.ndarray,
    h: np.ndarray,
    *,
    x_shards: tuple[int, ...] = DEFAULT_X_SHARDS,
    h_shards: tuple[int, ...] = DEFAULT_H_SHARDS,
    scale_mult: float = 1.0,
    compute_dtype: Any = np.float32,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    validate_config(cfg)
    validate_tensors(tensors, cfg)
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["shared_intermediate_size"])
    validate_inputs(x, h, hidden=hidden, inter=inter)

    x_ranges = validate_shards(x_shards, hidden, "x_shards")
    h_ranges = validate_shards(h_shards, inter, "h_shards")
    if len(x_ranges) != len(h_ranges):
        raise ValueError(f"TP rank count mismatch: len(x_shards)={len(x_ranges)} vs len(h_shards)={len(h_ranges)}")
    tp = len(x_ranges)

    rank = int(cfg["rank"])
    readout_rank = int(cfg["readout_rank"])
    lora_alpha = float(cfg["lora_alpha"])
    readout_alpha = float(cfg["readout_alpha"])
    eff_layer = (lora_alpha / float(rank)) * float(scale_mult)

    sharded_totals: dict[str, np.ndarray] = {}
    details: dict[str, dict[str, Any]] = {}

    for lid in cfg["layers"]:
        k = f"layers.{int(lid)}"
        a_in = tensors[f"{k}.shared_in.lora_a"].astype(compute_dtype, copy=False)
        b_in = tensors[f"{k}.shared_in.lora_b"].astype(compute_dtype, copy=False)
        a_w2 = tensors[f"{k}.shared_w2.lora_a"].astype(compute_dtype, copy=False)
        b_w2 = tensors[f"{k}.shared_w2.lora_b"].astype(compute_dtype, copy=False)

        rank_residuals: list[np.ndarray] = []
        z_in_sum = np.zeros((x.shape[0], rank), dtype=compute_dtype)
        z_w2_sum = np.zeros((h.shape[0], rank), dtype=compute_dtype)
        for r in range(tp):
            xs, xe = x_ranges[r]
            hs, he = h_ranges[r]
            z_in_r = np.matmul(x[:, xs:xe].astype(compute_dtype, copy=False), a_in[xs:xe, :])
            z_w2_r = np.matmul(h[:, hs:he].astype(compute_dtype, copy=False), a_w2[hs:he, :])
            z_in_sum = z_in_sum + z_in_r
            z_w2_sum = z_w2_sum + z_w2_r
            out_in_r = np.matmul(z_in_r, b_in) * compute_dtype(eff_layer)
            out_w2_r = np.matmul(z_w2_r, b_w2) * compute_dtype(eff_layer)
            rank_residuals.append(out_in_r + out_w2_r)

        res_sum = np.zeros((x.shape[0], hidden), dtype=compute_dtype)
        for rr in rank_residuals:
            res_sum = res_sum + rr
        res_mid_reduce = (np.matmul(z_in_sum, b_in) + np.matmul(z_w2_sum, b_w2)) * compute_dtype(eff_layer)

        if not np.all(np.isfinite(res_sum)):
            raise ValueError(f"{k}: non-finite sharded sum")
        sharded_totals[k] = res_sum
        details[k] = {
            "mid_reduce_max_abs_diff": float(np.max(np.abs(res_sum - res_mid_reduce))),
            "rank_absmax": [float(np.max(np.abs(rr))) for rr in rank_residuals],
        }

    # Readout is computed in full (unsharded)
    r_ro = lora_forward(
        x,
        tensors["readout.lora_a"],
        tensors["readout.lora_b"],
        alpha=readout_alpha,
        rank=readout_rank,
        scale_mult=scale_mult,
        compute_dtype=compute_dtype,
    )
    sharded_totals["readout"] = r_ro
    details["readout"] = {"mode": "full_unsharded", "absmax": float(np.max(np.abs(r_ro)))}
    return sharded_totals, details


def inspect_pairs(tensors: dict[str, np.ndarray], cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    pairs: list[tuple[str, str, int, int, int, float]] = []
    for lid in cfg["layers"]:
        k = f"layers.{int(lid)}"
        pairs.append(
            (f"{k}.shared_in", k, int(cfg["hidden_size"]), int(cfg["rank"]), int(cfg["hidden_size"]), float(cfg["lora_alpha"]) / int(cfg["rank"]))
        )
        pairs.append(
            (f"{k}.shared_w2", k, int(cfg["shared_intermediate_size"]), int(cfg["rank"]), int(cfg["hidden_size"]), float(cfg["lora_alpha"]) / int(cfg["rank"]))
        )
    pairs.append(
        ("readout", "readout", int(cfg["hidden_size"]), int(cfg["readout_rank"]), int(cfg["hidden_size"]), float(cfg["readout_alpha"]) / int(cfg["readout_rank"]))
    )

    report: list[dict[str, Any]] = []
    dead_pairs: list[str] = []
    for prefix, block, in_dim, rank, out_dim, scaling in pairs:
        a = tensors[f"{prefix}.lora_a"]
        b = tensors[f"{prefix}.lora_b"]
        nz_a = int(np.count_nonzero(a))
        nz_b = int(np.count_nonzero(b))
        neg_zero_a = int(np.count_nonzero(np.signbit(a) & (a == 0.0)))
        neg_zero_b = int(np.count_nonzero(np.signbit(b) & (b == 0.0)))
        absmax_a = float(np.max(np.abs(a)))
        absmax_b = float(np.max(np.abs(b)))
        fro_a = float(np.linalg.norm(a.astype(np.float64)))
        fro_b = float(np.linalg.norm(b.astype(np.float64)))
        is_dead = (nz_a == 0) or (nz_b == 0)
        if is_dead:
            dead_pairs.append(prefix)
        zero_a_cols = int(np.sum(np.all(a == 0.0, axis=0)))
        zero_b_rows = int(np.sum(np.all(b == 0.0, axis=1)))
        report.append(
            {
                "pair": prefix,
                "block": block,
                "orientation": f"[{in_dim}, {rank}] @ [{rank}, {out_dim}]",
                "scaling": scaling,
                "a_shape": list(a.shape),
                "b_shape": list(b.shape),
                "a_nz": nz_a,
                "a_size": int(a.size),
                "a_neg_zero": neg_zero_a,
                "a_absmax": absmax_a,
                "a_fro_norm": fro_a,
                "b_nz": nz_b,
                "b_size": int(b.size),
                "b_neg_zero": neg_zero_b,
                "b_absmax": absmax_b,
                "b_fro_norm": fro_b,
                "zero_a_cols": zero_a_cols,
                "zero_b_rows": zero_b_rows,
                "is_dead": is_dead,
            }
        )
    return report, dead_pairs


def run_orientation_and_scaling_checks(
    tensors: dict[str, np.ndarray],
    cfg: dict[str, Any],
    x: np.ndarray,
    h: np.ndarray,
) -> dict[str, Any]:
    # 1. Scaling linearity check at scale=0.0, 0.5, 0.85, 1.0, 2.0
    _, ref_1, _ = compute_unsharded_residuals(tensors, cfg, x, h, scale_mult=1.0, compute_dtype=np.float32)
    scale_checks: dict[str, float] = {}
    for s in (0.0, 0.5, 0.85, 2.0):
        _, res_s, _ = compute_unsharded_residuals(tensors, cfg, x, h, scale_mult=s, compute_dtype=np.float32)
        max_diff = max(float(np.max(np.abs(res_s[k] - (ref_1[k] * np.float32(s))))) for k in ref_1)
        if max_diff > 1e-6:
            raise ValueError(f"scaling linearity failed at scale={s}: max_diff={max_diff}")
        scale_checks[f"scale_{s}"] = max_diff

    # 2. Orientation check: square adapters (shared_in, readout) produce completely different output if transposed
    orientation_checks: dict[str, Any] = {}
    for name in ("layers.32.shared_in", "readout"):
        a = tensors[f"{name}.lora_a"]
        b = tensors[f"{name}.lora_b"]
        normal = np.matmul(np.matmul(x, a), b)
        flipped = np.matmul(np.matmul(x, b.T), a.T)
        diff = float(np.max(np.abs(normal - flipped)))
        if diff < 1e-3:
            raise ValueError(f"orientation check unexpectedly insensitive for {name}: diff={diff}")
        orientation_checks[name] = {
            "normal_absmax": float(np.max(np.abs(normal))),
            "flipped_max_abs_diff": diff,
            "distinguishable": True,
        }
    # For rectangular shared_w2 (4096->32->3072), flipped shape doesn't even conform
    a_w2 = tensors["layers.32.shared_w2.lora_a"]
    b_w2 = tensors["layers.32.shared_w2.lora_b"]
    orientation_checks["layers.32.shared_w2"] = {
        "a_shape": list(a_w2.shape),
        "b_shape": list(b_w2.shape),
        "flipped_conformable": (b_w2.T.shape[0] == h.shape[1]),
        "distinguishable": True,
    }
    return {
        "layer_scaling": float(cfg["lora_alpha"]) / int(cfg["rank"]),
        "readout_scaling": float(cfg["readout_alpha"]) / int(cfg["readout_rank"]),
        "scale_linearity_max_abs_diff": scale_checks,
        "orientation_checks": orientation_checks,
    }


def expect_rejected(name: str, fn) -> dict[str, Any]:
    try:
        fn()
    except ValueError as exc:
        return {"test": name, "rejected": True, "error": str(exc)}
    raise AssertionError(f"rejection test {name!r} FAILED: did not raise ValueError")


def run_rejection_tests(
    tensors: dict[str, np.ndarray],
    cfg: dict[str, Any],
    x: np.ndarray,
    h: np.ndarray,
    safetensors_raw: bytes,
) -> list[dict[str, Any]]:
    tests: list[dict[str, Any]] = []

    # Bad shard sums / shapes / non-positive
    tests.append(expect_rejected("x_shards_sum_short", lambda: validate_shards((1024, 1024, 1023), 3072, "x_shards")))
    tests.append(expect_rejected("x_shards_sum_long", lambda: validate_shards((1024, 1024, 1025), 3072, "x_shards")))
    tests.append(expect_rejected("x_shards_zero_rank", lambda: validate_shards((1024, 0, 2048), 3072, "x_shards")))
    tests.append(expect_rejected("h_shards_sum_short", lambda: validate_shards((1376, 1376, 1343), 4096, "h_shards")))
    tests.append(expect_rejected("h_shards_sum_long", lambda: validate_shards((1376, 1376, 1345), 4096, "h_shards")))
    tests.append(expect_rejected("tp_rank_count_mismatch", lambda: compute_sharded_residuals(tensors, cfg, x, h, x_shards=(1024, 1024, 1024), h_shards=(2048, 2048))))

    # NaN / Inf in inputs
    x_nan = x.copy()
    x_nan[0, 0] = np.nan
    tests.append(expect_rejected("input_x_nan", lambda: compute_unsharded_residuals(tensors, cfg, x_nan, h)))

    h_inf = h.copy()
    h_inf[1, 5] = np.inf
    tests.append(expect_rejected("input_h_inf", lambda: compute_unsharded_residuals(tensors, cfg, x, h_inf)))

    # NaN / Inf in weights
    t_nan = dict(tensors)
    bad_a = tensors["layers.32.shared_in.lora_a"].copy()
    bad_a[0, 0] = np.nan
    t_nan["layers.32.shared_in.lora_a"] = bad_a
    tests.append(expect_rejected("weight_lora_a_nan", lambda: compute_unsharded_residuals(t_nan, cfg, x, h)))

    t_inf = dict(tensors)
    bad_b = tensors["readout.lora_b"].copy()
    bad_b[0, 0] = -np.inf
    t_inf["readout.lora_b"] = bad_b
    tests.append(expect_rejected("weight_lora_b_inf", lambda: compute_unsharded_residuals(t_inf, cfg, x, h)))

    # Bad input shapes
    tests.append(expect_rejected("input_x_wrong_cols", lambda: compute_unsharded_residuals(tensors, cfg, x[:, :3071], h)))
    tests.append(expect_rejected("input_h_wrong_cols", lambda: compute_unsharded_residuals(tensors, cfg, x, h[:, :4095])))
    tests.append(expect_rejected("input_row_mismatch", lambda: compute_unsharded_residuals(tensors, cfg, x[:3, :], h)))

    # Bad weight shapes (transposed / missing)
    t_trans = dict(tensors)
    t_trans["layers.32.shared_in.lora_a"] = tensors["layers.32.shared_in.lora_a"].T.copy()
    tests.append(expect_rejected("weight_transposed_shape", lambda: validate_tensors(t_trans, cfg)))

    t_miss = dict(tensors)
    del t_miss["readout.lora_b"]
    tests.append(expect_rejected("weight_missing_key", lambda: validate_tensors(t_miss, cfg)))

    t_extra = dict(tensors)
    t_extra["layers.31.shared_in.lora_a"] = np.zeros((3072, 32), dtype=np.float32)
    tests.append(expect_rejected("weight_extra_key", lambda: validate_tensors(t_extra, cfg)))

    # Bad scale
    tests.append(expect_rejected("scale_nan", lambda: compute_unsharded_residuals(tensors, cfg, x, h, scale_mult=float("nan"))))

    # Bad safetensors container (truncated & corrupted NaN payload)
    tests.append(expect_rejected("safetensors_truncated", lambda: parse_safetensors_bytes(safetensors_raw[:-2])))
    corrupted = bytearray(safetensors_raw)
    (hlen,) = struct.unpack_from("<Q", corrupted, 0)
    # BF16 quiet NaN: 0x7FC0 little-endian
    corrupted[8 + hlen] = 0xC0
    corrupted[8 + hlen + 1] = 0x7F
    tests.append(expect_rejected("safetensors_bf16_nan", lambda: parse_safetensors_bytes(bytes(corrupted))))

    # Bad config
    bad_cfg = dict(cfg)
    bad_cfg["layers"] = [32, 33, 34]
    tests.append(expect_rejected("config_wrong_layers", lambda: validate_config(bad_cfg)))

    return tests


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent numpy CPU oracle for rdsm Swift LoRA adapter")
    parser.add_argument("--path-a-dir", type=Path, default=DEFAULT_PATH_A_DIR_FILE, help="File containing model directory path")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for ref.bin and manifest.json")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(args.path_a_dir.read_text(encoding="utf-8").strip())
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {model_dir}")

    print(f"numpy={np.__version__} torch_loaded={'torch' in sys.modules}")
    print(f"model_dir={model_dir}")
    print(f"out_dir={out_dir}")

    sha_checks = verify_sha256sums(model_dir)
    print(f"SHA256SUMS.txt: {len(sha_checks)}/{len(sha_checks)} OK")

    cfg = json.loads((model_dir / "adapter_config.json").read_text(encoding="utf-8"))
    adapter_manifest = json.loads((model_dir / "adapter_manifest.json").read_text(encoding="utf-8"))
    train_metrics = json.loads((model_dir / "train_metrics.json").read_text(encoding="utf-8"))
    validate_config(cfg)

    weights_path = model_dir / "adapter_weights.safetensors"
    safetensors_raw = weights_path.read_bytes()
    tensors, tensor_info, st_meta = parse_safetensors_bytes(safetensors_raw)
    validate_tensors(tensors, cfg)

    weights_sha = sha256_bytes(safetensors_raw)
    if weights_sha != adapter_manifest["adapter_weights_sha256"]:
        raise ValueError("adapter_weights.safetensors SHA-256 differs from adapter_manifest.json")

    fp = compute_adapter_fingerprint(tensors)
    for src_name, src_fp in (
        ("adapter_config.json", cfg.get("fingerprint")),
        ("adapter_manifest.json", adapter_manifest["architecture"]["fingerprint"]),
        ("train_metrics.json", train_metrics.get("fingerprint")),
    ):
        if fp != src_fp:
            raise ValueError(f"fingerprint mismatch vs {src_name}: computed={fp}, expected={src_fp}")
    print(f"fingerprint={fp} (matches config, manifest, train_metrics)")

    pair_report, dead_pairs = inspect_pairs(tensors, cfg)
    print(f"total_pairs={len(pair_report)} dead_pairs={dead_pairs}")
    for row in pair_report:
        status = "DEAD" if row["is_dead"] else "LIVE"
        print(
            f"  [{status}] {row['pair']:24s} {row['orientation']:22s} scale={row['scaling']:.1f} "
            f"nzA={row['a_nz']}/{row['a_size']} nzB={row['b_nz']}/{row['b_size']} "
            f"maxA={row['a_absmax']:.4e} maxB={row['b_absmax']:.4e}"
        )

    x, h = make_inputs(EXPECTED_SEQ_LEN, int(cfg["hidden_size"]), int(cfg["shared_intermediate_size"]))
    print(f"inputs: x shape={x.shape} dtype={x.dtype} min={x.min():.6f} max={x.max():.6f}")
    print(f"inputs: h shape={h.shape} dtype={h.dtype} min={h.min():.6f} max={h.max():.6f}")

    # Verify exactness of input representation
    if float(x[0, 0]) != -54.0 / 64.0 or float(h[0, 0]) != 0.0:
        raise ValueError("input formula sanity check failed")

    # Compute unsharded float32 oracle and float64 cross-check
    order, res_f32, parts_f32 = compute_unsharded_residuals(tensors, cfg, x, h, scale_mult=1.0, compute_dtype=np.float32)
    _, res_f64, _ = compute_unsharded_residuals(tensors, cfg, x, h, scale_mult=1.0, compute_dtype=np.float64)

    # Compute sharded TP=3 outputs (x: 1024/1024/1024, h: 1376/1376/1344; readout full)
    res_sharded_f32, shard_details_f32 = compute_sharded_residuals(
        tensors, cfg, x, h, x_shards=DEFAULT_X_SHARDS, h_shards=DEFAULT_H_SHARDS, scale_mult=1.0, compute_dtype=np.float32
    )
    res_sharded_f64, _ = compute_sharded_residuals(
        tensors, cfg, x, h, x_shards=DEFAULT_X_SHARDS, h_shards=DEFAULT_H_SHARDS, scale_mult=1.0, compute_dtype=np.float64
    )

    # Confirm dead blocks/terms are bit-exact zero
    for k in ("layers.35",):
        if not np.all(res_f32[k] == 0.0):
            raise ValueError(f"{k} expected exact zero residual")
    for k in ("layers.35", "layers.38", "layers.39"):
        if not np.all(parts_f32[k]["shared_w2"] == 0.0):
            raise ValueError(f"{k}.shared_w2 expected exact zero contribution")

    # Assemble ref.bin in float32 little-endian
    stacked = np.stack([res_f32[k].astype("<f4", copy=False) for k in order], axis=0)
    assert stacked.shape == (9, 4, 3072) and stacked.dtype == np.dtype("<f4")
    if not np.all(np.isfinite(stacked)):
        raise ValueError("stacked ref.bin contains non-finite values")

    ref_bin_path = out_dir / "ref.bin"
    ref_bytes = stacked.tobytes(order="C")
    ref_bin_path.write_bytes(ref_bytes)
    ref_bin_sha = sha256_bytes(ref_bytes)

    # Re-read and verify ref.bin roundtrip
    reloaded = np.fromfile(ref_bin_path, dtype="<f4").reshape(9, 4, 3072)
    if not np.array_equal(reloaded, stacked):
        raise ValueError("ref.bin roundtrip mismatch")

    block_stats: list[dict[str, Any]] = []
    max_shard_diff_f32 = 0.0
    max_shard_diff_f64 = 0.0
    max_f32_vs_f64 = 0.0

    print("blocks (unsharded f32 vs sharded TP=3 f32 vs f64):")
    offset_bytes = 0
    for idx, k in enumerate(order):
        r32 = res_f32[k]
        r64 = res_f64[k]
        rs32 = res_sharded_f32[k]
        rs64 = res_sharded_f64[k]

        shard_diff_f32 = float(np.max(np.abs(rs32 - r32)))
        shard_diff_f64 = float(np.max(np.abs(rs64 - r64)))
        f32_vs_f64 = float(np.max(np.abs(r32.astype(np.float64) - r64)))
        r32_absmax = float(np.max(np.abs(r32)))
        rel_shard_f32 = shard_diff_f32 / r32_absmax if r32_absmax > 0.0 else 0.0
        rel_f32_f64 = f32_vs_f64 / r32_absmax if r32_absmax > 0.0 else 0.0

        if shard_diff_f32 > 1e-6:
            raise ValueError(f"{k}: sharded TP=3 f32 mismatch {shard_diff_f32}")
        if shard_diff_f64 > 1e-13:
            raise ValueError(f"{k}: sharded TP=3 f64 mismatch {shard_diff_f64}")
        if f32_vs_f64 > 1e-6:
            raise ValueError(f"{k}: f32 vs f64 mismatch {f32_vs_f64}")

        max_shard_diff_f32 = max(max_shard_diff_f32, shard_diff_f32)
        max_shard_diff_f64 = max(max_shard_diff_f64, shard_diff_f64)
        max_f32_vs_f64 = max(max_f32_vs_f64, f32_vs_f64)

        nbytes = int(r32.size * 4)
        entry: dict[str, Any] = {
            "index": idx,
            "name": k,
            "shape": list(r32.shape),
            "dtype": "float32-le",
            "byte_offset": offset_bytes,
            "byte_length": nbytes,
            "float_offset": offset_bytes // 4,
            "float_count": int(r32.size),
            "all_zero": bool(np.all(r32 == 0.0)),
            "absmax": r32_absmax,
            "l2_norm": float(np.linalg.norm(r32.astype(np.float64))),
            "mean": float(np.mean(r32.astype(np.float64))),
            "sha256": sha256_bytes(r32.astype("<f4", copy=False).tobytes(order="C")),
            "sharded_f32_max_abs_diff": shard_diff_f32,
            "sharded_f32_max_rel_diff": rel_shard_f32,
            "sharded_f64_max_abs_diff": shard_diff_f64,
            "f32_vs_f64_max_abs_diff": f32_vs_f64,
            "f32_vs_f64_max_rel_diff": rel_f32_f64,
            "sharding": shard_details_f32[k],
        }
        if k in parts_f32 and "shared_in" in parts_f32[k]:
            entry["shared_in_absmax"] = float(np.max(np.abs(parts_f32[k]["shared_in"])))
            entry["shared_w2_absmax"] = float(np.max(np.abs(parts_f32[k]["shared_w2"])))
            entry["shared_w2_all_zero"] = bool(np.all(parts_f32[k]["shared_w2"] == 0.0))
        block_stats.append(entry)
        offset_bytes += nbytes

        print(
            f"  [{idx}] {k:10s} absmax={r32_absmax:.6e} l2={entry['l2_norm']:.6e} "
            f"shard_f32={shard_diff_f32:.3e} shard_f64={shard_diff_f64:.3e} f32_vs_f64={f32_vs_f64:.3e} "
            f"zero={entry['all_zero']}"
        )

    orient_scale = run_orientation_and_scaling_checks(tensors, cfg, x, h)
    print(f"scaling linearity checks OK: {orient_scale['scale_linearity_max_abs_diff']}")
    print(
        "orientation checks OK: "
        f"L32.shared_in diff={orient_scale['orientation_checks']['layers.32.shared_in']['flipped_max_abs_diff']:.4e}, "
        f"readout diff={orient_scale['orientation_checks']['readout']['flipped_max_abs_diff']:.4e}, "
        f"L32.shared_w2 flipped_conformable={orient_scale['orientation_checks']['layers.32.shared_w2']['flipped_conformable']}"
    )

    rejection_results = run_rejection_tests(tensors, cfg, x, h, safetensors_raw)
    print(f"rejection tests: {len(rejection_results)}/{len(rejection_results)} PASS")
    for rt in rejection_results:
        print(f"  [REJECT OK] {rt['test']}: {rt['error']}")

    manifest = {
        "schema": "rdsm-swift-lora-cpu-oracle-v1",
        "oracle_script": str(out_dir / "reference.py"),
        "oracle_script_sha256": sha256_file(out_dir / "reference.py"),
        "numpy_version": np.__version__,
        "torch_imported": "torch" in sys.modules,
        "model_dir": str(model_dir),
        "path_a_dir_file": str(args.path_a_dir),
        "upstream_ref": "/srv/dev-bulk/builds/m5n/fast/agents/rdsm/inspection/upstream.txt",
        "adapter_id": adapter_manifest.get("adapter_id"),
        "fingerprint_computed": fp,
        "fingerprint_matches_all_metadata": True,
        "sha256sums_verified": sha_checks,
        "safetensors_metadata": st_meta,
        "num_tensors": len(tensors),
        "total_parameters": int(sum(t.size for t in tensors.values())),
        "config": cfg,
        "inputs": {
            "seq_len": EXPECTED_SEQ_LEN,
            "hidden_size": int(cfg["hidden_size"]),
            "shared_intermediate_size": int(cfg["shared_intermediate_size"]),
            "x_formula": "(((t * 177 + i * 13) % 109) - 54) / 64",
            "h_formula": "((t * 37 + i * 73) % 91) / 128",
            "scale_mult": 1.0,
            "base_weights_included": False,
            "readout_input": "x",
            "x_dtype": "float32-le",
            "h_dtype": "float32-le",
            "x_sha256": sha256_bytes(x.astype("<f4", copy=False).tobytes(order="C")),
            "h_sha256": sha256_bytes(h.astype("<f4", copy=False).tobytes(order="C")),
            "x_min": float(x.min()),
            "x_max": float(x.max()),
            "h_min": float(h.min()),
            "h_max": float(h.max()),
        },
        "sharding": {
            "tp_size": 3,
            "x_col_splits": list(DEFAULT_X_SHARDS),
            "h_col_splits": list(DEFAULT_H_SHARDS),
            "readout": "full_unsharded",
            "max_shard_vs_unsharded_f32_abs_diff": max_shard_diff_f32,
            "max_shard_vs_unsharded_f64_abs_diff": max_shard_diff_f64,
            "max_f32_vs_f64_abs_diff": max_f32_vs_f64,
        },
        "ref_bin": {
            "path": str(ref_bin_path),
            "dtype": "float32-le",
            "layout": "C-contiguous [9, 4, 3072]",
            "order": order,
            "total_floats": int(stacked.size),
            "total_bytes": int(len(ref_bytes)),
            "sha256": ref_bin_sha,
        },
        "dead_pairs": dead_pairs,
        "pairs": pair_report,
        "blocks": block_stats,
        "orientation_and_scaling": orient_scale,
        "rejection_tests": rejection_results,
        "tensors": tensor_info,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {ref_bin_path} ({len(ref_bytes)} bytes, sha256={ref_bin_sha})")
    print(f"wrote {manifest_path} ({manifest_path.stat().st_size} bytes)")
    print("ORACLE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
