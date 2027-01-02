"""Byte-exact checkpoint repacking and remote-bundle helpers for VegaJet drafts.

The functions here intentionally work on safetensors headers and raw tensor bytes
for the deployed VegaJet formats.  That makes the repackers bit-exact with the
deployed C++/Python loaders instead of relying on a lossy round trip through a
framework tensor type.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Raw safetensors helpers
# ---------------------------------------------------------------------------

_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_QUANT_METADATA = "Q8_0 (FP16 scale + 32 int8) for every U8 matrix, rest BF16"
_HY41_KEEP = (
    "confidence_head.proj.weight",
    "logit_correction.out_proj.weight",
)


@dataclass(frozen=True)
class _StEntry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class _StFile:
    path: Path
    header: dict[str, Any]
    metadata: dict[str, str]
    entries: dict[str, _StEntry]
    order: tuple[str, ...]
    data_base: int
    payload_size: int
    file_size: int


def _numel(shape: Sequence[int]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return int(result)


def _read_safetensors_header(path: str | os.PathLike[str]) -> _StFile:
    p = Path(path)
    size = p.stat().st_size
    if size < 8:
        raise ValueError(f"{p}: truncated safetensors header")
    with p.open("rb") as stream:
        length_raw = stream.read(8)
        if len(length_raw) != 8:
            raise ValueError(f"{p}: truncated safetensors header length")
        header_len = struct.unpack("<Q", length_raw)[0]
        if header_len == 0 or header_len > size - 8:
            raise ValueError(f"{p}: invalid safetensors header length {header_len}")
        raw_header = stream.read(header_len)
    if len(raw_header) != header_len:
        raise ValueError(f"{p}: truncated safetensors header")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{p}: malformed safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{p}: safetensors header must be an object")

    metadata_raw = header.get("__metadata__", {})
    if metadata_raw is None:
        metadata_raw = {}
    if not isinstance(metadata_raw, dict):
        raise ValueError(f"{p}: __metadata__ must be an object")
    metadata = {str(k): str(v) for k, v in metadata_raw.items()}

    data_base = 8 + header_len
    payload_size = size - data_base
    entries: dict[str, _StEntry] = {}
    order: list[str] = []
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise ValueError(f"{p}: malformed tensor entry {name!r}")
        dtype = spec.get("dtype")
        shape = spec.get("shape")
        offsets = spec.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _DTYPE_SIZES:
            raise ValueError(f"{p}: unsupported or missing dtype for {name!r}")
        if (
            not isinstance(shape, list)
            or any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape)
        ):
            raise ValueError(f"{p}: invalid shape for {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(x, int) or isinstance(x, bool) for x in offsets)
        ):
            raise ValueError(f"{p}: invalid data_offsets for {name!r}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > payload_size:
            raise ValueError(f"{p}: data_offsets out of range for {name!r}")
        expected = _numel(shape) * _DTYPE_SIZES[dtype]
        if end - start != expected:
            raise ValueError(
                f"{p}: byte size mismatch for {name!r}: {end - start} != {expected}"
            )
        entries[name] = _StEntry(name, dtype, tuple(int(x) for x in shape), start, end)
        order.append(name)
    return _StFile(
        path=p,
        header=header,
        metadata=metadata,
        entries=entries,
        order=tuple(order),
        data_base=data_base,
        payload_size=payload_size,
        file_size=size,
    )


def _open_payload(st: _StFile) -> np.memmap | None:
    if st.payload_size == 0:
        return None
    return np.memmap(
        st.path,
        dtype=np.uint8,
        mode="r",
        offset=st.data_base,
        shape=(st.payload_size,),
    )


def _close_payload(mm: np.memmap | None) -> None:
    if mm is not None:
        # np.memmap does not expose close() consistently across numpy versions.
        base = getattr(mm, "_mmap", None)
        if base is not None:
            base.close()


def _build_header(
    entries: Sequence[tuple[str, str, Sequence[int], int]],
    *,
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    offset = 0
    for name, dtype, shape, size in entries:
        header[name] = {
            "dtype": dtype,
            "shape": [int(dim) for dim in shape],
            "data_offsets": [offset, offset + int(size)],
        }
        offset += int(size)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return raw


def _write_header(stream: Any, header: bytes) -> None:
    stream.write(struct.pack("<Q", len(header)))
    stream.write(header)


def _bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_bytes(array: np.ndarray) -> bytes:
    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    bf16 = tensor.to(torch.bfloat16).contiguous()
    return bf16.view(torch.uint8).numpy().tobytes()


def _source_to_f32(array: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        flat = (np.asarray(array, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        return flat
    if dtype in ("F32", "F16", "F64"):
        return np.asarray(array, dtype=np.float32)
    raise ValueError(f"unsupported source dtype {dtype!r} for floating-point conversion")


def _load_source_f32(st: _StFile, mm: np.memmap | None, entry: _StEntry) -> np.ndarray:
    if mm is None:
        raw = b""
    else:
        raw = bytes(mm[entry.start : entry.end])
    if entry.dtype == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    if entry.dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
    if entry.dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if entry.dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").astype(np.float32)
    raise ValueError(f"unsupported source dtype {entry.dtype!r} for {entry.name}")


# ---------------------------------------------------------------------------
# ggml Q8_0 (exact hy41_dfly_q8.py layout)
# ---------------------------------------------------------------------------


def pack_q8_0_matrix(weight_f32_np: np.ndarray) -> np.ndarray:
    """Pack a float32 matrix into ggml Q8_0 blocks.

    Returns ``uint8[N, 34]`` where every row is ``FP16 little-endian scale``
    followed by 32 signed int8 values.  The result is bit-for-bit identical to
    ``hy41_dfly_q8.pack`` in the Hy4.1 Flash tooling.
    """
    weight = np.asarray(weight_f32_np, dtype=np.float32)
    if weight.ndim < 1:
        raise ValueError("weight must have at least one dimension")
    if weight.size % 32 != 0:
        raise ValueError(
            f"weight size {weight.size} is not divisible by the Q8_0 block size 32"
        )
    b = np.ascontiguousarray(weight).reshape(-1, 32)
    s = (np.abs(b).max(1) / np.float32(127)).astype(np.float16)
    f = s.astype(np.float32)
    inv = np.where(f == 0, 0, 1 / np.where(f == 0, 1, f))
    q = np.clip(np.round(b * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((len(b), 34), np.uint8)
    out[:, :2] = s.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def unpack_q8_0_matrix(u8_np: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Unpack ggml Q8_0 blocks into a float32 ``[rows, cols]`` matrix."""
    if rows < 0 or cols <= 0 or cols % 32 != 0:
        raise ValueError(f"invalid Q8_0 matrix shape ({rows}, {cols})")
    u = np.ascontiguousarray(u8_np, dtype=np.uint8)
    expected_blocks = int(rows) * (int(cols) // 32)
    if u.size != expected_blocks * 34:
        raise ValueError(
            f"Q8_0 payload has {u.size} bytes, expected {expected_blocks * 34} "
            f"for shape ({rows}, {cols})"
        )
    u = u.reshape(-1, 34)
    s = u[:, :2].copy().view(np.float16).astype(np.float32)
    q = u[:, 2:].copy().view(np.int8)
    return (q * s).astype(np.float32).reshape(rows, cols)


def _hy41_should_quantize(entry: _StEntry) -> bool:
    return (
        entry.dtype == "BF16"
        and len(entry.shape) == 2
        and entry.shape[1] % 32 == 0
        and not entry.name.endswith(_HY41_KEEP)
    )


def verify_hy41_dfly21_q8(path: str | os.PathLike[str]) -> bool:
    """Validate a Hy4.1 DFly2.1 Q8_0 safetensors file's structural contract."""
    try:
        st = _read_safetensors_header(path)
    except Exception as exc:
        raise ValueError(f"invalid Hy4.1 Q8_0 safetensors: {exc}") from exc
    if st.metadata.get("quant") != _QUANT_METADATA:
        raise ValueError(
            f"{st.path}: missing or wrong 'quant' metadata "
            f"(got {st.metadata.get('quant')!r})"
        )
    cursor = 0
    for entry in sorted(st.entries.values(), key=lambda item: item.start):
        if entry.start != cursor:
            raise ValueError(f"{st.path}: gap or overlap at {entry.name}")
        cursor = entry.end
        if entry.dtype == "U8":
            if len(entry.shape) != 2 or entry.shape[1] % 34 != 0:
                raise ValueError(
                    f"{st.path}: invalid Q8_0 shape {entry.shape} for {entry.name}"
                )
        elif entry.dtype not in _DTYPE_SIZES:
            raise ValueError(f"{st.path}: unsupported dtype {entry.dtype} for {entry.name}")
    if cursor != st.payload_size:
        raise ValueError(f"{st.path}: trailing data after last tensor")
    return True


def repack_hy41_dfly21_q8(
    src_safetensors: str | os.PathLike[str],
    dst_q8_safetensors: str | os.PathLike[str],
    *,
    dst_bf16_safetensors: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Repack a Hy4.1 DFly2.1 BF16 checkpoint into ggml Q8_0 format.

    Quantization and header construction match ``hy41_dfly_q8.py`` byte for
    byte: every eligible BF16 2D matrix whose column count is a multiple of 32
    becomes a ``U8 [rows, cols/32*34]`` tensor, and every other tensor is copied
    verbatim.
    """
    src = Path(src_safetensors)
    dst = Path(dst_q8_safetensors)
    st = _read_safetensors_header(src)
    mm = _open_payload(st)

    names = sorted(st.entries, key=lambda k: st.entries[k].start)
    new_entries: list[tuple[str, dict[str, Any]]] = []
    cursor = 0
    quantized = 0
    for name in names:
        entry = st.entries[name]
        if _hy41_should_quantize(entry):
            rows, cols = entry.shape
            size = rows * (cols // 32) * 34
            spec = {"dtype": "U8", "shape": [rows, cols // 32 * 34], "data_offsets": [cursor, cursor + size]}
            quantized += 1
        else:
            size = entry.nbytes
            spec = {"dtype": entry.dtype, "shape": list(entry.shape), "data_offsets": [cursor, cursor + size]}
        cursor += size
        new_entries.append((name, spec))

    metadata = {**st.metadata, "quant": _QUANT_METADATA}
    header_obj = {"__metadata__": metadata, **{name: spec for name, spec in new_entries}}
    head = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    head += b" " * (-len(head) % 8)

    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dst.open("wb") as out:
            out.write(struct.pack("<Q", len(head)))
            out.write(head)
            for name in names:
                entry = st.entries[name]
                if not _hy41_should_quantize(entry):
                    if mm is not None and entry.nbytes:
                        out.write(memoryview(mm[entry.start : entry.end]))
                    continue
                rows, cols = entry.shape
                for row_start in range(0, rows, 1024):
                    width = min(1024, rows - row_start)
                    byte_start = entry.start + row_start * cols * 2
                    byte_end = entry.start + (row_start + width) * cols * 2
                    raw = b"" if mm is None else bytes(mm[byte_start:byte_end])
                    bf = _bf16_bytes_to_f32(raw).reshape(width, cols)
                    out.write(pack_q8_0_matrix(bf).tobytes())
        if dst_bf16_safetensors is not None:
            bf16_dst = Path(dst_bf16_safetensors)
            bf16_dst.parent.mkdir(parents=True, exist_ok=True)
            if bf16_dst.resolve() != src.resolve():
                shutil.copyfile(src, bf16_dst)
    finally:
        _close_payload(mm)
    return {
        "status": "ok",
        "format": "hy41_dfly21_q8",
        "dst": str(dst),
        "tensors": len(names),
        "quantized": quantized,
    }


# ---------------------------------------------------------------------------
# DS4.1 DSpark 23-plane overlay
# ---------------------------------------------------------------------------

_DS41_OVERLAY_PLANES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("mtp.0.main_proj.weight", "F8_E4M3", (5120, 15360)),
    ("mtp.0.main_proj.scale", "F8_E8M0", (160, 480)),
    ("mtp.0.main_norm.weight", "BF16", (5120,)),
    ("mtp.2.norm.weight", "BF16", (5120,)),
    ("mtp.2.confidence_head.proj.weight", "BF16", (1, 5376)),
    ("mtp.0.attn.wq_a.weight", "F8_E4M3", (1280, 5120)),
    ("mtp.0.attn.wq_a.scale", "F8_E8M0", (40, 160)),
    ("mtp.0.attn_norm.weight", "BF16", (5120,)),
    ("mtp.0.ffn_norm.weight", "BF16", (5120,)),
    ("mtp.0.attn.q_norm.weight", "BF16", (1280,)),
    ("mtp.0.attn.kv_norm.weight", "BF16", (512,)),
    ("mtp.1.attn.wq_a.weight", "F8_E4M3", (1280, 5120)),
    ("mtp.1.attn.wq_a.scale", "F8_E8M0", (40, 160)),
    ("mtp.1.attn_norm.weight", "BF16", (5120,)),
    ("mtp.1.ffn_norm.weight", "BF16", (5120,)),
    ("mtp.1.attn.q_norm.weight", "BF16", (1280,)),
    ("mtp.1.attn.kv_norm.weight", "BF16", (512,)),
    ("mtp.2.attn.wq_a.weight", "F8_E4M3", (1280, 5120)),
    ("mtp.2.attn.wq_a.scale", "F8_E8M0", (40, 160)),
    ("mtp.2.attn_norm.weight", "BF16", (5120,)),
    ("mtp.2.ffn_norm.weight", "BF16", (5120,)),
    ("mtp.2.attn.q_norm.weight", "BF16", (1280,)),
    ("mtp.2.attn.kv_norm.weight", "BF16", (512,)),
)

_DS41_OVERLAY_SPEC: dict[str, tuple[str, tuple[int, ...]]] = {
    name: (dtype, shape) for name, dtype, shape in _DS41_OVERLAY_PLANES
}

_DS41_PROJECTIONS: tuple[tuple[str, int, int], ...] = (
    ("mtp.0.main_proj", 5120, 15360),
    ("mtp.0.attn.wq_a", 1280, 5120),
    ("mtp.1.attn.wq_a", 1280, 5120),
    ("mtp.2.attn.wq_a", 1280, 5120),
)


def _find_source_entry(st: _StFile, wanted: str) -> _StEntry:
    if wanted in st.entries:
        return st.entries[wanted]
    candidates = [
        name
        for name in st.entries
        if name == wanted or name.endswith("." + wanted) or name.endswith("/" + wanted)
    ]
    if len(candidates) == 1:
        return st.entries[candidates[0]]
    if len(candidates) > 1:
        raise ValueError(f"{st.path}: ambiguous source key for {wanted!r}: {candidates}")
    raise ValueError(f"{st.path}: missing required tensor {wanted!r}")


def _overlay_plane_nbytes(dtype: str, shape: Sequence[int]) -> int:
    if dtype == "BF16":
        return _numel(shape) * 2
    if dtype in ("F8_E4M3", "F8_E8M0"):
        return _numel(shape)
    raise ValueError(f"unsupported overlay dtype {dtype!r}")


def _source_row_chunk(
    entry: _StEntry,
    mm: np.memmap | None,
    *,
    row_start: int,
    row_end: int,
    cols: int,
) -> torch.Tensor:
    nrows = row_end - row_start
    item_size = _DTYPE_SIZES[entry.dtype]
    offset = entry.start + row_start * cols * item_size
    count = nrows * cols * item_size
    raw = b"" if mm is None else bytes(mm[offset : offset + count])
    if entry.dtype == "BF16":
        arr = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif entry.dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
    elif entry.dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif entry.dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8").astype(np.float32)
    else:
        raise ValueError(f"unsupported projection source dtype {entry.dtype!r}")
    return torch.from_numpy(np.ascontiguousarray(arr).reshape(nrows, cols))


def repack_ds41_dspark_overlay(
    src_safetensors: str | os.PathLike[str],
    dst_overlay_safetensors: str | os.PathLike[str],
) -> dict[str, Any]:
    """Repack DeepSeek-V4.1-Flash DSpark draft planes into the 23-plane overlay.

    Projections are quantized with TorchSpec's exact DeepSeek FP8 32x32 codec
    (``encode_mx(..., "deepseek_fp8", scale_policy="ceil_pow2")``) and all
    norms/confidence planes remain BF16.  The output layout satisfies
    ``core/ds41_dspark_draft_overlay.hpp``.
    """
    from torchspec.models.ops.mx import encode_mx

    src = Path(src_safetensors)
    dst = Path(dst_overlay_safetensors)
    st = _read_safetensors_header(src)
    mm = _open_payload(st)

    # Resolve and validate every source tensor before creating the output.
    projection_sources: dict[str, _StEntry] = {}
    for base, rows, cols in _DS41_PROJECTIONS:
        entry = _find_source_entry(st, base + ".weight")
        if tuple(entry.shape) != (rows, cols):
            raise ValueError(
                f"{src}: {base}.weight has shape {entry.shape}, expected {(rows, cols)}"
            )
        projection_sources[base] = entry
    bf16_sources: dict[str, _StEntry] = {}
    for name, dtype, shape in _DS41_OVERLAY_PLANES:
        if dtype != "BF16":
            continue
        entry = _find_source_entry(st, name)
        if _numel(entry.shape) != _numel(shape):
            raise ValueError(
                f"{src}: {name} has shape {entry.shape}, expected {shape} or same element count"
            )
        if entry.dtype not in ("BF16", "F16", "F32", "F64"):
            raise ValueError(f"{src}: {name} has unsupported dtype {entry.dtype}")
        bf16_sources[name] = entry

    header_entries = [
        (name, dtype, shape, _overlay_plane_nbytes(dtype, shape))
        for name, dtype, shape in _DS41_OVERLAY_PLANES
    ]
    header = _build_header(header_entries)
    if len(header) > (1 << 20):
        raise ValueError("overlay safetensors header exceeds 1 MiB limit")

    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dst.open("wb") as out:
            _write_header(out, header)
            # Emit payloads in the exact header entry order.  For a projection,
            # its weight plane is followed immediately by its scale plane.
            for name, dtype, shape in _DS41_OVERLAY_PLANES:
                if dtype == "BF16":
                    entry = bf16_sources[name]
                    if entry.dtype == "BF16":
                        out.write(b"" if mm is None else bytes(mm[entry.start : entry.end]))
                    else:
                        values = _load_source_f32(st, mm, entry)
                        out.write(_f32_to_bf16_bytes(values.reshape(shape)))
                    continue
                if dtype == "F8_E8M0":
                    # Scales are written together with their matching weight.
                    continue
                if dtype != "F8_E4M3":
                    raise ValueError(f"unsupported overlay plane dtype {dtype}")
                base = name[: -len(".weight")]
                matches = [p for p in _DS41_PROJECTIONS if p[0] == base]
                if not matches:
                    raise ValueError(f"internal error: no projection definition for {name}")
                _, rows, cols = matches[0]
                entry = projection_sources[base]
                scales_buf = bytearray()
                # Fixed overlay dimensions are multiples of 32; chunking rows
                # in multiples of 32 preserves encode_mx block results exactly.
                for row_start in range(0, rows, 256):
                    row_end = min(rows, row_start + 256)
                    chunk = _source_row_chunk(
                        entry, mm, row_start=row_start, row_end=row_end, cols=cols
                    )
                    codes, scales = encode_mx(
                        chunk, "deepseek_fp8", scale_policy="ceil_pow2"
                    )
                    out.write(codes.numpy().tobytes())
                    scales_buf.extend(scales.numpy().tobytes())
                expected_scale_bytes = _overlay_plane_nbytes(
                    "F8_E8M0", _DS41_OVERLAY_SPEC[name.replace(".weight", ".scale")][1]
                )
                if len(scales_buf) != expected_scale_bytes:
                    raise RuntimeError(
                        f"internal scale size mismatch for {base}: "
                        f"{len(scales_buf)} != {expected_scale_bytes}"
                    )
                out.write(scales_buf)
    finally:
        _close_payload(mm)

    verify_ds41_dspark_overlay(dst)
    return {
        "status": "ok",
        "format": "ds41_dspark_overlay",
        "dst": str(dst),
        "planes": len(_DS41_OVERLAY_PLANES),
    }


def verify_ds41_dspark_overlay(path: str | os.PathLike[str]) -> bool:
    """Strictly validate the 23-plane DeepSeek-V4.1-Flash DSpark overlay.

    Raises ``ValueError`` when the header, tensor set, dtypes, shapes, sizes, or
    dense payload layout does not match ``core/ds41_dspark_draft_overlay.hpp``.
    Returns ``True`` for a valid file.
    """
    p = Path(path)
    try:
        st = _read_safetensors_header(p)
    except Exception as exc:
        raise ValueError(f"{p}: invalid DS4.1 DSpark overlay: {exc}") from exc
    if st.file_size < 8:
        raise ValueError(f"{p}: overlay file too small")
    with p.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{p}: truncated overlay header")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > (1 << 20):
            raise ValueError(f"{p}: invalid overlay header length {header_len}")
        first = stream.read(1)
        if first != b"{":
            raise ValueError(f"{p}: overlay header must start with '{{'")

    expected_names = set(_DS41_OVERLAY_SPEC)
    actual_names = set(st.entries)
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise ValueError(
            f"{p}: overlay tensor set mismatch; missing={missing} extra={extra}"
        )
    if len(st.entries) != 23:
        raise ValueError(f"{p}: overlay must have exactly 23 planes, got {len(st.entries)}")
    if "__metadata__" in st.header:
        # The C++ overlay reader skips metadata, but a metadata member must be
        # an object and must not hide extra non-tensor entries.
        if not isinstance(st.header["__metadata__"], dict):
            raise ValueError(f"{p}: malformed overlay __metadata__")

    for name, (dtype, shape) in _DS41_OVERLAY_SPEC.items():
        spec = st.header.get(name)
        if not isinstance(spec, dict) or set(spec.keys()) != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            raise ValueError(
                f"{p}: {name} entry must have exactly dtype, shape, data_offsets"
            )
        entry = st.entries[name]
        if entry.dtype != dtype:
            raise ValueError(f"{p}: {name} dtype {entry.dtype!r} != required {dtype!r}")
        if entry.shape != shape:
            raise ValueError(f"{p}: {name} shape {entry.shape} != required {shape}")
        expected_bytes = _overlay_plane_nbytes(dtype, shape)
        if entry.nbytes != expected_bytes:
            raise ValueError(
                f"{p}: {name} has {entry.nbytes} bytes, expected {expected_bytes}"
            )

    cursor = 0
    for entry in sorted(st.entries.values(), key=lambda item: item.start):
        if entry.start != cursor:
            raise ValueError(f"{p}: gap or overlap at {entry.name}")
        cursor = entry.end
    if cursor != st.payload_size:
        raise ValueError(f"{p}: trailing overlay data ({st.payload_size - cursor} bytes)")
    return True


# ---------------------------------------------------------------------------
# DFlash2 serving export and generic MTP safetensors export
# ---------------------------------------------------------------------------


def _resolve_checkpoint_dir(checkpoint: str | os.PathLike[str]) -> tuple[Path, Path]:
    src = Path(checkpoint)
    if src.is_file():
        return src.parent, src
    if not src.is_dir():
        raise FileNotFoundError(f"checkpoint not found: {src}")
    for name in (
        "model.safetensors",
        "pytorch_model.safetensors",
        "pytorch_model.bin",
        "model.pt",
        "pytorch_model.pt",
    ):
        candidate = src / name
        if candidate.is_file():
            return src, candidate
    for pattern in ("*.safetensors", "*.bin", "*.pt"):
        files = sorted(p for p in src.glob(pattern) if p.is_file())
        if len(files) == 1:
            return src, files[0]
        if files:
            # Directory sentinel: _load_state_dict_any merges all shards/files.
            return src, src
    raise FileNotFoundError(f"no model weights found in {src}")


def _unwrap_state_dict(obj: Any) -> dict[str, torch.Tensor]:
    if isinstance(obj, Mapping):
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return {str(k): v for k, v in obj.items()}
        for key in ("state_dict", "model", "draft_model", "module"):
            nested = obj.get(key)
            if isinstance(nested, Mapping):
                try:
                    return _unwrap_state_dict(nested)
                except ValueError:
                    pass
    raise ValueError("checkpoint file does not contain a tensor state_dict")


def _load_state_dict_any(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    if path.is_dir():
        merged: dict[str, torch.Tensor] = {}
        shards = sorted(p for p in path.glob("*.safetensors") if p.is_file())
        if shards:
            for shard in shards:
                merged.update(load_file(str(shard), device="cpu"))
            return merged
        for pattern in ("*.bin", "*.pt", "*.pth"):
            files = sorted(p for p in path.glob(pattern) if p.is_file())
            if files:
                for file in files:
                    merged.update(
                        _unwrap_state_dict(
                            torch.load(file, map_location="cpu", weights_only=True)
                        )
                    )
                return merged
        raise FileNotFoundError(f"no model weights found in {path}")
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    return _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))


def repack_dflash2_serving(
    checkpoint_dir: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
    *,
    quant: str = "none",
) -> dict[str, Any]:
    """Export a TorchSpec DFlash2 training checkpoint into serving format.

    The output directory contains ``config.json`` and ``model.safetensors`` with
    keys remapped by :func:`dflash2_state_dict_for_serving` and configuration
    normalized by :func:`dflash2_config_for_serving`.
    """
    if quant not in (None, "none", "bf16"):
        raise ValueError(
            f"unsupported DFlash2 serving quantization {quant!r}; expected 'none'"
        )
    from torchspec.models.draft.dflash2 import (
        dflash2_config_for_serving,
        dflash2_state_dict_for_serving,
    )
    from safetensors.torch import save_file

    config_root, model_path = _resolve_checkpoint_dir(checkpoint_dir)
    config_path = config_root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"DFlash2 config not found: {config_path}")
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    serving_config = dflash2_config_for_serving(raw_config)

    state_dict = _load_state_dict_any(model_path)
    serving_state = dflash2_state_dict_for_serving(state_dict)
    clean_state = {
        key: value.detach().cpu().contiguous()
        for key, value in serving_state.items()
    }

    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.json").write_text(
        json.dumps(serving_config, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    save_file(
        clean_state,
        str(dst / "model.safetensors"),
        metadata={"format": "pt", "quant": str(quant or "none")},
    )
    return {
        "status": "ok",
        "format": "dflash2_serving",
        "dst": str(dst),
        "tensors": len(clean_state),
        "quant": str(quant or "none"),
    }


def _repack_mtp_safetensors(
    src_path: str | os.PathLike[str],
    dst_path: str | os.PathLike[str],
) -> dict[str, Any]:
    from safetensors.torch import save_file

    config_root, model_path = _resolve_checkpoint_dir(src_path)
    state = _load_state_dict_any(model_path)
    clean = {key: value.detach().cpu().contiguous() for key, value in state.items()}
    dst = Path(dst_path)
    if dst.suffix == ".safetensors" or (dst.exists() and dst.is_file()):
        dst.parent.mkdir(parents=True, exist_ok=True)
        save_file(clean, str(dst), metadata={"format": "pt", "algorithm": "mtp"})
        return {
            "status": "ok",
            "format": "mtp_safetensors",
            "dst": str(dst),
            "tensors": len(clean),
        }

    dst.mkdir(parents=True, exist_ok=True)
    save_file(clean, str(dst / "model.safetensors"), metadata={"format": "pt", "algorithm": "mtp"})
    for name in ("config.json", "train_config.json"):
        source = config_root / name
        if source.is_file():
            shutil.copyfile(source, dst / name)
    return {
        "status": "ok",
        "format": "mtp_safetensors",
        "dst": str(dst),
        "tensors": len(clean),
    }


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def repack_checkpoint(
    fmt: str,
    src_path: str | os.PathLike[str],
    dst_path: str | os.PathLike[str],
    **kwargs: Any,
) -> dict[str, Any]:
    """Dispatch a checkpoint repack by deployed VegaJet format name."""
    name = str(fmt).strip().lower()
    verify = bool(kwargs.pop("verify", False))
    if name in ("hy41_dfly21_q8", "hy41_dfly_q8", "hy41_q8"):
        dst_bf16 = kwargs.pop("dst_bf16_safetensors", None)
        src = Path(src_path)
        if src.is_dir():
            _, model_path = _resolve_checkpoint_dir(src)
            src = model_path
        result = repack_hy41_dfly21_q8(
            src, dst_path, dst_bf16_safetensors=dst_bf16
        )
        if verify:
            verify_hy41_dfly21_q8(dst_path)
        return result
    if name in ("ds41_dspark_overlay", "ds41_overlay", "ds41"):
        result = repack_ds41_dspark_overlay(src_path, dst_path)
        if verify:
            verify_ds41_dspark_overlay(dst_path)
        return result
    if name in ("dflash2_serving", "dflash2"):
        quant = kwargs.pop("quant", "none")
        result = repack_dflash2_serving(src_path, dst_path, quant=quant)
        if verify:
            dst = Path(dst_path)
            if not (dst / "config.json").is_file() or not (dst / "model.safetensors").is_file():
                raise ValueError(f"{dst}: incomplete DFlash2 serving export")
            _read_safetensors_header(dst / "model.safetensors")
        return result
    if name in ("mtp_safetensors", "mtp"):
        result = _repack_mtp_safetensors(src_path, dst_path)
        if verify:
            dst = Path(dst_path)
            model = dst if dst.is_file() or dst.suffix == ".safetensors" else dst / "model.safetensors"
            _read_safetensors_header(model)
        return result
    raise ValueError(
        f"Unknown VegaJet repack format {fmt!r}; expected one of "
        "'hy41_dfly21_q8', 'ds41_dspark_overlay', 'dflash2_serving', 'mtp_safetensors'"
    )


# ---------------------------------------------------------------------------
# Cloud-burst remote bundle helpers
# ---------------------------------------------------------------------------


def _train_config_bytes(train_config_json: Any) -> bytes:
    if isinstance(train_config_json, Mapping):
        return (json.dumps(train_config_json, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if isinstance(train_config_json, (str, os.PathLike)):
        path = Path(train_config_json)
        if path.is_file():
            return path.read_bytes()
        if isinstance(train_config_json, str):
            # Allow a JSON string directly, while still validating it.
            try:
                parsed = json.loads(train_config_json)
            except json.JSONDecodeError as exc:
                raise FileNotFoundError(f"train config not found: {path}") from exc
            return (json.dumps(parsed, indent=2, sort_keys=True) + "\n").encode("utf-8")
    raise TypeError("train_config_json must be a JSON file path, JSON string, or mapping")


def export_remote_bundle(
    dataset_dir: str | os.PathLike[str],
    train_config_json: Any,
    out_tar_gz: str | os.PathLike[str],
) -> Path:
    """Export an OfflineDataset plus training config as a portable ``.tar.gz``.

    Archive entries are placed at the root (``dataset.json``,
    ``manifest.jsonl``, ``samples/...`` and ``train_config.json``) so extracting
    the bundle into a directory recreates a directly loadable dataset.
    """
    dataset_root = Path(dataset_dir)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {dataset_root}")
    if not (dataset_root / "dataset.json").is_file():
        raise ValueError(f"{dataset_root}: missing dataset.json")
    out = Path(out_tar_gz)
    out.parent.mkdir(parents=True, exist_ok=True)
    config_bytes = _train_config_bytes(train_config_json)

    with tempfile.NamedTemporaryFile(dir=out.parent, prefix=f".{out.name}.", delete=False) as tmp:
        temp_name = tmp.name
    try:
        with tarfile.open(temp_name, "w:gz") as archive:
            for path in sorted(dataset_root.rglob("*")):
                if not path.is_file():
                    continue
                arcname = path.relative_to(dataset_root).as_posix()
                archive.add(path, arcname=arcname, recursive=False)
            info = tarfile.TarInfo(name="train_config.json")
            info.size = len(config_bytes)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(config_bytes))
        os.replace(temp_name, out)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return out


def _safe_extract_tar(archive_path: Path, dst: Path) -> None:
    root = dst.resolve()
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            raw_name = member.name
            if not raw_name or raw_name.startswith("/"):
                raise ValueError(f"{archive_path}: unsafe absolute archive path {raw_name!r}")
            parts = Path(raw_name).parts
            if any(part == ".." for part in parts):
                raise ValueError(f"{archive_path}: unsafe parent traversal {raw_name!r}")
            target = (root / raw_name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"{archive_path}: archive path escapes destination")
            if member.issym() or member.islnk():
                raise ValueError(f"{archive_path}: links are not allowed in remote bundles")
            archive.extract(member, root, set_attrs=False, filter="data")


def import_remote_checkpoint(
    bundle_or_ckpt: str | os.PathLike[str],
    dst_dir: str | os.PathLike[str],
) -> Path:
    """Import a remote bundle, checkpoint directory, or safetensors file.

    Returns the destination directory.  For a normal exported bundle,
    ``OfflineDataset(dst_dir)`` loads the restored dataset directly and the
    training configuration is at ``dst_dir / "train_config.json"``.
    """
    src = Path(bundle_or_ckpt)
    dst = Path(dst_dir)
    if not src.exists():
        raise FileNotFoundError(f"remote artifact not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        for path in sorted(src.rglob("*")):
            rel = path.relative_to(src)
            target = dst / rel
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif path.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        return dst

    if tarfile.is_tarfile(src):
        _safe_extract_tar(src, dst)
        return dst

    target_name = src.name
    if src.suffix == ".safetensors" and src.name != "model.safetensors":
        target_name = "model.safetensors"
        if not (dst / "config.json").is_file():
            sibling = src.parent / "config.json"
            if sibling.is_file():
                shutil.copyfile(sibling, dst / "config.json")
    shutil.copyfile(src, dst / target_name)
    return dst


__all__ = [
    "pack_q8_0_matrix",
    "unpack_q8_0_matrix",
    "repack_hy41_dfly21_q8",
    "verify_hy41_dfly21_q8",
    "repack_ds41_dspark_overlay",
    "verify_ds41_dspark_overlay",
    "repack_dflash2_serving",
    "repack_checkpoint",
    "export_remote_bundle",
    "import_remote_checkpoint",
]
