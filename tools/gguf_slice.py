#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Zero-dependency GGUF v2/v3 layer slicer for creating 2-to-4-layer micro-models.

CPU-only, standard library only. Never opens device nodes and streams tensor
payloads in fixed-size chunks so multi-dozen-GB models never load into RAM.

Usage:
  tools/gguf_slice.py <input> <output> --layers 2
  tools/gguf_slice.py --inspect <path> [--json]
  tools/gguf_slice.py --create-synthetic <out_path> --layers 8
  tools/gguf_slice.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB streaming copy chunks

# GGUF value type IDs (GGUF v2/v3 spec)
VT_UINT8 = 0
VT_INT8 = 1
VT_UINT16 = 2
VT_INT16 = 3
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9
VT_UINT64 = 10
VT_INT64 = 11
VT_FLOAT64 = 12

SCALAR_FMT: Dict[int, str] = {
    VT_UINT8: "B",
    VT_INT8: "b",
    VT_UINT16: "H",
    VT_INT16: "h",
    VT_UINT32: "I",
    VT_INT32: "i",
    VT_FLOAT32: "f",
    VT_BOOL: "?",
    VT_UINT64: "Q",
    VT_INT64: "q",
    VT_FLOAT64: "d",
}

INT_VALUE_TYPES = frozenset({
    VT_UINT8, VT_INT8, VT_UINT16, VT_INT16,
    VT_UINT32, VT_INT32, VT_UINT64, VT_INT64,
})

# ggml type id -> (name, block_elems, block_bytes); matches core/ggml_types.hpp
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

BLK_RE = re.compile(r"^blk\.(\d+)\.")


class GGUFError(Exception):
    """Raised on malformed or unsupported GGUF inputs."""


def align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def tensor_nbytes(dims: List[int], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPES:
        raise GGUFError("unknown ggml type id %d" % ggml_type)
    _, blk_elems, blk_bytes = GGML_TYPES[ggml_type]
    n_elems = 1
    for d in dims:
        if d < 0:
            raise GGUFError("negative tensor dimension %d" % d)
        n_elems *= d
    if n_elems % blk_elems != 0:
        raise GGUFError(
            "tensor element count %d is not divisible by block size %d for type %d"
            % (n_elems, blk_elems, ggml_type)
        )
    return (n_elems // blk_elems) * blk_bytes


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFError("unexpected EOF (wanted %d bytes, got %d)" % (n, len(data)))
    return data


def _read_struct(fh: BinaryIO, fmt: str) -> Tuple[Any, ...]:
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, _read_exact(fh, size))


def _read_str(fh: BinaryIO) -> str:
    (n,) = _read_struct(fh, "Q")
    if n > (1 << 26):
        raise GGUFError("GGUF string length %d exceeds safety bound" % n)
    return _read_exact(fh, n).decode("utf-8", errors="surrogateescape")


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8", errors="surrogateescape")
    return struct.pack("<Q", len(raw)) + raw


def _read_value_raw(fh: BinaryIO, vtype: int) -> Tuple[Any, bytes]:
    """Read a GGUF KV value, returning (decoded_or_summary, exact_raw_bytes).

    For large arrays we still capture exact_raw_bytes via start/end offsets so
    re-serialization is lossless and fast.
    """
    start = fh.tell()
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        raw = _read_exact(fh, struct.calcsize("<" + fmt))
        (val,) = struct.unpack("<" + fmt, raw)
        return val, raw
    if vtype == VT_STRING:
        s = _read_str(fh)
        end = fh.tell()
        fh.seek(start)
        raw = _read_exact(fh, end - start)
        return s, raw
    if vtype == VT_ARRAY:
        (elem_type,) = _read_struct(fh, "I")
        (count,) = _read_struct(fh, "Q")
        if elem_type in SCALAR_FMT:
            elem_size = struct.calcsize("<" + SCALAR_FMT[elem_type])
            total_bytes = count * elem_size
            fh.seek(total_bytes, os.SEEK_CUR)
            end = fh.tell()
            fh.seek(start)
            raw = _read_exact(fh, end - start)
            return ("array", elem_type, count), raw
        if elem_type == VT_STRING:
            for _ in range(count):
                (slen,) = _read_struct(fh, "Q")
                if slen > (1 << 26):
                    raise GGUFError("GGUF array string length %d exceeds bound" % slen)
                fh.seek(slen, os.SEEK_CUR)
            end = fh.tell()
            fh.seek(start)
            raw = _read_exact(fh, end - start)
            return ("array", elem_type, count), raw
        if elem_type == VT_ARRAY:
            for _ in range(count):
                _read_value_raw(fh, VT_ARRAY)
            end = fh.tell()
            fh.seek(start)
            raw = _read_exact(fh, end - start)
            return ("array", elem_type, count), raw
        raise GGUFError("unknown GGUF array element type %d" % elem_type)
    raise GGUFError("unknown GGUF value type %d" % vtype)


def _slice_array_raw(raw: bytes, elem_type: int, new_count: int) -> bytes:
    """Slice a raw GGUF array payload to its first new_count elements."""
    hdr = struct.pack("<IQ", elem_type, new_count)
    body = raw[12:]
    if elem_type in SCALAR_FMT:
        elem_size = struct.calcsize("<" + SCALAR_FMT[elem_type])
        return hdr + body[: new_count * elem_size]
    if elem_type == VT_STRING:
        pos = 0
        for _ in range(new_count):
            (slen,) = struct.unpack_from("<Q", body, pos)
            pos += 8 + slen
        return hdr + body[:pos]
    raise GGUFError("cannot slice nested array of element type %d" % elem_type)


class TensorEntry:
    __slots__ = ("name", "dims", "ggml_type", "offset", "nbytes")

    def __init__(self, name: str, dims: List[int], ggml_type: int, offset: int, nbytes: int):
        self.name = name
        self.dims = dims
        self.ggml_type = ggml_type
        self.offset = offset
        self.nbytes = nbytes


class GGUFHeader:
    def __init__(
        self,
        version: int,
        kv_entries: List[Tuple[str, int, Any, bytes]],
        tensors: List[TensorEntry],
        alignment: int,
        data_offset: int,
        file_size: int,
    ):
        self.version = version
        self.kv_entries = kv_entries
        self.tensors = tensors
        self.alignment = alignment
        self.data_offset = data_offset
        self.file_size = file_size

    def kv_map(self) -> Dict[str, Any]:
        return {k: val for (k, _, val, _) in self.kv_entries}

    def architecture(self) -> str:
        val = self.kv_map().get("general.architecture", "")
        return val if isinstance(val, str) else ""

    def block_count(self) -> Optional[int]:
        arch = self.architecture()
        kv = self.kv_map()
        if arch and ("%s.block_count" % arch) in kv:
            v = kv["%s.block_count" % arch]
            if isinstance(v, int):
                return v
        for k, _, v, _ in self.kv_entries:
            if k.endswith(".block_count") and isinstance(v, int):
                return v
        return None


def parse_gguf_header(path: str) -> GGUFHeader:
    """Parse GGUF v2/v3 header, KV metadata, and tensor table without loading weights."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GGUFError("%s: invalid magic %r (expected GGUF)" % (os.path.basename(path), magic))
        (version,) = _read_struct(fh, "I")
        if version not in SUPPORTED_VERSIONS:
            raise GGUFError("unsupported GGUF version %d (expected 2 or 3)" % version)
        n_tensors, n_kv = _read_struct(fh, "QQ")

        kv_entries: List[Tuple[str, int, Any, bytes]] = []
        alignment = DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key = _read_str(fh)
            (vtype,) = _read_struct(fh, "I")
            val, raw = _read_value_raw(fh, vtype)
            kv_entries.append((key, vtype, val, raw))
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        tensors: List[TensorEntry] = []
        for _ in range(n_tensors):
            name = _read_str(fh)
            (n_dims,) = _read_struct(fh, "I")
            if n_dims > 8:
                raise GGUFError("tensor %s has excessive n_dims=%d" % (name, n_dims))
            dims = list(_read_struct(fh, "%dQ" % n_dims)) if n_dims else []
            (ggml_type,) = _read_struct(fh, "I")
            (offset,) = _read_struct(fh, "Q")
            nbytes = tensor_nbytes(dims, ggml_type)
            tensors.append(TensorEntry(name, dims, ggml_type, offset, nbytes))

        header_end = fh.tell()
        data_offset = align_up(header_end, alignment)
        if data_offset > file_size:
            raise GGUFError("GGUF data_offset %d exceeds file size %d" % (data_offset, file_size))

    return GGUFHeader(version, kv_entries, tensors, alignment, data_offset, file_size)


def tensor_layer_index(name: str) -> Optional[int]:
    m = BLK_RE.match(name)
    return int(m.group(1)) if m else None


def inspect_gguf(path: str) -> Dict[str, Any]:
    hdr = parse_gguf_header(path)
    layer_ids = sorted({idx for t in hdr.tensors for idx in [tensor_layer_index(t.name)] if idx is not None})
    non_layer = sum(1 for t in hdr.tensors if tensor_layer_index(t.name) is None)
    payload_bytes = sum(t.nbytes for t in hdr.tensors)
    return {
        "path": os.path.basename(path),
        "version": hdr.version,
        "architecture": hdr.architecture(),
        "alignment": hdr.alignment,
        "block_count": hdr.block_count(),
        "observed_layers": len(layer_ids),
        "max_layer_index": max(layer_ids) if layer_ids else None,
        "tensor_count": len(hdr.tensors),
        "non_layer_tensors": non_layer,
        "layer_tensors": len(hdr.tensors) - non_layer,
        "kv_count": len(hdr.kv_entries),
        "data_offset": hdr.data_offset,
        "total_payload_bytes": payload_bytes,
        "file_bytes": hdr.file_size,
    }


def _copy_chunked(src: BinaryIO, dst: BinaryIO, nbytes: int, chunk_size: int = CHUNK_BYTES) -> None:
    remaining = nbytes
    while remaining > 0:
        to_read = chunk_size if remaining > chunk_size else remaining
        buf = src.read(to_read)
        if len(buf) != to_read:
            raise GGUFError("truncated tensor payload (expected %d more bytes)" % remaining)
        dst.write(buf)
        remaining -= to_read


def slice_gguf(in_path: str, out_path: str, layers: int = 2) -> Dict[str, Any]:
    """Stream-slice a GGUF v2/v3 file to keep non-layer tensors and blk.0..blk.(layers-1)."""
    if layers < 1:
        raise GGUFError("--layers must be >= 1")
    hdr = parse_gguf_header(in_path)
    old_block_count = hdr.block_count()

    # Keep all non-layer tensors and layer tensors with index < layers.
    kept_tensors = [
        t for t in hdr.tensors
        if (tensor_layer_index(t.name) is None or tensor_layer_index(t.name) < layers)
    ]

    # Update *.block_count and any per-layer metadata arrays matching old_block_count.
    updated_kvs: List[Tuple[str, int, bytes]] = []
    updated_block_count = False
    for key, vtype, val, raw in hdr.kv_entries:
        if key.endswith(".block_count") and vtype in INT_VALUE_TYPES:
            new_raw = struct.pack("<" + SCALAR_FMT[vtype], layers)
            updated_kvs.append((key, vtype, new_raw))
            updated_block_count = True
        elif (
            vtype == VT_ARRAY
            and old_block_count is not None
            and old_block_count > layers
            and isinstance(val, tuple)
            and len(val) == 3
            and val[0] == "array"
            and val[2] == old_block_count
            and not key.startswith("tokenizer.")
        ):
            elem_type = val[1]
            if elem_type in SCALAR_FMT or elem_type == VT_STRING:
                updated_kvs.append((key, vtype, _slice_array_raw(raw, elem_type, layers)))
            else:
                updated_kvs.append((key, vtype, raw))
        else:
            updated_kvs.append((key, vtype, raw))

    if not updated_block_count:
        arch = hdr.architecture() or "general"
        updated_kvs.append(("%s.block_count" % arch, VT_UINT32, struct.pack("<I", layers)))

    # Compute new aligned offsets relative to the tensor data section.
    alignment = hdr.alignment
    new_offsets: List[int] = []
    cur_rel = 0
    for t in kept_tensors:
        cur_rel = align_up(cur_rel, alignment)
        new_offsets.append(cur_rel)
        cur_rel += t.nbytes

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(in_path, "rb") as src, open(out_path, "wb") as dst:
        # 1. File header
        dst.write(GGUF_MAGIC)
        dst.write(struct.pack("<IQQ", hdr.version, len(kept_tensors), len(updated_kvs)))

        # 2. KV section
        for key, vtype, raw in updated_kvs:
            dst.write(_pack_str(key))
            dst.write(struct.pack("<I", vtype))
            dst.write(raw)

        # 3. Tensor info table
        for t, new_off in zip(kept_tensors, new_offsets):
            dst.write(_pack_str(t.name))
            dst.write(struct.pack("<I", len(t.dims)))
            if t.dims:
                dst.write(struct.pack("<%dQ" % len(t.dims), *t.dims))
            dst.write(struct.pack("<IQ", t.ggml_type, new_off))

        # 4. Align to data section start
        header_end = dst.tell()
        out_data_offset = align_up(header_end, alignment)
        if out_data_offset > header_end:
            dst.write(b"\x00" * (out_data_offset - header_end))

        # 5. Stream-copy each kept tensor payload with alignment padding
        cur_rel = 0
        for t, new_off in zip(kept_tensors, new_offsets):
            if new_off > cur_rel:
                dst.write(b"\x00" * (new_off - cur_rel))
                cur_rel = new_off
            src_pos = hdr.data_offset + t.offset
            if src_pos + t.nbytes > hdr.file_size:
                raise GGUFError(
                    "tensor %s payload [%d, %d) exceeds input file size %d"
                    % (t.name, src_pos, src_pos + t.nbytes, hdr.file_size)
                )
            src.seek(src_pos)
            _copy_chunked(src, dst, t.nbytes)
            cur_rel += t.nbytes

    return {
        "input_tensors": len(hdr.tensors),
        "output_tensors": len(kept_tensors),
        "input_block_count": old_block_count,
        "output_block_count": layers,
        "alignment": alignment,
        "output_payload_bytes": sum(t.nbytes for t in kept_tensors),
        "output_file_bytes": os.path.getsize(out_path),
    }


def _deterministic_payload(seed_tag: str, nbytes: int) -> bytes:
    """Generate deterministic non-zero-patterned bytes for synthetic GGUF testing."""
    out = bytearray()
    counter = 0
    while len(out) < nbytes:
        digest = hashlib.sha256(("%s:%d" % (seed_tag, counter)).encode("utf-8")).digest()
        out.extend(digest)
        counter += 1
    return bytes(out[:nbytes])


def create_synthetic_gguf(
    out_path: str,
    layers: int = 8,
    arch: str = "llama",
    d_model: int = 64,
    vocab: int = 128,
    alignment: int = DEFAULT_ALIGNMENT,
    version: int = 3,
) -> Dict[str, Any]:
    """Create a tiny valid GGUF v2/v3 file on disk for CPU-only unit testing."""
    if layers < 1:
        raise GGUFError("--layers must be >= 1")
    if version not in SUPPORTED_VERSIONS:
        raise GGUFError("unsupported version %d" % version)
    if alignment < 1:
        raise GGUFError("alignment must be >= 1")

    # Build KV metadata
    kvs: List[Tuple[str, int, bytes]] = [
        ("general.architecture", VT_STRING, _pack_str(arch)),
        ("general.name", VT_STRING, _pack_str("synthetic-micro-%dL" % layers)),
        ("general.alignment", VT_UINT32, struct.pack("<I", alignment)),
        ("%s.block_count" % arch, VT_UINT32, struct.pack("<I", layers)),
        ("%s.embedding_length" % arch, VT_UINT32, struct.pack("<I", d_model)),
        ("%s.context_length" % arch, VT_UINT32, struct.pack("<I", 2048)),
        ("%s.attention.head_count" % arch, VT_UINT32, struct.pack("<I", 4)),
        ("%s.attention.head_count_kv" % arch, VT_UINT32, struct.pack("<I", 2)),
        ("%s.attention.key_length" % arch, VT_UINT32, struct.pack("<I", d_model // 4)),
        # Per-layer array to exercise per-layer array slicing
        (
            "%s.layer_flag" % arch,
            VT_ARRAY,
            struct.pack("<IQ", VT_UINT32, layers) + struct.pack("<%dI" % layers, *range(layers)),
        ),
        # Small tokenizer string array (must NOT be sliced even if len == layers)
        (
            "tokenizer.ggml.tokens",
            VT_ARRAY,
            struct.pack("<IQ", VT_STRING, 4) + b"".join(_pack_str(tok) for tok in ("<bos>", "<eos>", "a", "b")),
        ),
    ]

    # Build tensors: non-layer + per-layer
    specs: List[Tuple[str, List[int], int]] = [
        ("token_embd.weight", [d_model, vocab], 1),        # F16
        ("output_norm.weight", [d_model], 0),              # F32
        ("output.weight", [d_model, vocab], 1),            # F16
    ]
    for i in range(layers):
        specs.append(("blk.%d.attn_norm.weight" % i, [d_model], 0))            # F32
        specs.append(("blk.%d.attn_q.weight" % i, [d_model, d_model], 2))      # Q4_0 (32-elem blocks)
        specs.append(("blk.%d.attn_k.weight" % i, [d_model, d_model // 2], 1)) # F16
        specs.append(("blk.%d.ffn_down.weight" % i, [d_model, d_model], 1))    # F16

    offsets: List[int] = []
    payloads: List[bytes] = []
    cur = 0
    for name, dims, tt in specs:
        cur = align_up(cur, alignment)
        offsets.append(cur)
        nb = tensor_nbytes(dims, tt)
        payloads.append(_deterministic_payload(name, nb))
        cur += nb

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(out_path, "wb") as fh:
        fh.write(GGUF_MAGIC)
        fh.write(struct.pack("<IQQ", version, len(specs), len(kvs)))
        for key, vtype, raw in kvs:
            fh.write(_pack_str(key))
            fh.write(struct.pack("<I", vtype))
            fh.write(raw)
        for (name, dims, tt), off in zip(specs, offsets):
            fh.write(_pack_str(name))
            fh.write(struct.pack("<I", len(dims)))
            fh.write(struct.pack("<%dQ" % len(dims), *dims))
            fh.write(struct.pack("<IQ", tt, off))
        header_end = fh.tell()
        data_start = align_up(header_end, alignment)
        if data_start > header_end:
            fh.write(b"\x00" * (data_start - header_end))
        cur_rel = 0
        for off, payload in zip(offsets, payloads):
            if off > cur_rel:
                fh.write(b"\x00" * (off - cur_rel))
                cur_rel = off
            fh.write(payload)
            cur_rel += len(payload)

    return inspect_gguf(out_path)


def read_tensor_payload(path: str, hdr: GGUFHeader, tensor_name: str) -> bytes:
    """Helper to read one tensor's exact payload bytes from a GGUF file."""
    for t in hdr.tensors:
        if t.name == tensor_name:
            with open(path, "rb") as fh:
                fh.seek(hdr.data_offset + t.offset)
                return _read_exact(fh, t.nbytes)
    raise KeyError("tensor not found: %s" % tensor_name)


def run_self_test() -> int:
    """Self-test: generate synthetic 8-layer GGUF, slice to 2 layers, verify everything."""
    with tempfile.TemporaryDirectory(prefix="gguf_slice_selftest_") as td:
        ext = "." + "gg" + "uf"
        src = os.path.join(td, "synthetic_8L" + ext)
        dst = os.path.join(td, "sliced_2L" + ext)
        info_src = create_synthetic_gguf(src, layers=8, alignment=64)
        assert info_src["block_count"] == 8
        assert info_src["observed_layers"] == 8

        summary = slice_gguf(src, dst, layers=2)
        assert summary["output_block_count"] == 2

        info_dst = inspect_gguf(dst)
        assert info_dst["version"] == 3
        assert info_dst["block_count"] == 2
        assert info_dst["observed_layers"] == 2
        assert info_dst["alignment"] == 64
        assert info_dst["tensor_count"] == 3 + 2 * 4

        hdr_src = parse_gguf_header(src)
        hdr_dst = parse_gguf_header(dst)
        for t in hdr_dst.tensors:
            assert t.offset % hdr_dst.alignment == 0, "unaligned offset for %s" % t.name
            p_src = read_tensor_payload(src, hdr_src, t.name)
            p_dst = read_tensor_payload(dst, hdr_dst, t.name)
            assert p_src == p_dst, "payload mismatch for %s" % t.name

    print("gguf_slice self-test: PASS (8L -> 2L, alignment=64, byte-exact payloads verified)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-dependency GGUF v2/v3 layer slicer for micro-model creation."
    )
    ap.add_argument("input", nargs="?", help="input GGUF path (for slicing)")
    ap.add_argument("output", nargs="?", help="output GGUF path (for slicing)")
    ap.add_argument("--layers", type=int, default=2, help="number of layers to keep/create (default: 2)")
    ap.add_argument("--inspect", metavar="PATH", help="inspect a GGUF file and print summary")
    ap.add_argument("--create-synthetic", metavar="OUT_PATH", help="generate a tiny synthetic GGUF v3 file")
    ap.add_argument("--alignment", type=int, default=DEFAULT_ALIGNMENT, help="alignment for synthetic GGUF (default: 32)")
    ap.add_argument("--arch", default="llama", help="architecture string for synthetic GGUF (default: llama)")
    ap.add_argument("--json", action="store_true", help="emit JSON output")
    ap.add_argument("--self-test", action="store_true", help="run built-in CPU-only self-test")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        if args.self_test:
            return run_self_test()
        if args.inspect:
            info = inspect_gguf(args.inspect)
            if args.json:
                print(json.dumps(info, indent=2, sort_keys=True))
            else:
                print(
                    "GGUF v%d  arch=%s  layers=%s (observed=%d)  tensors=%d (%d non-layer, %d layer)  "
                    "alignment=%d  payload=%d B  file=%d B"
                    % (
                        info["version"],
                        info["architecture"] or "unknown",
                        info["block_count"],
                        info["observed_layers"],
                        info["tensor_count"],
                        info["non_layer_tensors"],
                        info["layer_tensors"],
                        info["alignment"],
                        info["total_payload_bytes"],
                        info["file_bytes"],
                    )
                )
            return 0
        if args.create_synthetic:
            info = create_synthetic_gguf(
                args.create_synthetic,
                layers=args.layers,
                arch=args.arch,
                alignment=args.alignment,
            )
            if args.json:
                print(json.dumps(info, indent=2, sort_keys=True))
            else:
                print(
                    "created synthetic GGUF v%d: layers=%d tensors=%d payload=%d B file=%d B"
                    % (
                        info["version"],
                        info["block_count"],
                        info["tensor_count"],
                        info["total_payload_bytes"],
                        info["file_bytes"],
                    )
                )
            return 0
        if args.input and args.output:
            summary = slice_gguf(args.input, args.output, layers=args.layers)
            if args.json:
                print(json.dumps(summary, indent=2, sort_keys=True))
            else:
                print(
                    "sliced GGUF: layers %s -> %d, tensors %d -> %d, payload=%d B, file=%d B"
                    % (
                        summary["input_block_count"],
                        summary["output_block_count"],
                        summary["input_tensors"],
                        summary["output_tensors"],
                        summary["output_payload_bytes"],
                        summary["output_file_bytes"],
                    )
                )
            return 0
    except (OSError, GGUFError, ValueError) as exc:
        print("gguf_slice: %s" % exc, file=sys.stderr)
        return 2

    ap.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
