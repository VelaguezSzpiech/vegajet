"""Universal VegaJet capture bridge for TorchSpec offline replay datasets.

The module understands the three zero-C++-change binary formats emitted by
VegaJet engines:

* ``VJHS`` v1 hidden-state dumps (``--dump-hidden FILE.vjhs``),
* ``ds41-dump-hidden/1`` uncompressed ``.npz`` dumps,
* ``VJLG`` v1 full-vocabulary logits dumps (``--dump-logits FILE.vjlg``).

It converts any mixture of them into a TorchSpec ``OfflineDataset`` using the
schema ``version: 1`` ``pt`` backend (``dataset.json`` + ``manifest.jsonl`` +
``samples/<sha1>.pt``).  It also contains helpers to build English-only
training corpora, ingest existing chat logs, capture completions from a live
OpenAI-compatible VegaJet HTTP endpoint, and create deterministic synthetic
datasets for CPU/GPU smoke tests.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import re
import struct
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from torchspec.offline.dataset import OfflineDataset

VJHS_MAGIC = b"VJHS"
VJLG_MAGIC = b"VJLG"
VJHS_HEADER = struct.Struct("<4s4I")
VJLG_HEADER = struct.Struct("<4s3I")

_CAPTURE_DOMAINS = ("coding", "tool", "reasoning", "prose")
_HIDDEN_RE = re.compile(r"^h_layer_(\d+)$")
_DECODE_RE = re.compile(r"^h_layer_(\d+)_decode(\d+)$")


class DumpRecord(dict):
    """Dictionary result with attribute access for ergonomic parser callers."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:  # pragma: no cover - defensive attribute protocol
            raise AttributeError(name) from exc


# ---------------------------------------------------------------------------
# Exact binary parsers
# ---------------------------------------------------------------------------


def read_vjhs(path: str | os.PathLike[str]) -> DumpRecord:
    """Parse a VegaJet ``VJHS`` v1 hidden-state dump.

    Layout: ``"VJHS"`` (4 bytes), u32 version=1, u32 n_tokens, u32 n_states,
    u32 D, i32 ids[n_tokens], then hidden states ``[n_tokens, n_states, D]``.
    The element dtype is inferred from the payload size: 4 bytes/element is
    FP32, 2 bytes/element is FP16.  No other payload sizes are accepted.
    """
    p = Path(path)
    size = p.stat().st_size
    if size < VJHS_HEADER.size:
        raise ValueError(f"{p}: truncated VJHS header ({size} bytes)")
    with p.open("rb") as stream:
        header = stream.read(VJHS_HEADER.size)
        if len(header) != VJHS_HEADER.size:
            raise ValueError(f"{p}: truncated VJHS header")
        magic, version, n_tokens, n_states, dim = VJHS_HEADER.unpack(header)
        if magic != VJHS_MAGIC:
            raise ValueError(f"{p}: bad VJHS magic {magic!r}")
        if version != 1:
            raise ValueError(f"{p}: unsupported VJHS version {version}")
        if n_tokens <= 0 or n_states <= 0 or dim <= 0:
            raise ValueError(
                f"{p}: invalid VJHS dimensions n_tokens={n_tokens} "
                f"n_states={n_states} D={dim}"
            )
        id_bytes = stream.read(4 * n_tokens)
        if len(id_bytes) != 4 * n_tokens:
            raise ValueError(f"{p}: truncated VJHS token ids")
        ids = np.frombuffer(id_bytes, dtype="<i4").astype(np.int32, copy=True)
        payload_size = size - VJHS_HEADER.size - 4 * n_tokens
        elements = n_tokens * n_states * dim
        if payload_size == elements * 4:
            np_dtype: Any = np.dtype("<f4")
            elem_size = 4
        elif payload_size == elements * 2:
            np_dtype = np.dtype("<f2")
            elem_size = 2
        else:
            raise ValueError(
                f"{p}: VJHS payload size {payload_size} does not match "
                f"{n_tokens}x{n_states}x{dim} as FP32 or FP16"
            )
        raw = stream.read(payload_size)
        if len(raw) != payload_size:
            raise ValueError(f"{p}: truncated VJHS hidden-state payload")
    hidden = np.frombuffer(raw, dtype=np_dtype).astype(np_dtype.newbyteorder("="), copy=True)
    hidden = hidden.reshape(n_tokens, n_states, dim)
    return DumpRecord(
        tokens=ids,
        ids=ids,
        input_ids=ids,
        hidden_states=hidden,
        n_tokens=int(n_tokens),
        n_states=int(n_states),
        hidden_size=int(dim),
        dim=int(dim),
        dtype=hidden.dtype,
        format="vjhs",
        path=str(p),
    )


def _normalize_npz_hidden(arr: np.ndarray, n_tokens: int, key: str) -> np.ndarray:
    if arr.ndim == 2 and arr.shape[0] == n_tokens:
        return arr
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1] == n_tokens:
        return arr[0]
    if arr.ndim >= 2 and arr.size % n_tokens == 0:
        return arr.reshape(n_tokens, -1)
    if arr.size == n_tokens:
        return arr.reshape(n_tokens, 1)
    raise ValueError(
        f"{key}: cannot reshape hidden array of shape {arr.shape} to "
        f"[{n_tokens}, D]"
    )


def read_ds41_npz(path: str | os.PathLike[str]) -> DumpRecord:
    """Parse a VegaJet ``ds41-dump-hidden/1`` uncompressed ``.npz`` file.

    Required members are ``tokens`` (int32 ``[n]``) and one or more
    ``h_layer_<L>`` float32 hidden-state arrays.  Optional
    ``h_layer_<L>_decode<k>`` arrays are preserved under their original keys.
    Layer arrays are normalized to ``[n_tokens, D]`` (the C++ writer may emit a
    leading singleton batch axis).
    """
    p = Path(path)
    with np.load(p, allow_pickle=False) as archive:
        keys = list(archive.files)
        if "tokens" not in keys:
            raise ValueError(f"{p}: missing 'tokens' array in ds41 dump")
        tokens = np.asarray(archive["tokens"])
        if tokens.dtype != np.int32:
            raise ValueError(f"{p}: tokens dtype must be int32, got {tokens.dtype}")
        if tokens.ndim != 1:
            raise ValueError(f"{p}: tokens must be 1-D, got shape {tokens.shape}")
        n_tokens = int(tokens.shape[0])
        if n_tokens <= 0:
            raise ValueError(f"{p}: empty token array")
        record = DumpRecord(
            tokens=tokens.astype(np.int32, copy=True),
            n_tokens=n_tokens,
            format="ds41_npz",
            path=str(p),
            layers={},
            decode_layers={},
        )
        for key in sorted(keys):
            if key == "tokens":
                continue
            match_layer = _HIDDEN_RE.fullmatch(key)
            match_decode = _DECODE_RE.fullmatch(key)
            if match_layer is not None:
                arr = np.asarray(archive[key])
                if arr.dtype != np.float32:
                    raise ValueError(f"{p}: {key} dtype must be float32, got {arr.dtype}")
                normalized = _normalize_npz_hidden(arr, n_tokens, key).astype(
                    np.float32, copy=True
                )
                layer = int(match_layer.group(1))
                if layer in record["layers"]:
                    raise ValueError(f"{p}: duplicate hidden layer {layer}")
                record["layers"][layer] = normalized
                record[key] = normalized
            elif match_decode is not None:
                arr = np.asarray(archive[key])
                if arr.dtype != np.float32:
                    raise ValueError(f"{p}: {key} dtype must be float32, got {arr.dtype}")
                layer = int(match_decode.group(1))
                step = int(match_decode.group(2))
                if (layer, step) in record["decode_layers"]:
                    raise ValueError(f"{p}: duplicate decode hidden {key}")
                record["decode_layers"][(layer, step)] = arr.astype(np.float32, copy=True)
                record[key] = arr.astype(np.float32, copy=True)
            else:
                raise ValueError(f"{p}: unexpected array {key!r} in ds41 dump")
    if not record["layers"]:
        raise ValueError(f"{p}: no h_layer_<L> arrays in ds41 dump")
    dims = {int(arr.shape[1]) for arr in record["layers"].values()}
    if len(dims) != 1:
        raise ValueError(f"{p}: inconsistent hidden sizes across layers: {sorted(dims)}")
    dim = dims.pop()
    record["hidden_states"] = record["layers"]
    record["hidden_size"] = dim
    record["dim"] = dim
    record["dtype"] = np.dtype(np.float32)
    return record


def read_vjlg(path: str | os.PathLike[str]) -> torch.Tensor:
    """Parse a VegaJet ``VJLG`` v1 full-vocabulary logits dump.

    Returns a float32 CPU tensor of shape ``[n_rows, vocab]``.
    """
    p = Path(path)
    size = p.stat().st_size
    if size < VJLG_HEADER.size:
        raise ValueError(f"{p}: truncated VJLG header")
    with p.open("rb") as stream:
        header = stream.read(VJLG_HEADER.size)
        magic, version, n_rows, vocab = VJLG_HEADER.unpack(header)
        if magic != VJLG_MAGIC:
            raise ValueError(f"{p}: bad VJLG magic {magic!r}")
        if version != 1:
            raise ValueError(f"{p}: unsupported VJLG version {version}")
        expected = VJLG_HEADER.size + n_rows * vocab * 4
        if size != expected:
            raise ValueError(
                f"{p}: VJLG file size {size} != expected {expected} for "
                f"n_rows={n_rows} vocab={vocab}"
            )
        if n_rows == 0 or vocab == 0:
            return torch.empty((n_rows, vocab), dtype=torch.float32)
        raw = stream.read(n_rows * vocab * 4)
        if len(raw) != n_rows * vocab * 4:
            raise ValueError(f"{p}: truncated VJLG payload")
    arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True).reshape(n_rows, vocab)
    return torch.from_numpy(arr)


def extract_topk_logits(
    logits: torch.Tensor | np.ndarray, k: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return compact ``(topk_indices, topk_values)`` sorted descending by value."""
    tensor = logits if isinstance(logits, torch.Tensor) else torch.as_tensor(logits)
    if tensor.ndim < 1:
        raise ValueError("logits must have at least one dimension")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if tensor.shape[-1] == 0:
        raise ValueError("logits have an empty vocabulary dimension")
    k_eff = min(int(k), int(tensor.shape[-1]))
    values, indices = torch.topk(
        tensor.detach().to(torch.float32), k_eff, dim=-1, largest=True, sorted=True
    )
    out_values = values.to(tensor.dtype if tensor.is_floating_point() else torch.float32)
    return indices.to(torch.int32).contiguous(), out_values.contiguous()


# ---------------------------------------------------------------------------
# Dump -> OfflineDataset conversion
# ---------------------------------------------------------------------------


def _detect_dump_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".vjhs":
        return "vjhs"
    if suffix == ".npz":
        return "ds41_npz"
    with path.open("rb") as stream:
        magic = stream.read(4)
    if magic == VJHS_MAGIC:
        return "vjhs"
    if magic[:2] == b"PK":
        return "ds41_npz"
    raise ValueError(f"{path}: unknown dump format (expected .vjhs or .npz)")


def _extract_dump_arrays(
    path: Path, aux_layer_ids: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    kind = _detect_dump_kind(path)
    if kind == "vjhs":
        rec = read_vjhs(path)
        states = rec["hidden_states"]
        n_tokens, n_states, dim = states.shape
        aux = [int(layer) for layer in aux_layer_ids]
        plus_indices = [layer + 1 for layer in aux]
        if all(0 <= idx < n_states for idx in plus_indices):
            state_indices = plus_indices
        elif all(0 <= layer < n_states for layer in aux):
            # Fallback for dumps that already store only the selected taps.
            state_indices = aux
        else:
            raise ValueError(
                f"{path}: aux_layer_ids {aux} cannot be sliced from a VJHS "
                f"dump with n_states={n_states} "
                "(state 0 is embedding, state L+1 is layer L)"
            )
        selected = states[:, state_indices, :].astype(np.float32, copy=False)
        last = states[:, -1, :].astype(np.float32, copy=False)
        ids = rec["tokens"].astype(np.int64, copy=False)
        info = {
            "format": "vjhs",
            "n_states": int(n_states),
            "state_indices": state_indices,
            "hidden_size": int(dim),
        }
        return ids, selected, last, info

    rec = read_ds41_npz(path)
    layers = rec["layers"]
    aux = [int(layer) for layer in aux_layer_ids]
    missing = [layer for layer in aux if layer not in layers]
    if missing:
        raise ValueError(
            f"{path}: ds41 dump is missing aux layers {missing}; "
            f"available={sorted(layers)}"
        )
    parts = [layers[layer] for layer in aux]
    dims = {int(part.shape[1]) for part in parts}
    if len(dims) != 1:
        raise ValueError(f"{path}: selected layers have different hidden sizes {dims}")
    selected = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)
    last_layer = max(layers)
    last = layers[last_layer].astype(np.float32, copy=False)
    ids = rec["tokens"].astype(np.int64, copy=False)
    info = {
        "format": "ds41_npz",
        "last_layer": int(last_layer),
        "decode_steps": sorted(int(step) for (_, step) in rec["decode_layers"]),
        "hidden_size": int(next(iter(dims))),
    }
    return ids, selected, last, info


def _target_from_vjlg(
    vjlg_path: str | os.PathLike[str], n_tokens: int, topk: int
) -> dict[str, Any]:
    logits = read_vjlg(vjlg_path)
    n_rows, vocab = int(logits.shape[0]), int(logits.shape[1])
    if n_rows == n_tokens - 1:
        indices, values = extract_topk_logits(logits, topk)
        pad_i = torch.zeros((1, indices.shape[1]), dtype=indices.dtype)
        pad_v = torch.full((1, values.shape[1]), float("-inf"), dtype=values.dtype)
        indices = torch.cat((indices, pad_i), dim=0)
        values = torch.cat((values, pad_v), dim=0)
    elif n_rows >= n_tokens:
        indices, values = extract_topk_logits(logits[:n_tokens], topk)
    else:
        raise ValueError(
            f"{vjlg_path}: has {n_rows} logit rows, expected {n_tokens} "
            f"(or {n_tokens - 1})"
        )
    return {
        "kind": "topk",
        "topk_indices": indices.to(torch.int32).contiguous(),
        "topk_values": values.to(torch.float32).contiguous(),
        "vocab_size": vocab,
        "k": int(indices.shape[1]),
    }


def _append_with_optional_target(
    dataset: OfflineDataset,
    split: str,
    *,
    data_id: str,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, Any],
    target: dict[str, Any] | None,
) -> bool:
    appended = dataset.append(
        split,
        data_id=data_id,
        tensors=tensors,
        packed_loss_mask=None,
        metadata=metadata,
    )
    if not appended or target is None:
        return appended
    # OfflineDataset.tensors_to_save persists only torch.Tensor values, while a
    # sparse top-k target is a compact dict of two tensors.  Patch the freshly
    # written sample record atomically so the public dataset still loads it.
    row = dataset._by_id[data_id]  # type: ignore[attr-defined]
    path = dataset.root / row["file"]
    record = torch.load(path, map_location="cpu", weights_only=True, mmap=False)
    record["target"] = target
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    try:
        torch.save(record, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    dataset._max_file_size = max(dataset._max_file_size, path.stat().st_size)  # type: ignore[attr-defined]
    return True


def _split_assignments(data_ids: Sequence[str], eval_fraction: float) -> list[str]:
    n = len(data_ids)
    if n == 0:
        return []
    fraction = float(eval_fraction)
    if fraction <= 0.0 or n == 1:
        return ["train"] * n
    n_eval = max(1, int(round(n * fraction)))
    n_eval = min(n_eval, n - 1) if fraction < 1.0 else min(n_eval, n)
    order = list(range(n))
    random.Random(0).shuffle(order)
    eval_positions = set(order[:n_eval])
    return ["eval" if i in eval_positions else "train" for i in range(n)]


def convert_dumps_to_offline_dataset(
    dump_paths: Sequence[str | os.PathLike[str]],
    output_dir: str | os.PathLike[str],
    *,
    aux_layer_ids: Sequence[int],
    target_model_path: str | os.PathLike[str],
    eval_fraction: float = 0.1,
    last_hidden_states_prenorm: bool = False,
    vjlg_paths: Sequence[str | os.PathLike[str] | None] | str | os.PathLike[str] | None = None,
    topk: int = 64,
    overwrite: bool = False,
) -> OfflineDataset:
    """Convert ``.vjhs`` / ``.npz`` dumps into a TorchSpec ``pt`` dataset.

    Hidden states for ``aux_layer_ids`` (in the given order) are concatenated
    along the feature axis into ``hidden_states``; the final target hidden
    state becomes ``last_hidden_states``.  Optional ``vjlg_paths`` companion
    dumps are stored as compact sparse top-k ``target`` records.
    """
    paths = [Path(p) for p in dump_paths]
    if not paths:
        raise ValueError("dump_paths must contain at least one .vjhs or .npz file")
    aux = [int(layer) for layer in aux_layer_ids]
    if not aux:
        raise ValueError("aux_layer_ids must not be empty")
    if len(set(aux)) != len(aux):
        raise ValueError(f"aux_layer_ids contains duplicates: {aux}")

    if vjlg_paths is None:
        companion: list[Any] = [None] * len(paths)
    elif isinstance(vjlg_paths, (str, os.PathLike)):
        if len(paths) != 1:
            raise ValueError(
                "A single vjlg path can only be paired with a single dump path"
            )
        companion = [vjlg_paths]
    else:
        companion = list(vjlg_paths)
        if len(companion) != len(paths):
            raise ValueError(
                f"vjlg_paths has {len(companion)} entries for {len(paths)} dumps"
            )

    extract: list[tuple[Path, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"dump not found: {path}")
        ids, selected, last, info = _extract_dump_arrays(path, aux)
        if ids.shape[0] != selected.shape[0] or ids.shape[0] != last.shape[0]:
            raise ValueError(f"{path}: token/hidden length mismatch")
        extract.append((path, ids, selected, last, info))

    data_ids: list[str] = []
    used: set[str] = set()
    for index, (path, _, _, _, _) in enumerate(extract):
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem) or "dump"
        candidate = f"{stem}-{index:04d}"
        while candidate in used:
            candidate += "_"
        used.add(candidate)
        data_ids.append(candidate)
    splits = _split_assignments(data_ids, eval_fraction)

    capture = {
        "target_model_path": str(target_model_path),
        "aux_hidden_states_layers": aux,
        "store_last_hidden_states": True,
        "engine": {
            "type": "vegajet",
            "layer_limit": None,
            "extra_args": {},
        },
    }
    dataset = OfflineDataset(
        output_dir,
        create=True,
        overwrite=overwrite,
        last_hidden_states_prenorm=bool(last_hidden_states_prenorm),
        capture=capture,
    )
    for index, ((path, ids, selected, last, info), data_id, split) in enumerate(
        zip(extract, data_ids, splits)
    ):
        n_tokens = int(ids.shape[0])
        if n_tokens < 2:
            continue
        # selected is [n_tokens, n_aux, dim] for VJHS and [n_tokens,
        # n_aux * dim] for DS41 npz; flatten aux taps along the feature axis.
        selected_flat = selected.reshape(n_tokens, -1)
        hidden_t = torch.from_numpy(np.ascontiguousarray(selected_flat)).to(torch.bfloat16)
        last_t = torch.from_numpy(np.ascontiguousarray(last)).to(torch.bfloat16)
        input_t = torch.from_numpy(np.ascontiguousarray(ids)).to(torch.int64)
        target = None
        vjlg = companion[index]
        if vjlg is not None:
            target = _target_from_vjlg(vjlg, n_tokens, topk)
        metadata = {
            "language": "en",
            "source": "vegajet",
            "capture_format": info.get("format"),
            "source_file": str(path),
            **{k: v for k, v in info.items() if k not in ("format",)},
        }
        _append_with_optional_target(
            dataset,
            split,
            data_id=data_id,
            tensors={
                "input_ids": input_t,
                "hidden_states": hidden_t,
                "last_hidden_states": last_t,
            },
            metadata=metadata,
            target=target,
        )
    if dataset.count("train") + dataset.count("eval") == 0:
        raise ValueError("No valid dump had at least two tokens to convert")
    return dataset


# ---------------------------------------------------------------------------
# English corpus generation
# ---------------------------------------------------------------------------


_CODING_TASKS = [
    ("Python", "sliding-window rate limiter", "deduplicate and bound recent timestamps with a monotonic deque"),
    ("Python", "interval merger", "sort intervals and merge overlapping or adjacent ranges in one pass"),
    ("Python", "bounded LRU cache", "combine a dict with an intrusive doubly linked list for O(1) eviction"),
    ("Python", "streaming JSONL reader", "read large files line-by-line and tolerate malformed records safely"),
    ("Python", "dependency-aware task scheduler", "topologically sort a DAG while detecting cycles early"),
    ("C++", "lock-free SPSC ring buffer", "use acquire/release atomics and cache-line padded head and tail indices"),
    ("C++", "flat hash table", "implement open addressing with linear probing, tombstones, and power-of-two capacity"),
    ("C++", "small-vector container", "store inline storage for small sizes and spill to the heap only when needed"),
    ("C++", "arena allocator", "align allocations to 16 bytes and reset the arena in one pointer update"),
    ("C++", "binary protocol decoder", "validate little-endian lengths and avoid unaligned memory reads"),
    ("HIP", "vectorized saxpy kernel", "use a grid-stride loop with coalesced 128-bit loads and bounds checks"),
    ("HIP", "parallel reduction kernel", "reduce per-block partial sums with shared memory and a two-stage launch"),
    ("HIP", "matrix transpose tiled kernel", "use a 32x32 shared-memory tile with padding to avoid bank conflicts"),
    ("HIP", "softmax row kernel", "find the row maximum first, then compute online exponent sums and normalize"),
    ("HIP", "histogram kernel", "use per-block shared histograms and atomic final accumulation for large alphabets"),
]

_CODING_CONSTRAINTS = [
    "Keep the implementation dependency-free and add type hints or clear C++ types.",
    "Include edge-case checks, input validation, and a short complexity analysis.",
    "Prefer readable, production-quality code with a small runnable example.",
    "Explain why the memory layout matters and avoid unnecessary allocations.",
    "Handle empty inputs, boundary values, and failure paths explicitly.",
]

_TOOL_SCENARIOS = [
    (
        "inspect the repository layout and locate the kernel launch configuration",
        ["list_dir", "read_file", "search", "read_file"],
        ["vkernels/fused_attn.cpp", "src/config/runtime.yaml", "docs/perf_notes.md"],
    ),
    (
        "profile the Python data pipeline and identify the slow transform",
        ["list_dir", "search", "read_file", "write_file"],
        ["pipeline/reader.py", "tests/test_reader.py", "benchmarks/run_local.py"],
    ),
    (
        "update the C++ build flags for the new target and verify the compile command",
        ["list_dir", "read_file", "edit_file", "run_command"],
        ["CMakeLists.txt", "cmake/toolchain.cmake", "src/main.cpp"],
    ),
    (
        "trace a failing unit test through logs and patch the root cause",
        ["search", "read_file", "run_command", "read_file", "edit_file", "run_command"],
        ["tests/test_scheduler.py", "src/scheduler.py", "logs/pytest_tail.txt"],
    ),
    (
        "add a JSONL export command and check its output schema",
        ["list_dir", "read_file", "write_file", "run_command"],
        ["tools/export.py", "tests/test_export.py", "examples/sample.jsonl"],
    ),
    (
        "audit GPU kernel memory accesses for uncoalesced loads",
        ["list_dir", "read_file", "read_file", "write_file"],
        ["kernels/reduce.hip", "kernels/common.hpp", "notes/memory_audit.md"],
    ),
]

_PROSE_TOPICS = [
    "why memory bandwidth often dominates transformer inference latency",
    "the engineering tradeoffs between speculative decoding draft depth and acceptance rate",
    "how blockwise quantization scales interact with outlier channels",
    "designing a reproducible offline replay dataset for model distillation",
    "the difference between pre-norm and post-norm hidden states in distillation",
    "how to structure a nightly regression suite for GPU kernels",
    "why deterministic tokenization matters for long-running benchmarks",
    "batching strategies for low-concurrency interactive inference",
    "cache locality considerations in fused attention kernels",
    "practical guidelines for validating a quantized checkpoint against a reference",
]

_PROSE_TARGETS = [
    "new engineers joining the performance team",
    "a design review document for the serving infrastructure group",
    "a short internal engineering note",
    "onboarding documentation for kernel contributors",
    "a technical blog draft for senior developers",
]


def _py_interval_code(seed: int) -> str:
    name = ["merge_sorted_intervals", "coalesce_ranges", "merge_ranges"][seed % 3]
    return (
        f"from __future__ import annotations\n\n"
        f"def {name}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        f"    if not intervals:\n"
        f"        return []\n"
        f"    ordered = sorted(((min(a, b), max(a, b)) for a, b in intervals))\n"
        f"    merged = [ordered[0]]\n"
        f"    for start, end in ordered[1:]:\n"
        f"        last_start, last_end = merged[-1]\n"
        f"        if start <= last_end:\n"
        f"            merged[-1] = (last_start, max(last_end, end))\n"
        f"        else:\n"
        f"            merged.append((start, end))\n"
        f"    return merged\n"
    )


def _py_lru_code(seed: int) -> str:
    capacity = 2 ** (seed % 4 + 4)
    return (
        f"from collections import OrderedDict\n\n"
        f"class LRUCache:\n"
        f"    def __init__(self, capacity: int = {capacity}) -> None:\n"
        f"        self.capacity = capacity\n"
        f"        self._items: OrderedDict[int, int] = OrderedDict()\n\n"
        f"    def get(self, key: int) -> int:\n"
        f"        if key not in self._items:\n"
        f"            return -1\n"
        f"        self._items.move_to_end(key)\n"
        f"        return self._items[key]\n\n"
        f"    def put(self, key: int, value: int) -> None:\n"
        f"        if key in self._items:\n"
        f"            self._items.move_to_end(key)\n"
        f"        self._items[key] = value\n"
        f"        if len(self._items) > self.capacity:\n"
        f"            self._items.popitem(last=False)\n"
    )


def _py_ratelimit_code(seed: int) -> str:
    limit = 3 + seed % 5
    window = 1 + seed % 4
    return (
        f"from collections import deque\nimport time\n\n"
        f"class RateLimiter:\n"
        f"    def __init__(self, limit: int = {limit}, window: float = {window}.0) -> None:\n"
        f"        self.limit = limit\n"
        f"        self.window = window\n"
        f"        self._hits: deque[float] = deque()\n\n"
        f"    def allow(self, now: float | None = None) -> bool:\n"
        f"        now = time.monotonic() if now is None else now\n"
        f"        while self._hits and now - self._hits[0] >= self.window:\n"
        f"            self._hits.popleft()\n"
        f"        if len(self._hits) >= self.limit:\n"
        f"            return False\n"
        f"        self._hits.append(now)\n"
        f"        return True\n"
    )


def _cpp_ring_code(seed: int) -> str:
    cap = 64 * (1 << (seed % 4))
    return (
        f"#include <atomic>\n#include <cstddef>\n#include <vector>\n\n"
        f"template <typename T>\n"
        f"class SpscRingBuffer {{\n"
        f"public:\n"
        f"    explicit SpscRingBuffer(std::size_t capacity = {cap})\n"
        f"        : buffer_(capacity), mask_(capacity - 1) {{}}\n\n"
        f"    bool push(const T& value) {{\n"
        f"        const auto tail = tail_.load(std::memory_order_relaxed);\n"
        f"        const auto next = (tail + 1) & mask_;\n"
        f"        if (next == head_.load(std::memory_order_acquire)) return false;\n"
        f"        buffer_[tail] = value;\n"
        f"        tail_.store(next, std::memory_order_release);\n"
        f"        return true;\n"
        f"    }}\n\n"
        f"    bool pop(T& out) {{\n"
        f"        const auto head = head_.load(std::memory_order_relaxed);\n"
        f"        if (head == tail_.load(std::memory_order_acquire)) return false;\n"
        f"        out = buffer_[head];\n"
        f"        head_.store((head + 1) & mask_, std::memory_order_release);\n"
        f"        return true;\n"
        f"    }}\n\n"
        f"private:\n"
        f"    std::vector<T> buffer_;\n"
        f"    std::size_t mask_;\n"
        f"    alignas(64) std::atomic<std::size_t> head_ = 0;\n"
        f"    alignas(64) std::atomic<std::size_t> tail_ = 0;\n"
        f"}};\n"
    )


def _cpp_flat_map_code(seed: int) -> str:
    return (
        f"#include <cstdint>\n#include <optional>\n#include <vector>\n\n"
        f"class FlatMap {{\n"
        f"    struct Slot {{ uint64_t key = 0; int value = 0; bool used = false; }};\n"
        f"    std::vector<Slot> table_;\n"
        f"    std::size_t mask_;\n"
        f"public:\n"
        f"    explicit FlatMap(std::size_t capacity = {16 * (1 << (seed % 3))})\n"
        f"        : table_(capacity), mask_(capacity - 1) {{}}\n"
        f"    std::optional<int> find(uint64_t key) const {{\n"
        f"        std::size_t i = key & mask_;\n"
        f"        while (table_[i].used) {{\n"
        f"            if (table_[i].key == key) return table_[i].value;\n"
        f"            i = (i + 1) & mask_;\n"
        f"        }}\n"
        f"        return std::nullopt;\n"
        f"    }}\n"
        f"    void insert(uint64_t key, int value) {{\n"
        f"        std::size_t i = key & mask_;\n"
        f"        while (table_[i].used && table_[i].key != key) i = (i + 1) & mask_;\n"
        f"        table_[i] = {{key, value, true}};\n"
        f"    }}\n"
        f"}};\n"
    )


def _hip_saxpy_code(seed: int) -> str:
    block = 256
    vector = ["float4", "float", "float2"][seed % 3]
    return (
        f"#include <hip/hip_runtime.h>\n\n"
        f"__global__ void saxpy_kernel(const float* __restrict__ x,\n"
        f"                             float* __restrict__ y, float a, int n) {{\n"
        f"    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;\n"
        f"         i += blockDim.x * gridDim.x) {{\n"
        f"        y[i] = a * x[i] + y[i];\n"
        f"    }}\n"
        f"}}\n\n"
        f"void launch_saxpy(const float* x, float* y, float a, int n, hipStream_t stream) {{\n"
        f"    const int threads = {block};\n"
        f"    const int blocks = (n + threads - 1) / threads;\n"
        f"    saxpy_kernel<<<blocks, threads, 0, stream>>>(x, y, a, n);\n"
        f"}}\n\n"
        f"// Vector width: {vector}; coalesced accesses keep each wavefront busy.\n"
    )


def _hip_reduce_code(seed: int) -> str:
    return (
        f"#include <hip/hip_runtime.h>\n\n"
        f"__global__ void block_sum(const float* __restrict__ input,\n"
        f"                          float* __restrict__ partials, int n) {{\n"
        f"    __shared__ float scratch[256];\n"
        f"    int tid = threadIdx.x;\n"
        f"    int idx = blockIdx.x * blockDim.x + tid;\n"
        f"    float value = idx < n ? input[idx] : 0.0f;\n"
        f"    scratch[tid] = value;\n"
        f"    __syncthreads();\n"
        f"    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {{\n"
        f"        if (tid < stride) scratch[tid] += scratch[tid + stride];\n"
        f"        __syncthreads();\n"
        f"    }}\n"
        f"    if (tid == 0) partials[blockIdx.x] = scratch[0];\n"
        f"}}\n\n"
        f"// Seed variant {seed}: launch with 256 threads and a second reduction pass.\n"
    )


def _coding_conversation(seed: int, count: int) -> dict[str, Any]:
    task = _CODING_TASKS[seed % len(_CODING_TASKS)]
    language, topic, detail = task
    constraint = _CODING_CONSTRAINTS[(seed // len(_CODING_TASKS) + seed) % len(_CODING_CONSTRAINTS)]
    user = (
        f"Write a {language} implementation for a {topic}. "
        f"Focus on {detail}, and {constraint.lower()}"
    )
    if topic == "interval merger":
        code = _py_interval_code(seed)
    elif topic == "bounded LRU cache":
        code = _py_lru_code(seed)
    elif topic == "sliding-window rate limiter":
        code = _py_ratelimit_code(seed)
    elif topic == "lock-free SPSC ring buffer":
        code = _cpp_ring_code(seed)
    elif topic in ("flat hash table", "small-vector container", "arena allocator", "binary protocol decoder"):
        code = _cpp_flat_map_code(seed)
    elif topic == "vectorized saxpy kernel":
        code = _hip_saxpy_code(seed)
    else:
        code = _hip_reduce_code(seed)
    assistant = (
        f"Here is a focused {language} implementation for the {topic}. "
        f"The key design point is to {detail}; the code keeps allocations "
        f"predictable and documents its boundary behavior.\n\n"
        f"{code}\n"
        f"Complexity and edge cases: empty inputs are handled before the main loop, "
        f"and the hot path performs a single linear scan over the working set. "
        f"Variant {seed % 97} uses a conservative default configuration that is easy "
        f"to benchmark and tune for this workload."
    )
    return {
        "id": f"en-coding-{count:04d}",
        "domain": "coding",
        "language": "en",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "split": "train",
    }


def _tool_conversation(seed: int, count: int) -> dict[str, Any]:
    scenario, tools, files = _TOOL_SCENARIOS[seed % len(_TOOL_SCENARIOS)]
    variant = seed // len(_TOOL_SCENARIOS)
    user = (
        f"Use the available tools to {scenario}. Start by inspecting the workspace, "
        f"then make the smallest safe change and verify it. Context tag {variant}."
    )
    trace_lines = []
    for step, tool in enumerate(tools, 1):
        path = files[(seed + step) % len(files)]
        if tool == "list_dir":
            args = {"path": "."}
            result = files[(seed + step) % len(files):] + ["README.md", "pyproject.toml"]
        elif tool == "search":
            args = {"pattern": "kernel" if "kernel" in scenario else "def ", "path": "src"}
            result = [{"file": files[0], "line": 42 + step}, {"file": files[-1], "line": 7}]
        elif tool == "read_file":
            args = {"path": path, "start_line": 1, "end_line": 80}
            result = f"<contents of {path} with {20 + step * 3} lines>"
        elif tool == "edit_file":
            args = {"path": path, "summary": "apply the minimal targeted fix"}
            result = {"changed": True, "hunks": 1}
        elif tool == "write_file":
            args = {"path": path, "summary": "record the verified change"}
            result = {"written": True}
        else:
            command = "pytest -q tests" if "test" in scenario else "cmake --build build"
            args = {"command": command}
            result = {"exit_code": 0, "summary": "all checks passed"}
        trace_lines.append(
            json.dumps({"step": step, "tool": tool, "args": args}, ensure_ascii=True)
        )
        trace_lines.append(json.dumps({"step": step, "result": result}, ensure_ascii=True))
    assistant = (
        "I completed the investigation and verified the change with a focused run.\n"
        + "\n".join(trace_lines)
        + "\nFinal summary: the relevant files were inspected, the smallest safe edit was "
        "applied, and the verification command returned success with no regressions. "
        f"Only the expected workspace files were touched (case {seed % 211})."
    )
    return {
        "id": f"en-tool-{count:04d}",
        "domain": "tool",
        "language": "en",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "split": "train",
    }


_REASONING_TOPICS = [
    "bandwidth",
    "amortization",
    "quantization",
    "cache",
    "scheduling",
    "queueing",
    "speculation",
    "memory",
]


def _reasoning_conversation(seed: int, count: int) -> dict[str, Any]:
    topic = _REASONING_TOPICS[seed % len(_REASONING_TOPICS)]
    variant = seed // len(_REASONING_TOPICS)
    a = 2 + (seed % 5)
    b = 3 + ((seed * 7) % 6)
    c = 1 + ((seed * 3) % 4)
    if topic == "bandwidth":
        tokens = 128 + (variant % 8) * 32
        bytes_per_token = 512 * 2
        traffic_gib = tokens * bytes_per_token / (1024 ** 3)
        time_ms = traffic_gib / (2.0 + (seed % 4) * 0.5) * 1000
        steps = [
            f"Each decode token reads the same weight working set; use {tokens} tokens and {bytes_per_token} bytes per token as a concrete example.",
            f"First compute total traffic: {tokens} * {bytes_per_token} = {tokens * bytes_per_token} bytes, or about {traffic_gib:.4f} GiB.",
            f"At an effective bandwidth of {2.0 + (seed % 4) * 0.5:.1f} GiB/s, the lower bound is {time_ms:.1f} ms.",
            "Therefore the design should focus on reducing bytes moved per token before trying to improve arithmetic throughput.",
        ]
        answer = f"{time_ms:.1f} ms lower bound for this example"
    elif topic == "amortization":
        fixed = a * 10
        per_unit = b
        units = c * 8
        total = fixed + per_unit * units
        avg = total / units
        steps = [
            f"Separate fixed setup cost from per-unit cost: fixed={fixed}, per-unit={per_unit}, units={units}.",
            f"Total cost is {fixed} + {per_unit} * {units} = {total}.",
            f"Average cost per unit is {total} / {units} = {avg:.3f}.",
            "Increasing batch or reuse amortizes the fixed term, which is why batching improves utilization at low concurrency.",
        ]
        answer = f"average cost {avg:.3f} per unit"
    elif topic == "quantization":
        block = 32
        levels = 127
        scale = (a * 0.25) / levels
        err = scale / 2
        steps = [
            f"A symmetric 8-bit block uses one scale per {block} values and rounds to [-{levels}, {levels}].",
            f"For a block maximum of {a * 0.25:.2f}, the scale is {a * 0.25:.2f}/{levels} = {scale:.6f}.",
            f"The worst-case rounding error is half a step, about {err:.6f} in the original units.",
            "Block size controls the tradeoff between scale overhead and sensitivity to outliers.",
        ]
        answer = f"worst-case quantization error about {err:.6f}"
    elif topic == "cache":
        ways = a
        sets = 2 ** (b + 1)
        lines = ways * sets
        ways_needed = ways + 1
        steps = [
            f"A {ways}-way set-associative cache with {sets} sets holds {lines} lines.",
            f"An address maps to a set using low index bits; a conflict misses when {ways_needed} hot lines map to the same set.",
            f"Here {ways} lines fit but {ways_needed} will thrash, so increasing associativity or changing the stride helps.",
            "The conclusion is to align important arrays to avoid power-of-two conflict patterns.",
        ]
        answer = f"{lines} lines total and thrashing begins at {ways_needed} conflicting lines"
    elif topic == "scheduling":
        weights = [a, b, c]
        total = sum(weights)
        shares = [w / total for w in weights]
        steps = [
            f"With relative weights {weights}, the total weight is {total}.",
            "Weighted fair sharing gives each task a fraction equal to its weight divided by the total: "
            + ", ".join(f"{s:.4f}" for s in shares) + ".",
            "For a window of 100 slots, the allocations are approximately "
            + ", ".join(str(round(s * 100)) for s in shares) + " slots.",
            "The invariant is that all allocations sum to the total window size.",
        ]
        answer = f"shares {', '.join(f'{s:.4f}' for s in shares)}"
    elif topic == "queueing":
        arrival = 0.5 + (seed % 6) * 0.1
        service = 0.8 + (seed % 4) * 0.1
        rho = arrival / service
        if rho >= 1:
            conclusion = "the queue is unstable because arrival rate exceeds service rate"
        else:
            wait = rho / (service - arrival)
            conclusion = f"mean waiting time is about {wait:.3f} time units"
        steps = [
            f"Model arrivals at rate {arrival:.1f} and service at rate {service:.1f} per time unit.",
            f"Utilization is rho = {arrival:.1f}/{service:.1f} = {rho:.3f}.",
            "For a single-server M/M/1 approximation, waiting time is rho / (service - arrival) when rho < 1.",
            f"Therefore {conclusion}.",
        ]
        answer = conclusion
    elif topic == "speculation":
        alpha = 0.55 + (variant % 5) * 0.05
        draft = b + 1
        cost = 1.0 + draft * 0.12
        expected = (1 + alpha * draft) / cost
        steps = [
            f"Suppose each draft token is accepted independently with probability {alpha:.2f}, up to {draft} tokens.",
            f"The expected accepted run is 1 + alpha * {draft} = {1 + alpha * draft:.3f} tokens.",
            f"With verification cost about {cost:.2f} units per step, effective throughput is {expected:.3f} tokens per unit.",
            "Deeper drafts help only while acceptance probability and verification overhead stay favorable.",
        ]
        answer = f"about {expected:.3f} tokens per unit of verification cost"
    else:
        dims = 64 * a
        agents = b
        matrix_bytes = dims * dims * 2
        total_bytes = matrix_bytes * agents
        steps = [
            f"Each agent stores a {dims}x{dims} BF16 matrix, so one copy is {matrix_bytes} bytes.",
            f"With {agents} agents, total storage is {total_bytes} bytes, or {total_bytes / (1024 ** 2):.2f} MiB.",
            f"Reading the full set once per step moves {total_bytes / 1024:.1f} KiB.",
            "The memory footprint grows quadratically with hidden size and linearly with agent count.",
        ]
        answer = f"{total_bytes / (1024 ** 2):.2f} MiB"
    user = (
        f"Reason through this {topic} problem step by step and give a clear final result. "
        f"Use the concrete values from variant {variant} and state the formula before substituting numbers."
    )
    assistant = (
        "Let me break this into explicit steps.\n"
        + "\n".join(f"{i}. {line}" for i, line in enumerate(steps, 1))
        + f"\nFinal answer: {answer}. Variant {variant} changes the inputs without changing the method."
    )
    return {
        "id": f"en-reasoning-{count:04d}",
        "domain": "reasoning",
        "language": "en",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "split": "train",
    }


def _prose_conversation(seed: int, count: int) -> dict[str, Any]:
    topic = _PROSE_TOPICS[seed % len(_PROSE_TOPICS)]
    audience = _PROSE_TARGETS[seed // len(_PROSE_TOPICS) % len(_PROSE_TARGETS)]
    variant = seed // (len(_PROSE_TOPICS) * len(_PROSE_TARGETS))
    user = (
        f"Write a concise technical explanation about {topic}, aimed at {audience}. "
        f"Keep the language plain English and include one concrete example. Draft {variant}."
    )
    assistant = (
        f"Understanding {topic} starts from the actual bottleneck rather than from a single isolated number. "
        "In a real system, moving data between memory and compute often costs more than the arithmetic itself, "
        "and the same principle applies when comparing designs or checking a benchmark result. "
        f"For {audience}, it helps to state the invariant first: measure the resource that limits the pipeline, "
        "then change one variable at a time so the improvement can be attributed to a specific mechanism.\n\n"
        f"A useful concrete example is variant {variant}: suppose a kernel processes a block of tokens and "
        "reuses the same weights for every token. Doubling the token count improves compute amortization, "
        "but it does not reduce the weight traffic per token. If the kernel is memory-bound, the wall time "
        "scales with bytes moved; if it becomes compute-bound, the time scales with operations per element. "
        "Profiling a small batch and a larger batch makes that transition visible and prevents optimizing the wrong term.\n\n"
        "In practice, a good write-up should include the measured baseline, the exact metric, and the conditions "
        "under which the result holds. Avoid claiming a universal speedup from a single microbenchmark. "
        "A clear analysis separates assumptions from observations, notes edge cases such as cold caches or "
        "small sequences, and ends with an actionable recommendation that another engineer can reproduce."
    )
    return {
        "id": f"en-prose-{count:04d}",
        "domain": "prose",
        "language": "en",
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "split": "train",
    }


def generate_english_corpus(
    output_jsonl: str | os.PathLike[str], num_samples: int = 200, seed: int = 42
) -> int:
    """Generate a balanced English-only conversation corpus as JSONL.

    Four domains are distributed as evenly as possible: ``coding`` (Python,
    C++, HIP), ``tool`` (agentic tool-call traces), ``reasoning`` (multi-step
    technical derivations), and ``prose`` (technical writing).  Each line has
    ``id``, ``domain``, ``language``, ``messages`` and ``split``.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    counts = {domain: 0 for domain in _CAPTURE_DOMAINS}
    domain_for_index = [
        _CAPTURE_DOMAINS[i % len(_CAPTURE_DOMAINS)] for i in range(num_samples)
    ]
    rng.shuffle(domain_for_index)
    for index, domain in enumerate(domain_for_index):
        count = counts[domain]
        counts[domain] += 1
        local_seed = rng.randrange(1 << 30)
        if domain == "coding":
            record = _coding_conversation(local_seed, count)
        elif domain == "tool":
            record = _tool_conversation(local_seed, count)
        elif domain == "reasoning":
            record = _reasoning_conversation(local_seed, count)
        else:
            record = _prose_conversation(local_seed, count)
        record["split"] = "eval" if index % 10 == 9 else "train"
        record["id"] = f"en-{domain}-{index:04d}"
        records.append(record)
    with out.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)


# ---------------------------------------------------------------------------
# Chat-log ingestion and live HTTP capture
# ---------------------------------------------------------------------------


_EN_STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at",
    "be", "before", "between", "but", "by", "can", "do", "does", "each", "first",
    "for", "from", "has", "have", "how", "if", "in", "into", "is", "it", "its",
    "more", "most", "new", "not", "of", "on", "one", "only", "or", "over", "should",
    "some", "such", "than", "that", "the", "their", "then", "there", "these", "this",
    "those", "to", "two", "under", "use", "used", "using", "value", "values", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "you", "your", "return", "implement", "function", "file", "files", "code",
}
_FOREIGN_STOPWORDS = {
    "el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "es", "por",
    "con", "para", "se", "del", "al", "como", "pero", "más", "este", "esta",
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "von", "zu",
    "den", "dem", "des", "sich", "auf", "für", "auch", "oder", "werden", "wird",
    "le", "les", "une", "est", "dans", "pour", "qui", "sur", "pas", "avec", "ce",
    "il", "elle", "nous", "vous", "ils", "sont", "mais", "comme", "plus",
    "o", "os", "um", "uma", "em", "não", "com", "por", "para", "que", "como",
}


def _looks_english(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    letters = [ch for ch in stripped if ch.isalpha()]
    if not letters:
        return True
    latin = 0
    for ch in letters:
        cp = ord(ch)
        if cp < 128:
            latin += 1
        else:
            try:
                if "LATIN" in unicodedata.name(ch):
                    latin += 1
            except ValueError:
                pass
    if latin / len(letters) < 0.92:
        return False
    for ch in stripped:
        cp = ord(ch)
        if (
            0x0400 <= cp <= 0x052F  # Cyrillic
            or 0x0590 <= cp <= 0x05FF  # Hebrew
            or 0x0600 <= cp <= 0x06FF  # Arabic
            or 0x0900 <= cp <= 0x097F  # Devanagari
            or 0x0E00 <= cp <= 0x0E7F  # Thai
            or 0x3040 <= cp <= 0x30FF  # Hiragana/Katakana
            or 0x4E00 <= cp <= 0x9FFF  # CJK
            or 0xAC00 <= cp <= 0xD7AF  # Hangul
        ):
            return False
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", stripped.lower())
    if len(words) >= 5:
        english_hits = sum(1 for word in words if word in _EN_STOPWORDS)
        foreign_hits = sum(1 for word in words if word in _FOREIGN_STOPWORDS)
        if foreign_hits >= 2 and english_hits <= foreign_hits:
            return False
    return True


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_type = str(block.get("type", ""))
                if block_type in ("thinking", "reasoning", "tool_use", "tool_result"):
                    continue
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif "content" in block:
                    nested = _content_to_text(block.get("content"))
                    if nested:
                        parts.append(nested)
        return "\n".join(part for part in parts if part).strip()
    if isinstance(content, dict):
        if "text" in content:
            return _content_to_text(content.get("text"))
        if "content" in content:
            return _content_to_text(content.get("content"))
        return ""
    return str(content)


def _role_name(role: Any) -> str | None:
    if not isinstance(role, str):
        return None
    role = role.strip().lower()
    if role in ("system", "developer"):
        return "system"
    if role in ("user", "human", "prompt"):
        return "user"
    if role in ("assistant", "ai", "model", "bot", "response", "gpt"):
        return "assistant"
    if role in ("tool", "function"):
        return "tool"
    return None


def _normalize_messages(raw_messages: Any) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list):
        return []
    messages: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = _role_name(item.get("role") or item.get("speaker") or item.get("from"))
        if role is None:
            continue
        content = item.get("content")
        if content is None:
            content = item.get(
                "text", item.get("message", item.get("value", item.get("output", "")))
            )
        text = _content_to_text(content).strip()
        if not text:
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n\n" + text
        else:
            messages.append({"role": role, "content": text})
    return messages


def _messages_from_record(record: Any) -> list[dict[str, str]]:
    if isinstance(record, list):
        return _normalize_messages(record)
    if not isinstance(record, dict):
        return []
    for key in ("messages", "conversation", "conversations", "chat", "dialogue"):
        value = record.get(key)
        if isinstance(value, list):
            messages = _normalize_messages(value)
            if messages:
                return messages
    turns = record.get("turns") or record.get("history")
    if isinstance(turns, list):
        flat: list[dict[str, Any]] = []
        for turn in turns:
            if isinstance(turn, dict):
                if "role" in turn:
                    flat.append(turn)
                else:
                    for role_key, role_name in (
                        ("user", "user"),
                        ("human", "user"),
                        ("prompt", "user"),
                        ("assistant", "assistant"),
                        ("ai", "assistant"),
                        ("response", "assistant"),
                        ("output", "assistant"),
                    ):
                        if role_key in turn:
                            flat.append({"role": role_name, "content": turn[role_key]})
            else:
                flat.append(turn)
        messages = _normalize_messages(flat)
        if messages:
            return messages
    pairs = (
        ("prompt", "response"),
        ("prompt", "completion"),
        ("input", "output"),
        ("user", "assistant"),
        ("question", "answer"),
        ("instruction", "response"),
    )
    for user_key, assistant_key in pairs:
        if user_key in record and assistant_key in record:
            messages = _normalize_messages(
                [
                    {"role": "user", "content": record[user_key]},
                    {"role": "assistant", "content": record[assistant_key]},
                ]
            )
            if messages:
                return messages
    return []


def _record_explicit_language(record: Any) -> str | None:
    if not isinstance(record, dict):
        return None
    for key in ("language", "lang", "locale"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        for key in ("language", "lang"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    return None


def _is_en_language_tag(value: str | None) -> bool:
    if value is None:
        return True
    normalized = value.strip().lower().replace("_", "-")
    return normalized in ("en", "eng", "english") or normalized.startswith("en-")


def _infer_domain(text: str) -> str:
    lowered = text.lower()
    code_hits = sum(
        marker in lowered
        for marker in ("def ", "class ", "#include", "```", "hip", "kernel", "cmake", "pytest")
    )
    tool_hits = sum(
        marker in lowered
        for marker in ("tool_call", "\"tool\"", "list_dir", "read_file", "edit_file", "run_command")
    )
    reasoning_hits = sum(
        marker in lowered
        for marker in ("step by step", "therefore", "first,", "second,", "formula", "derive")
    )
    if tool_hits >= 1:
        return "tool"
    if code_hits >= 1:
        return "coding"
    if reasoning_hits >= 2:
        return "reasoning"
    return "prose"


def _fallback_split(identifier: str) -> str:
    digest = hashlib.sha1(identifier.encode("utf-8")).digest()
    return "eval" if digest[0] % 10 == 9 else "train"


def ingest_chat_logs(
    log_paths: Sequence[str | os.PathLike[str]] | str | os.PathLike[str],
    output_jsonl: str | os.PathLike[str],
    *,
    english_only: bool = True,
    min_assistant_chars: int = 32,
) -> int:
    """Parse OpenAI-style / Pi / VegaJet JSONL transcripts into clean JSONL.

    Supports complete conversation objects (``messages``, ``conversation``,
    ``turns``, prompt/response pairs) as well as Pi event streams with
    ``message.role`` and content blocks.  Filters non-English text, empty
    samples, and samples whose total assistant text is shorter than
    ``min_assistant_chars``.  Returns the number of written samples.
    """
    paths = (
        [Path(log_paths)]
        if isinstance(log_paths, (str, os.PathLike))
        else [Path(path) for path in log_paths]
    )
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    written = 0
    counter = 0

    with out.open("w", encoding="utf-8") as sink:
        for log_path in paths:
            if not log_path.is_file():
                raise FileNotFoundError(f"chat log not found: {log_path}")
            stream_messages: list[dict[str, str]] = []
            stream_language: str | None = None
            stream_record_id: str | None = None

            def emit(messages: list[dict[str, str]], record: Any, index_hint: int) -> None:
                nonlocal written, counter
                if not messages:
                    return
                roles = {message["role"] for message in messages}
                if "user" not in roles or "assistant" not in roles:
                    return
                assistant_chars = sum(
                    len(message["content"])
                    for message in messages
                    if message["role"] == "assistant"
                )
                if assistant_chars < min_assistant_chars:
                    return
                explicit = _record_explicit_language(record)
                if english_only and not _is_en_language_tag(explicit):
                    return
                if english_only:
                    if not _looks_english("\n".join(m["content"] for m in messages)):
                        return
                key = hashlib.sha1(
                    "\x1f".join(f"{m['role']}:{m['content']}" for m in messages).encode(
                        "utf-8"
                    )
                ).hexdigest()
                if key in seen:
                    return
                seen.add(key)
                base_id = record.get("id") if isinstance(record, dict) else None
                if not base_id and isinstance(record, dict):
                    base_id = record.get("uuid") or record.get("session_id")
                if base_id:
                    identifier = str(base_id)
                else:
                    identifier = f"{log_path.stem}-{index_hint:05d}"
                identifier = f"{identifier}-{counter}"
                counter += 1
                domain = None
                if isinstance(record, dict):
                    value = record.get("domain")
                    if isinstance(value, str) and value.strip():
                        domain = value.strip()
                if domain is None:
                    domain = _infer_domain("\n".join(m["content"] for m in messages))
                sample = {
                    "id": identifier,
                    "domain": domain,
                    "language": "en",
                    "messages": messages,
                    "split": _fallback_split(identifier),
                }
                sink.write(json.dumps(sample, ensure_ascii=False) + "\n")
                written += 1

            with log_path.open(encoding="utf-8", errors="replace") as source:
                for line_number, line in enumerate(source, 1):
                    text = line.strip()
                    if not text or text.startswith("//"):
                        continue
                    try:
                        record = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, list):
                        for item in record:
                            if isinstance(item, (dict, list)):
                                item_messages = _messages_from_record(item)
                                if item_messages:
                                    emit(item_messages, item if isinstance(item, dict) else None, line_number)
                        continue
                    if not isinstance(record, dict):
                        continue
                    rec_type = str(record.get("type", "")).lower()
                    # Pi session event stream: type=session starts a conversation.
                    if rec_type == "session":
                        if stream_messages:
                            emit(
                                stream_messages,
                                {"id": stream_record_id, "language": stream_language},
                                line_number,
                            )
                        stream_messages = []
                        stream_language = _record_explicit_language(record)
                        stream_record_id = record.get("id") or record.get("sessionId")
                        continue
                    conv_messages = _messages_from_record(record)
                    if conv_messages:
                        if stream_messages:
                            emit(
                                stream_messages,
                                {"id": stream_record_id, "language": stream_language},
                                line_number,
                            )
                            stream_messages = []
                        emit(conv_messages, record, line_number)
                        continue
                    # Pi event line or top-level single-message record.
                    event_obj: Any = record.get("message") if isinstance(record.get("message"), dict) else record
                    role = _role_name(
                        event_obj.get("role") if isinstance(event_obj, dict) else None
                    )
                    if role is not None and isinstance(event_obj, dict):
                        content = event_obj.get("content", event_obj.get("text", ""))
                        msg_text = _content_to_text(content).strip()
                        if msg_text:
                            if (
                                stream_messages
                                and stream_messages[-1]["role"] == role
                            ):
                                stream_messages[-1]["content"] += "\n\n" + msg_text
                            else:
                                stream_messages.append({"role": role, "content": msg_text})
                        if stream_language is None:
                            stream_language = _record_explicit_language(record)
            if stream_messages:
                emit(
                    stream_messages,
                    {"id": stream_record_id, "language": stream_language},
                    0,
                )
    return written


def _collect_http_text(choice: Mapping[str, Any]) -> str:
    message = choice.get("message")
    if isinstance(message, Mapping):
        text = _content_to_text(message.get("content"))
        if text:
            return text
    for key in ("text", "content", "completion"):
        value = choice.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (list, dict)):
            text = _content_to_text(value)
            if text:
                return text
    return ""


def _find_token_ids(choice: Mapping[str, Any], response: Mapping[str, Any]) -> list[int] | None:
    containers: list[Any] = [choice, response]
    message = choice.get("message")
    if isinstance(message, Mapping):
        containers.insert(1, message)
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        for key in (
            "token_ids",
            "output_token_ids",
            "generated_token_ids",
            "completion_token_ids",
            "response_token_ids",
            "output_ids",
        ):
            value = container.get(key)
            if (
                isinstance(value, (list, tuple))
                and value
                and all(isinstance(item, int) for item in value)
            ):
                return [int(item) for item in value]
    return None


def capture_from_http_server(
    base_url: str,
    model_id: str,
    prompts_jsonl: str | os.PathLike[str],
    output_jsonl: str | os.PathLike[str],
    *,
    max_tokens: int = 256,
    timeout: float = 60,
) -> int:
    """Collect real English completions from a running OpenAI-compatible endpoint.

    Reads prompts from ``prompts_jsonl`` (objects with ``messages``/``prompt``/
    ``text``/``content`` or plain JSON strings), sends chat-completion requests
    to ``base_url``, and writes conversation records with ``token_ids`` when
    the server returns them.  Returns the number of successful completions.
    """
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        urls = [base]
    elif base.endswith("/v1"):
        urls = [base + "/chat/completions"]
    else:
        urls = [base + "/v1/chat/completions", base + "/chat/completions"]

    prompt_path = Path(prompts_jsonl)
    out = Path(output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    prompts: list[dict[str, Any]] = []
    with prompt_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            text = line.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                obj = text
            if isinstance(obj, str):
                prompts.append({"id": f"prompt-{line_number:05d}", "messages": [{"role": "user", "content": obj}]})
            elif isinstance(obj, dict):
                if isinstance(obj.get("messages"), list):
                    messages = _normalize_messages(obj["messages"])
                else:
                    content = obj.get("prompt", obj.get("text", obj.get("content", obj.get("input", ""))))
                    messages = _normalize_messages([{"role": "user", "content": content}])
                if not messages:
                    continue
                prompts.append(
                    {
                        "id": obj.get("id") or f"prompt-{line_number:05d}",
                        "domain": obj.get("domain"),
                        "messages": messages,
                    }
                )
    written = 0
    errors: list[str] = []
    with out.open("w", encoding="utf-8") as sink:
        for index, prompt in enumerate(prompts):
            body = {
                "model": model_id,
                "messages": prompt["messages"],
                "max_tokens": int(max_tokens),
                "temperature": 0.0,
                "stream": False,
            }
            payload = json.dumps(body).encode("utf-8")
            response: dict[str, Any] | None = None
            last_error = ""
            for url in urls:
                request = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as reply:
                        raw = reply.read()
                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, dict) and isinstance(parsed.get("choices"), list):
                        response = parsed
                        break
                    last_error = f"{url}: unexpected response shape"
                except urllib.error.HTTPError as exc:
                    last_error = f"{url}: HTTP {exc.code}"
                    if exc.code != 404:
                        break
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                    last_error = f"{url}: {exc}"
            if response is None:
                errors.append(f"{prompt['id']}: {last_error}")
                continue
            choices = response.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                errors.append(f"{prompt['id']}: no choices")
                continue
            choice = choices[0]
            completion = _collect_http_text(choice).strip()
            if not completion:
                errors.append(f"{prompt['id']}: empty completion")
                continue
            messages = list(prompt["messages"]) + [
                {"role": "assistant", "content": completion}
            ]
            identifier = f"{prompt['id']}-{index:05d}"
            record: dict[str, Any] = {
                "id": identifier,
                "domain": prompt.get("domain") or _infer_domain(completion),
                "language": "en",
                "messages": messages,
                "split": _fallback_split(identifier),
                "model": model_id,
                "source": "http_openai",
            }
            token_ids = _find_token_ids(choice, response)
            if token_ids is not None:
                record["token_ids"] = token_ids
            prompt_ids = None
            for container in (choice, response):
                if isinstance(container, dict):
                    for key in ("prompt_token_ids", "input_token_ids", "prompt_ids"):
                        value = container.get(key)
                        if (
                            isinstance(value, list)
                            and value
                            and all(isinstance(item, int) for item in value)
                        ):
                            prompt_ids = [int(item) for item in value]
                            break
                if prompt_ids is not None:
                    break
            if prompt_ids is not None:
                record["prompt_token_ids"] = prompt_ids
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    if written == 0 and prompts:
        raise RuntimeError(
            "No HTTP completion succeeded; errors: " + "; ".join(errors[:5])
        )
    return written


# ---------------------------------------------------------------------------
# Deterministic synthetic dataset
# ---------------------------------------------------------------------------


def create_synthetic_offline_dataset(
    output_dir: str | os.PathLike[str],
    *,
    num_train: int = 8,
    num_eval: int = 2,
    seq_len: int = 128,
    num_aux_layers: int = 3,
    hidden_size: int = 256,
    vocab_size: int = 1024,
    overwrite: bool = True,
    seed: int = 42,
) -> OfflineDataset:
    """Create a deterministic synthetic TorchSpec ``OfflineDataset`` for smoke tests."""
    if num_train < 1:
        raise ValueError("num_train must be at least 1")
    if num_eval < 0:
        raise ValueError("num_eval must be non-negative")
    if seq_len < 2 or num_aux_layers < 1 or hidden_size < 1 or vocab_size < 1:
        raise ValueError("invalid synthetic dataset dimensions")
    capture = {
        "target_model_path": "synthetic-vocab-{}".format(vocab_size),
        "aux_hidden_states_layers": list(range(num_aux_layers)),
        "store_last_hidden_states": True,
        "engine": {"type": "vegajet", "layer_limit": None, "extra_args": {}},
    }
    dataset = OfflineDataset(
        output_dir,
        create=True,
        overwrite=overwrite,
        last_hidden_states_prenorm=False,
        capture=capture,
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def add(split: str, data_id: str) -> None:
        input_ids = torch.randint(
            0, vocab_size, (seq_len,), generator=generator, dtype=torch.int64
        )
        hidden = (
            torch.randn((seq_len, num_aux_layers * hidden_size), generator=generator)
            .mul(0.5)
            .to(torch.bfloat16)
        )
        last_hidden = (
            torch.randn((seq_len, hidden_size), generator=generator)
            .mul(0.5)
            .to(torch.bfloat16)
        )
        dataset.append(
            split,
            data_id=data_id,
            tensors={
                "input_ids": input_ids,
                "hidden_states": hidden,
                "last_hidden_states": last_hidden,
            },
            packed_loss_mask=None,
            metadata={
                "language": "en",
                "domain": "synthetic",
                "source": "synthetic",
            },
        )

    for index in range(num_train):
        add("train", f"synthetic-train-{index:04d}")
    for index in range(num_eval):
        add("eval", f"synthetic-eval-{index:04d}")
    return dataset
