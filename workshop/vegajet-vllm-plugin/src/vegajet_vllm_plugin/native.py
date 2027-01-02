# SPDX-License-Identifier: AGPL-3.0-only
"""Native HSACO / HIP adapter and CPU reference oracle bindings."""
from __future__ import annotations

import ctypes
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MANIFEST_PATH = ARTIFACTS_DIR / "hsaco_manifest.json"
HSACO_PATH = ARTIFACTS_DIR / "vj_qwen4_moe_gfx906.hsaco"
LIB_PATH = ARTIFACTS_DIR / "libvj_qwen4_moe.so"

_LOCK = threading.RLock()
_LIB: ctypes.CDLL | None = None
_MANIFEST: dict[str, Any] | None = None
_VERIFIED_SHA: str | None = None
_LOADED_DEVICES: set[int] = set()
_WORKSPACES: dict[tuple[Any, ...], dict[str, Any]] = {}


def load_manifest() -> dict[str, Any]:
    global _MANIFEST
    with _LOCK:
        if _MANIFEST is None:
            if not MANIFEST_PATH.is_file():
                raise RuntimeError(f"Missing HSACO manifest: {MANIFEST_PATH}")
            _MANIFEST = json.loads(MANIFEST_PATH.read_text())
        return _MANIFEST


def verify_hsaco_integrity() -> str:
    manifest = load_manifest()
    if not HSACO_PATH.is_file():
        raise RuntimeError(f"Missing HSACO binary: {HSACO_PATH}")
    actual = hashlib.sha256(HSACO_PATH.read_bytes()).hexdigest()
    expected = manifest["hsaco_sha256"]
    if actual != expected:
        raise RuntimeError(f"HSACO SHA256 mismatch: actual={actual} expected={expected}")
    if manifest.get("violations"):
        raise RuntimeError(f"HSACO manifest has gate violations: {manifest['violations']}")
    return actual


def _get_lib() -> ctypes.CDLL:
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return _LIB
        if not LIB_PATH.is_file():
            raise RuntimeError(f"Missing native adapter library: {LIB_PATH}")
        lib = ctypes.CDLL(str(LIB_PATH))

        lib.vj_last_error.argtypes = []
        lib.vj_last_error.restype = ctypes.c_char_p

        lib.vj_abi_version.argtypes = []
        lib.vj_abi_version.restype = ctypes.c_int

        lib.vj_hip_load_module.argtypes = [ctypes.c_char_p]
        lib.vj_hip_load_module.restype = ctypes.c_int

        lib.vj_hip_unload_all.argtypes = []
        lib.vj_hip_unload_all.restype = ctypes.c_int

        lib.vj_hip_launch_moe.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.vj_hip_launch_moe.restype = ctypes.c_int

        lib.vj_cpu_moe_oracle.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.vj_cpu_moe_oracle.restype = ctypes.c_int

        if lib.vj_abi_version() != 1:
            raise RuntimeError(f"Unexpected native ABI version: {lib.vj_abi_version()}")
        _LIB = lib
        return lib


def ensure_hip_module_loaded(device_index: int) -> str:
    """Load HSACO on current HIP device outside graph capture. Returns HSACO SHA256."""
    global _VERIFIED_SHA
    if device_index in _LOADED_DEVICES and _VERIFIED_SHA is not None:
        return _VERIFIED_SHA
    with _LOCK:
        if _VERIFIED_SHA is None:
            _VERIFIED_SHA = verify_hsaco_integrity()
        if device_index in _LOADED_DEVICES:
            return _VERIFIED_SHA
        lib = _get_lib()
        rc = lib.vj_hip_load_module(str(HSACO_PATH).encode("utf-8"))
        if rc != 0:
            err = lib.vj_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"vj_hip_load_module rc={rc}: {err}")
        _LOADED_DEVICES.add(device_index)
        return _VERIFIED_SHA


def _get_workspace(torch_mod: Any, device: Any, max_m: int, D: int, inter: int, top_k: int) -> dict[str, Any]:
    key = (str(device), max_m, D, inter, top_k)
    with _LOCK:
        ws = _WORKSPACES.get(key)
        if ws is not None:
            return ws
        slots = max_m * top_k
        ws = {
            "xq": torch_mod.empty((max_m, D), dtype=torch_mod.int8, device=device),
            "xd": torch_mod.empty((max_m, D // 32), dtype=torch_mod.int64, device=device),
            "gate_up": torch_mod.empty((slots, 2 * inter), dtype=torch_mod.float32, device=device),
            "mid_q": torch_mod.empty((slots, inter), dtype=torch_mod.int8, device=device),
            "mid_d": torch_mod.empty((slots, inter // 32), dtype=torch_mod.int64, device=device),
            "down": torch_mod.empty((slots, D), dtype=torch_mod.float32, device=device),
        }
        _WORKSPACES[key] = ws
        return ws


def is_ready_for_capture(device: Any, max_m: int, D: int, inter: int, top_k: int) -> bool:
    dev_idx = device.index if device.index is not None else 0
    key = (str(device), max_m, D, inter, top_k)
    with _LOCK:
        return (dev_idx in _LOADED_DEVICES) and (key in _WORKSPACES)


def hip_launch_moe(
    torch_mod: Any,
    x: Any,
    w1: Any,
    w2: Any,
    topk_ids: Any,
    topk_weights: Any,
    meta: dict[str, int],
    max_tokens: int,
) -> tuple[Any, str]:
    """Execute the VegaJet gfx906 HSACO kernels on the current PyTorch HIP stream."""
    device = x.device
    dev_idx = device.index if device.index is not None else 0
    with torch_mod.cuda.device(device):
        sha = ensure_hip_module_loaded(dev_idx)

        M = meta["M"]
        D = meta["D"]
        inter = meta["inter"]
        num_experts = meta["num_experts"]
        top_k = meta["top_k"]
        ws = _get_workspace(torch_mod, device, max(max_tokens, M), D, inter, top_k)
        out = torch_mod.empty_like(x)
        stream_u64 = int(torch_mod.cuda.current_stream(device).cuda_stream)

        lib = _get_lib()
        rc = lib.vj_hip_launch_moe(
            int(x.data_ptr()),
            int(w1.data_ptr()),
            int(w2.data_ptr()),
            int(topk_ids.data_ptr()),
            int(topk_weights.data_ptr()),
            int(out.data_ptr()),
            int(ws["xq"].data_ptr()),
            int(ws["xd"].data_ptr()),
            int(ws["gate_up"].data_ptr()),
            int(ws["mid_q"].data_ptr()),
            int(ws["mid_d"].data_ptr()),
            int(ws["down"].data_ptr()),
            M,
            D,
            inter,
            num_experts,
            top_k,
            meta["w13_type"],
            meta["w2_type"],
            meta["dtype_code"],
            stream_u64,
        )
        if rc != 0:
            raw_err = lib.vj_last_error()
            err = raw_err.decode("utf-8", errors="replace") if raw_err else "unknown"
            raise RuntimeError(f"vj_hip_launch_moe rc={rc}: {err}")
        return out, sha


def cpu_moe_oracle(
    x_f32: Any,
    w13_u8: Any,
    w2_u8: Any,
    topk_ids_i32: Any,
    topk_weights_f32: Any,
    w13_type: int,
    w2_type: int,
) -> Any:
    """Run the compiled C++ CPU reference oracle (numpy arrays, zero GPU access)."""
    import numpy as np

    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    w13_c = np.ascontiguousarray(w13_u8, dtype=np.uint8)
    w2_c = np.ascontiguousarray(w2_u8, dtype=np.uint8)
    ids_c = np.ascontiguousarray(topk_ids_i32, dtype=np.int32)
    wts_c = np.ascontiguousarray(topk_weights_f32, dtype=np.float32)

    M, D = x_c.shape
    num_experts, two_inter, _ = w13_c.shape
    inter = two_inter // 2
    top_k = ids_c.shape[1]
    out = np.empty((M, D), dtype=np.float32)

    lib = _get_lib()
    rc = lib.vj_cpu_moe_oracle(
        x_c.ctypes.data,
        w13_c.ctypes.data,
        w2_c.ctypes.data,
        ids_c.ctypes.data,
        wts_c.ctypes.data,
        out.ctypes.data,
        M,
        D,
        inter,
        num_experts,
        top_k,
        int(w13_type),
        int(w2_type),
    )
    if rc != 0:
        err = lib.vj_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"vj_cpu_moe_oracle rc={rc}: {err}")
    return out
