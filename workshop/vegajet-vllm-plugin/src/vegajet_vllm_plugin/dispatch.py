# SPDX-License-Identifier: AGPL-3.0-only
"""Version- and signature-checked vLLM GGUF MoE dispatch wrapper with strict fallback."""
from __future__ import annotations

import inspect
import json
import logging
import os
import threading
import time
from typing import Any, Callable

from .config import PINNED_HOST_WHEEL_PREFIX, PluginConfig, read_config
from .native import hip_launch_moe, load_manifest, verify_hsaco_integrity
from .validator import validate_moe_call

logger = logging.getLogger("vegajet_vllm_plugin")

EXPECTED_FUSED_MOE_PARAMS = (
    "x",
    "w1",
    "w2",
    "topk_weights",
    "topk_ids",
    "qweight_type",
    "qweight_type2",
    "activation",
    "w1_offloaded",
    "w2_offloaded",
    "expert_cache_default",
    "expert_cache_decode_tokens",
    "expert_cache_auto_staging",
)

_STATE_LOCK = threading.Lock()
_INSTALLED = False
_DECLINED_REASON: str | None = None
_ORIG_FUSED_MOE: Callable[..., Any] | None = None
_FAILED_CLOSED = False
_FAILED_CLOSED_REASON: str | None = None
_STATS: dict[str, Any] = {
    "vegajet_hits": 0,
    "stock_passthrough": 0,
    "unsupported_fallback": 0,
    "unsupported_reasons": {},
    "launch_errors": 0,
    "last_symbol": None,
    "last_hsaco_sha256": None,
}


def _symbol_for_types(w13_type: int, w2_type: int) -> str:
    names = {12: "vj_q4x_gemv_q4k", 13: "vj_q4x_gemv_q5k", 14: "vj_q4x_gemv_q6k"}
    return f"{names.get(w13_type, '?')}+{names.get(w2_type, '?')}"


def _current_rank() -> int:
    try:
        import torch.distributed as dist  # noqa: PLC0415

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001
        pass
    for env_key in ("RANK", "LOCAL_RANK", "VLLM_WORKER_RANK"):
        v = os.environ.get(env_key)
        if v is not None and v.isdigit():
            return int(v)
    return 0


def _emit_proof(cfg: PluginConfig, record: dict[str, Any]) -> None:
    if not (cfg.diag or cfg.proof_log_path):
        return
    # Never log prompt/output content: only structural dispatch metadata.
    safe_record = {
        "ts_ns": time.time_ns(),
        "pid": os.getpid(),
        "rank": _current_rank(),
        **record,
    }
    line = json.dumps(safe_record, sort_keys=True)
    if cfg.proof_log_path:
        try:
            with open(cfg.proof_log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
    if cfg.diag:
        logger.info("VEGAJET_DISPATCH %s", line)


def _record_unsupported(reason: str) -> None:
    with _STATE_LOCK:
        _STATS["unsupported_fallback"] += 1
        reasons = _STATS["unsupported_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1


def make_wrapper(
    orig_fn: Callable[..., Any],
    *,
    gpu_executor: Callable[..., tuple[Any, str]] | None = None,
    torch_mod: Any = None,
) -> Callable[..., Any]:
    """Build a wrapper around _fused_moe_gguf preserving stock callable and fail-closed safety."""

    def _vegajet_fused_moe_gguf(
        x: Any,
        w1: Any,
        w2: Any,
        topk_weights: Any,
        topk_ids: Any,
        qweight_type: int,
        qweight_type2: int,
        activation: str,
        w1_offloaded: bool = False,
        w2_offloaded: bool = False,
        expert_cache_default: bool = False,
        expert_cache_decode_tokens: int = 1,
        expert_cache_auto_staging: bool = False,
    ) -> Any:
        global _FAILED_CLOSED, _FAILED_CLOSED_REASON
        cfg = read_config()
        if not cfg.enabled:
            with _STATE_LOCK:
                _STATS["stock_passthrough"] += 1
            return orig_fn(
                x, w1, w2, topk_weights, topk_ids,
                qweight_type, qweight_type2, activation,
                w1_offloaded, w2_offloaded,
                expert_cache_default, expert_cache_decode_tokens,
                expert_cache_auto_staging,
            )

        if _FAILED_CLOSED:
            _record_unsupported("failed_closed_latch")
            return orig_fn(
                x, w1, w2, topk_weights, topk_ids,
                qweight_type, qweight_type2, activation,
                w1_offloaded, w2_offloaded,
                expert_cache_default, expert_cache_decode_tokens,
                expert_cache_auto_staging,
            )

        eligible, reason, meta = validate_moe_call(
            x, w1, w2, topk_weights, topk_ids,
            qweight_type, qweight_type2, activation,
            w1_offloaded, w2_offloaded,
            max_tokens=cfg.max_tokens,
            require_cuda=(gpu_executor is None),
        )
        if not eligible:
            # Pre-load HSACO module + workspace outside graph capture during eager warmup (e.g. prefill M > max_tokens)
            if gpu_executor is None and reason.startswith("m_out_of_range:") and getattr(x, "is_cuda", False):
                try:
                    tmod = torch_mod
                    if tmod is None:
                        import torch as tmod  # noqa: PLC0415
                    if not tmod.cuda.is_current_stream_capturing():
                        from .native import _get_workspace, ensure_hip_module_loaded  # noqa: PLC0415

                        dev_idx = x.device.index if x.device.index is not None else 0
                        with tmod.cuda.device(x.device):
                            ensure_hip_module_loaded(dev_idx)
                            if x.ndim == 2 and w1.ndim == 3 and topk_ids.ndim == 2:
                                _get_workspace(
                                    tmod,
                                    x.device,
                                    cfg.max_tokens,
                                    int(x.shape[1]),
                                    int(w1.shape[1]) // 2,
                                    int(topk_ids.shape[1]),
                                )
                except Exception:  # noqa: BLE001
                    pass
            _record_unsupported(reason)
            _emit_proof(cfg, {
                "event": "unsupported_fallback",
                "reason": reason,
                "w13_type": int(qweight_type),
                "w2_type": int(qweight_type2),
            })
            return orig_fn(
                x, w1, w2, topk_weights, topk_ids,
                qweight_type, qweight_type2, activation,
                w1_offloaded, w2_offloaded,
                expert_cache_default, expert_cache_decode_tokens,
                expert_cache_auto_staging,
            )

        # Never allocate workspace or load HSACO inside HIP graph capture (prevents graph-pool corruption)
        if gpu_executor is None:
            tmod = torch_mod
            if tmod is None:
                import torch as tmod  # noqa: PLC0415
            if tmod.cuda.is_current_stream_capturing():
                from .native import is_ready_for_capture  # noqa: PLC0415

                if not is_ready_for_capture(
                    x.device, max(cfg.max_tokens, meta["M"]), meta["D"], meta["inter"], meta["top_k"]
                ):
                    _record_unsupported("capture_before_eager_init")
                    return orig_fn(
                        x, w1, w2, topk_weights, topk_ids,
                        qweight_type, qweight_type2, activation,
                        w1_offloaded, w2_offloaded,
                        expert_cache_default, expert_cache_decode_tokens,
                        expert_cache_auto_staging,
                    )

        try:
            if gpu_executor is not None:
                out, hsaco_sha = gpu_executor(
                    x, w1, w2, topk_ids, topk_weights, meta, cfg.max_tokens
                )
            else:
                tmod = torch_mod
                if tmod is None:
                    import torch as tmod  # noqa: PLC0415
                out, hsaco_sha = hip_launch_moe(
                    tmod, x, w1, w2, topk_ids, topk_weights, meta, cfg.max_tokens
                )
        except Exception as exc:  # noqa: BLE001
            # Fail closed on any GPU launch error; never silently repeat faults.
            with _STATE_LOCK:
                _FAILED_CLOSED = True
                _FAILED_CLOSED_REASON = str(exc)
                _STATS["launch_errors"] += 1
            _emit_proof(cfg, {
                "event": "launch_error_fail_closed",
                "error": str(exc),
                "shape": [meta["M"], meta["D"], meta["inter"], meta["top_k"]],
                "w13_type": meta["w13_type"],
                "w2_type": meta["w2_type"],
            })
            logger.error("VegaJet GPU launch failed; latching fail-closed to stock: %s", exc)
            return orig_fn(
                x, w1, w2, topk_weights, topk_ids,
                qweight_type, qweight_type2, activation,
                w1_offloaded, w2_offloaded,
                expert_cache_default, expert_cache_decode_tokens,
                expert_cache_auto_staging,
            )

        sym = _symbol_for_types(meta["w13_type"], meta["w2_type"])
        with _STATE_LOCK:
            _STATS["vegajet_hits"] += 1
            _STATS["last_symbol"] = sym
            _STATS["last_hsaco_sha256"] = hsaco_sha
            hit_num = _STATS["vegajet_hits"]
        _emit_proof(cfg, {
            "event": "vegajet_dispatch",
            "hit": hit_num,
            "symbol": sym,
            "hsaco_sha256": hsaco_sha,
            "shape": [meta["M"], meta["D"], meta["inter"], meta["top_k"]],
            "w13_type": meta["w13_type"],
            "w2_type": meta["w2_type"],
        })
        return out

    _vegajet_fused_moe_gguf._vegajet_wrapped = True  # type: ignore[attr-defined]
    _vegajet_fused_moe_gguf._vegajet_orig = orig_fn  # type: ignore[attr-defined]
    return _vegajet_fused_moe_gguf


def check_host_compatibility(vllm_version: str, gguf_mod: Any, cfg: PluginConfig) -> tuple[bool, str]:
    if not cfg.allow_version_mismatch and not vllm_version.startswith(PINNED_HOST_WHEEL_PREFIX):
        return False, f"vllm_version_mismatch:{vllm_version}!=prefix:{PINNED_HOST_WHEEL_PREFIX}"
    fn = getattr(gguf_mod, "_fused_moe_gguf", None)
    if fn is None or not callable(fn):
        return False, "missing_symbol:_fused_moe_gguf"
    sig = inspect.signature(fn)
    params = tuple(sig.parameters.keys())
    if params != EXPECTED_FUSED_MOE_PARAMS:
        return False, f"signature_mismatch:got={params}"
    if not hasattr(gguf_mod, "GGUFMoEMethod"):
        return False, "missing_symbol:GGUFMoEMethod"
    try:
        verify_hsaco_integrity()
    except Exception as exc:  # noqa: BLE001
        return False, f"hsaco_integrity_failed:{exc}"
    return True, "ok"


def install_gguf_moe_wrapper(
    *,
    vllm_version: str | None = None,
    gguf_mod: Any = None,
    gpu_executor: Callable[..., tuple[Any, str]] | None = None,
) -> tuple[bool, str]:
    """Idempotently install the local wrapper on vllm's GGUF MoE function."""
    global _INSTALLED, _DECLINED_REASON, _ORIG_FUSED_MOE
    cfg = read_config()
    with _STATE_LOCK:
        if _INSTALLED:
            return True, "already_installed"

    if vllm_version is None or gguf_mod is None:
        try:
            import vllm  # noqa: PLC0415
            from vllm.model_executor.layers.quantization import gguf as real_gguf  # noqa: PLC0415

            vllm_version = vllm_version or getattr(vllm, "__version__", "unknown")
            gguf_mod = gguf_mod or real_gguf
        except Exception as exc:  # noqa: BLE001
            reason = f"vllm_import_unavailable:{exc}"
            with _STATE_LOCK:
                _DECLINED_REASON = reason
            logger.warning("VegaJet plugin declining override: %s", reason)
            return False, reason

    ok, reason = check_host_compatibility(vllm_version, gguf_mod, cfg)
    if not ok:
        with _STATE_LOCK:
            _DECLINED_REASON = reason
        logger.warning("VegaJet plugin declining override: %s", reason)
        return False, reason

    orig_fn = getattr(gguf_mod, "_fused_moe_gguf")
    if getattr(orig_fn, "_vegajet_wrapped", False):
        with _STATE_LOCK:
            _INSTALLED = True
            _DECLINED_REASON = None
        return True, "already_wrapped"

    wrapped = make_wrapper(orig_fn, gpu_executor=gpu_executor)
    setattr(gguf_mod, "_fused_moe_gguf", wrapped)
    # Also override the torch.library CUDA dispatch impl so torch.compile & HIP graphs invoke our wrapper
    if gpu_executor is None:
        try:
            from vllm.platforms import current_platform  # noqa: PLC0415
            from vllm.utils.torch_utils import vllm_lib  # noqa: PLC0415

            vllm_lib.impl("_fused_moe_gguf", wrapped, dispatch_key=current_platform.dispatch_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not override vllm_lib._fused_moe_gguf dispatch impl: %s", exc)
    with _STATE_LOCK:
        _INSTALLED = True
        _DECLINED_REASON = None
        _ORIG_FUSED_MOE = orig_fn

    manifest = load_manifest()
    _emit_proof(cfg, {
        "event": "plugin_registered",
        "enabled": cfg.enabled,
        "vllm_version": vllm_version,
        "hsaco_sha256": manifest["hsaco_sha256"],
    })
    return True, "installed"


def get_status() -> dict[str, Any]:
    with _STATE_LOCK:
        return {
            "installed": _INSTALLED,
            "declined_reason": _DECLINED_REASON,
            "failed_closed": _FAILED_CLOSED,
            "failed_closed_reason": _FAILED_CLOSED_REASON,
            "config": read_config().__dict__,
            "stats": {
                **_STATS,
                "unsupported_reasons": dict(_STATS["unsupported_reasons"]),
            },
        }


def reset_for_testing() -> None:
    global _INSTALLED, _DECLINED_REASON, _ORIG_FUSED_MOE, _FAILED_CLOSED, _FAILED_CLOSED_REASON
    with _STATE_LOCK:
        _INSTALLED = False
        _DECLINED_REASON = None
        _ORIG_FUSED_MOE = None
        _FAILED_CLOSED = False
        _FAILED_CLOSED_REASON = None
        _STATS.update({
            "vegajet_hits": 0,
            "stock_passthrough": 0,
            "unsupported_fallback": 0,
            "unsupported_reasons": {},
            "launch_errors": 0,
            "last_symbol": None,
            "last_hsaco_sha256": None,
        })
