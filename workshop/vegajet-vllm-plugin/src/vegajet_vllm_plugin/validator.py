# SPDX-License-Identifier: AGPL-3.0-only
"""Pre-enqueue eligibility validator for Qwen4-35B-A3B K-quant routed MoE."""
from __future__ import annotations

from typing import Any

from .config import GGML_BLOCK_BYTES, SUPPORTED_QUANT_TYPES


def _dtype_code(dtype: Any) -> int | None:
    name = str(dtype)
    if name in {"torch.float32", "float32"}:
        return 0
    if name in {"torch.float16", "float16"}:
        return 1
    if name in {"torch.bfloat16", "bfloat16"}:
        return 2
    return None


def validate_moe_call(
    x: Any,
    w1: Any,
    w2: Any,
    topk_weights: Any,
    topk_ids: Any,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    w1_offloaded: bool,
    w2_offloaded: bool,
    max_tokens: int,
    *,
    require_cuda: bool = False,
) -> tuple[bool, str, dict[str, int]]:
    """Validate all invariants BEFORE any GPU kernel enqueue.

    Returns (eligible, reason, meta). Never triggers device synchronization.
    """
    if activation != "silu":
        return False, f"unsupported_activation:{activation}", {}
    if w1_offloaded or w2_offloaded:
        return False, "offloaded_weights_unsupported", {}
    if not isinstance(qweight_type, int) or isinstance(qweight_type, bool):
        return False, f"unsupported_w1_quant:{qweight_type}", {}
    if not isinstance(qweight_type2, int) or isinstance(qweight_type2, bool):
        return False, f"unsupported_w2_quant:{qweight_type2}", {}
    if qweight_type not in SUPPORTED_QUANT_TYPES:
        return False, f"unsupported_w1_quant:{qweight_type}", {}
    if qweight_type2 not in SUPPORTED_QUANT_TYPES:
        return False, f"unsupported_w2_quant:{qweight_type2}", {}

    dtype_code = _dtype_code(getattr(x, "dtype", None))
    if dtype_code is None:
        return False, f"unsupported_x_dtype:{getattr(x, 'dtype', None)}", {}
    if str(getattr(w1, "dtype", None)) not in {"torch.uint8", "uint8"}:
        return False, f"unsupported_w1_dtype:{getattr(w1, 'dtype', None)}", {}
    if str(getattr(w2, "dtype", None)) not in {"torch.uint8", "uint8"}:
        return False, f"unsupported_w2_dtype:{getattr(w2, 'dtype', None)}", {}
    if str(getattr(topk_ids, "dtype", None)) not in {"torch.int32", "int32"}:
        return False, f"unsupported_topk_ids_dtype:{getattr(topk_ids, 'dtype', None)}", {}
    if str(getattr(topk_weights, "dtype", None)) not in {"torch.float32", "float32"}:
        return False, f"unsupported_topk_weights_dtype:{getattr(topk_weights, 'dtype', None)}", {}

    if not (
        x.is_contiguous()
        and w1.is_contiguous()
        and w2.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    ):
        return False, "non_contiguous_tensor", {}

    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
        return False, "invalid_tensor_rank", {}

    M, D = int(x.shape[0]), int(x.shape[1])
    if M <= 0 or M > max_tokens:
        return False, f"m_out_of_range:{M}>{max_tokens}", {}
    if D <= 0 or (D % 256) != 0:
        return False, f"hidden_not_mult_256:{D}", {}

    if int(topk_ids.shape[0]) != M or int(topk_weights.shape[0]) != M:
        return False, "topk_batch_mismatch", {}
    top_k = int(topk_ids.shape[1])
    if top_k <= 0 or int(topk_weights.shape[1]) != top_k:
        return False, "topk_k_mismatch", {}

    E1, two_inter, w1_row_bytes = int(w1.shape[0]), int(w1.shape[1]), int(w1.shape[2])
    E2, w2_rows, w2_row_bytes = int(w2.shape[0]), int(w2.shape[1]), int(w2.shape[2])
    if E1 <= 0 or E1 != E2:
        return False, f"expert_count_mismatch:{E1}!={E2}", {}
    if two_inter <= 0 or (two_inter % 2) != 0:
        return False, f"w1_rows_not_even:{two_inter}", {}
    inter = two_inter // 2
    if (inter % 256) != 0:
        return False, f"inter_not_mult_256:{inter}", {}
    if w2_rows != D:
        return False, f"w2_rows_mismatch:{w2_rows}!={D}", {}

    exp_w1_rb = (D // 256) * GGML_BLOCK_BYTES[int(qweight_type)]
    exp_w2_rb = (inter // 256) * GGML_BLOCK_BYTES[int(qweight_type2)]
    if w1_row_bytes != exp_w1_rb:
        return False, f"w1_row_bytes_mismatch:{w1_row_bytes}!={exp_w1_rb}", {}
    if w2_row_bytes != exp_w2_rb:
        return False, f"w2_row_bytes_mismatch:{w2_row_bytes}!={exp_w2_rb}", {}

    # Device consistency check (without opening any GPU)
    devs = {
        str(getattr(t, "device", "cpu"))
        for t in (x, w1, w2, topk_ids, topk_weights)
    }
    if len(devs) != 1:
        return False, f"device_mismatch:{sorted(devs)}", {}
    dev_str = next(iter(devs))
    if require_cuda and not dev_str.startswith("cuda"):
        return False, f"non_cuda_device:{dev_str}", {}

    return True, "ok", {
        "M": M,
        "D": D,
        "inter": inter,
        "num_experts": E1,
        "top_k": top_k,
        "w13_type": int(qweight_type),
        "w2_type": int(qweight_type2),
        "dtype_code": dtype_code,
    }
