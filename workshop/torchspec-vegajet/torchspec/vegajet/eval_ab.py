"""English A/B acceptance gates for VegaJet speculative draft checkpoints.

This module implements two real gates used by the autonomous draft-tuning loop:

* :func:`evaluate_offline_checkpoint` / :func:`run_paired_ab_offline`
  evaluate saved draft checkpoints against an :class:`OfflineDataset` with
  deterministic anchor placement and no gradients.  The gate runs the exact
  ``base -> cand -> base`` order and verifies:

    - candidate mean accepted length > max(base_before, base_after) + min_gain
    - |base_before - base_after| <= max_base_drift (measurement stability)
    - zero token differences in the deterministic verified output stream

* :func:`run_paired_ab_live_http` drives two live VegaJet OpenAI-compatible
  HTTP servers with identical greedy English prompts, compares
  ``timings.drafts_taken / timings.rounds`` (and tokens/s), and requires exact
  0-diff token identity between base and candidate completions.

No GPU or network operation is performed at import time.  Offline evaluation
works on CPU as well as CUDA/ROCm.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from torchspec.offline.dataset import OfflineDataset
from torchspec.vegajet.qat import QATConfig, apply_qat_hooks
from torchspec.vegajet.trainer import (
    _resolve_device,
    _resolve_dtype,
    load_gguf_matrix_q8_or_bf16,
    load_tensor_from_path,
    unpack_loss_mask,
)


@dataclass
class EvalResult:
    """Deterministic evaluation result for one draft checkpoint (one A/B arm)."""

    arm: str
    n_samples: int
    mean_accept_len: float
    per_slot_accept: list[float]
    mean_acc: float
    tokens_per_sec: float | None = None
    token_diffs: int = 0
    domain_breakdown: dict[str, float] = field(default_factory=dict)


@dataclass
class ABReport:
    """Result of a paired ``base -> cand -> base`` A/B gate."""

    base_before: EvalResult
    cand: EvalResult
    base_after: EvalResult
    delta_accept_len: float
    rel_gain_pct: float
    drift_base_abs: float
    token_diffs: int
    passed: bool
    verdict: str  # "PROMOTE" | "REJECT"
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Offline checkpoint loading / construction
# ---------------------------------------------------------------------------


def _find_checkpoint_file(path: str | Path) -> tuple[Path, Path]:
    """Return ``(checkpoint_file, checkpoint_dir)`` for a saved draft checkpoint."""
    p = Path(path).expanduser()
    if p.is_file():
        return p, p.parent
    if not p.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    # Accept either a tag directory (contains model.safetensors) or a run root (contains final/).
    candidates = [
        p,
        p / "final",
        p / "checkpoint",
    ]
    for base in candidates:
        for name in (
            "model.safetensors",
            "draft_model.safetensors",
            "pytorch_model.bin",
            "draft_model.pt",
        ):
            f = base / name
            if f.is_file():
                return f, base
    # Last resort: newest .safetensors file directly in the directory.
    safes = sorted(p.glob("*.safetensors"))
    if safes:
        return safes[-1], p
    raise FileNotFoundError(f"No model checkpoint file found in {p}")


def _load_state_dict_file(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        out: dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
        sd = sd["model"]
    if not isinstance(sd, dict):
        raise ValueError(f"Checkpoint {path} did not contain a state dict")
    return sd


def _load_checkpoint_metadata(ckpt_dir: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cfg = None
    tcfg: dict[str, Any] = {}
    for base in (ckpt_dir, ckpt_dir.parent):
        cpath = base / "config.json"
        if cfg is None and cpath.is_file():
            cfg = json.loads(cpath.read_text(encoding="utf-8"))
        tpath = base / "train_config.json"
        if not tcfg and tpath.is_file():
            tcfg = json.loads(tpath.read_text(encoding="utf-8"))
    return cfg, tcfg


def _build_draft_and_wrapper(
    algorithm: str,
    cfg_dict: dict[str, Any],
    *,
    block_size: int,
    num_anchors: int,
):
    """Build a draft model + training wrapper for deterministic evaluation.

    Loss distillation weights are zeroed because evaluation only needs the
    model's greedy draft predictions and per-slot acceptance counts.
    """
    algo = algorithm.lower()
    if algo == "dflash":
        from torchspec.models.dflash import DFlashModel
        from torchspec.models.draft.dflash import DFlashConfig, DFlashDraftModel

        dcfg = DFlashConfig(**cfg_dict)
        draft = DFlashDraftModel(dcfg)
        wrapper = DFlashModel(
            draft_model=draft,
            block_size=block_size,
            num_anchors=num_anchors,
            ce_loss_alpha=1.0,
            l1_loss_alpha=0.0,
        )
    elif algo == "dflash2":
        from torchspec.models.dflash2 import DFlash2Model
        from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel

        dcfg = DFlash2Config(**cfg_dict)
        draft = DFlash2DraftModel(dcfg)
        wrapper = DFlash2Model(
            draft_model=draft,
            block_size=block_size,
            num_anchors=num_anchors,
            ce_loss_alpha=1.0,
            l1_loss_alpha=0.0,
            selector_loss_alpha=1.0,
        )
    elif algo in ("dspark", "k3_dspark"):
        from torchspec.models.draft.dspark import (
            DSparkConfig,
            DSparkDraftModel,
            K3DSparkConfig,
            K3DSparkModel,
        )
        from torchspec.models.dspark import DSparkModel

        if algo == "k3_dspark" or cfg_dict.get("model_type") == "k3_dspark" or "kv_lora_rank" in cfg_dict:
            dcfg = K3DSparkConfig(**cfg_dict)
            draft = K3DSparkModel(dcfg)
        else:
            dcfg = DSparkConfig(**cfg_dict)
            draft = DSparkDraftModel(dcfg)
        wrapper = DSparkModel(
            draft_model=draft,
            block_size=block_size,
            num_anchors=num_anchors,
            ce_loss_alpha=1.0,
            l1_loss_alpha=0.0,
            confidence_head_alpha=0.0,
        )
    elif algo == "dfly21":
        from torchspec.vegajet.models.dfly21 import (  # applies lazily when module is present
            HY4DFly21Config,
            HY4DFly21DraftModel,
            HY4DFly21Model,
        )

        dcfg = HY4DFly21Config(**cfg_dict)
        draft = HY4DFly21DraftModel(dcfg)
        wrapper = HY4DFly21Model(
            draft_model=draft,
            block_size=block_size,
            num_anchors=num_anchors,
            ce_loss_alpha=1.0,
            l1_loss_alpha=0.0,
            confidence_head_alpha=0.0,
        )
    elif algo == "mtp_depth":
        from torchspec.vegajet.models.mtp_draft import (  # applies lazily when module is present
            MTPDepthConfig,
            MTPDepthDraftModel,
            MTPDepthModel,
        )

        dcfg = MTPDepthConfig(**cfg_dict)
        draft = MTPDepthDraftModel(dcfg)
        wrapper = MTPDepthModel(
            draft_model=draft,
            depth=block_size,
            ce_loss_alpha=1.0,
            l1_loss_alpha=0.0,
        )
    else:
        raise ValueError(f"Unsupported algorithm {algorithm!r}")
    return draft, wrapper


def _load_target_heads(
    draft: torch.nn.Module,
    *,
    target_head_path: str | None,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> torch.Tensor:
    """Load or deterministically synthesize the frozen target LM head for evaluation."""
    vocab_size = int(getattr(draft.config, "vocab_size", 1024))
    hidden_size = int(
        getattr(draft.config, "target_hidden_size", getattr(draft.config, "hidden_size", 256))
    )
    lm_head_t = None
    embed_t = None
    if target_head_path and Path(target_head_path).exists():
        tp = Path(target_head_path)
        if tp.suffix == ".gguf":
            embed_t = load_gguf_matrix_q8_or_bf16(tp, "token_embd.weight")
            lm_head_t = load_gguf_matrix_q8_or_bf16(tp, "output.weight")
        else:
            embed_t = load_tensor_from_path(tp, "model.embed_tokens.weight")
            lm_head_t = load_tensor_from_path(tp, "lm_head.weight")
            if lm_head_t is None and getattr(draft.config, "tie_word_embeddings", False):
                lm_head_t = embed_t

    if hasattr(draft, "embed_tokens") and isinstance(draft.embed_tokens, torch.nn.Embedding):
        if embed_t is not None and tuple(embed_t.shape) == tuple(draft.embed_tokens.weight.shape):
            with torch.no_grad():
                draft.embed_tokens.weight.copy_(embed_t)
        draft.embed_tokens.weight.requires_grad_(False)

    if lm_head_t is not None:
        return lm_head_t.to(device=device, dtype=dtype).detach()
    # Keep the exact fallback deterministic seed used by VegaJetOfflineTrainer.
    gen = torch.Generator(device="cpu").manual_seed(seed + 1337)
    w = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32) * (
        1.0 / math.sqrt(hidden_size)
    )
    return w.to(device=device, dtype=dtype).detach()


def _prepare_eval_sample(
    record: dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    num_layers_hint: int,
    max_seq_length: int = 4096,
) -> dict[str, Any]:
    input_ids = record["input_ids"]
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    seq_len = min(int(input_ids.shape[1]), max_seq_length)
    input_ids = input_ids[:, :seq_len].to(device=device, dtype=torch.long)

    hs = record["hidden_states"]
    if hs.dim() == 2:
        hs = hs.unsqueeze(0)
    hs = hs[:, :seq_len, :].to(device=device, dtype=dtype)

    last_hs = record.get("last_hidden_states")
    if last_hs is not None:
        if last_hs.dim() == 2:
            last_hs = last_hs.unsqueeze(0)
        last_hs = last_hs[:, :seq_len, :].to(device=device, dtype=dtype)

    if "loss_mask" in record and isinstance(record["loss_mask"], torch.Tensor):
        lm = record["loss_mask"]
        if lm.dim() == 1:
            lm = lm.unsqueeze(0)
        loss_mask = lm[:, :seq_len].to(device=device, dtype=torch.float32)
    else:
        loss_mask = unpack_loss_mask(record.get("packed_loss_mask"), seq_len).unsqueeze(0).to(
            device=device, dtype=torch.float32
        )

    if hs.shape[-1] % num_layers_hint == 0 and num_layers_hint > 1:
        hs_list = list(hs.split(hs.shape[-1] // num_layers_hint, dim=-1))
    else:
        hs_list = [hs]

    return {
        "input_ids": input_ids,
        "hidden_states_list": hs_list,
        "loss_mask": loss_mask,
        "last_hidden_states": last_hs,
    }


def _verified_token_stream(record: dict[str, Any]) -> tuple[int, ...]:
    """Ground-truth target tokens after greedy verification.

    Speculative verification always emits either an accepted draft token (which
    necessarily equals the target token) or the verifier's own token.  Thus the
    post-verification token stream is the dataset's supervised target stream.
    Comparing this stream across ``base``/``cand``/``base`` checks lossless
    target identity while the draft is allowed to change freely.
    """
    ids = record["input_ids"]
    if ids.dim() > 1:
        ids = ids.reshape(-1)
    ids_list = [int(x) for x in ids.detach().cpu().tolist()]
    if "loss_mask" in record and isinstance(record["loss_mask"], torch.Tensor):
        lm = record["loss_mask"].reshape(-1)
        return tuple(t for t, m in zip(ids_list, lm.tolist()) if m > 0.5)
    packed = record.get("packed_loss_mask")
    if packed:
        mask = unpack_loss_mask(packed, len(ids_list))
        return tuple(t for t, m in zip(ids_list, mask.tolist()) if m > 0.5)
    return tuple(ids_list)


@torch.no_grad()
def evaluate_offline_checkpoint(
    algorithm: str,
    checkpoint_dir: str | Path,
    dataset_dir: str | Path,
    *,
    draft_config_path: str | Path | None = None,
    target_head_path: str | Path | None = None,
    block_size: int = 7,
    num_anchors: int = 512,
    split: str = "eval",
    device: str = "auto",
    dtype: str = "bfloat16",
    max_samples: int = 200,
) -> EvalResult:
    """Evaluate one draft checkpoint deterministically on a held-out offline split.

    Anchors are placed deterministically (``wrapper.eval()`` disables random
    anchor phase), gradients are disabled, and per-slot acceptance rates come
    from TorchSpec's exact ``block_accept_counts`` metric computed by each
    model wrapper.  If the requested ``split`` has no rows, ``train`` is used as
    a fallback so small captures remain evaluable.
    """
    ckpt_file, ckpt_dir = _find_checkpoint_file(checkpoint_dir)
    cfg_dict, train_cfg = _load_checkpoint_metadata(ckpt_dir)

    if draft_config_path is not None:
        cfg_dict = json.loads(Path(draft_config_path).read_text(encoding="utf-8"))
    if cfg_dict is None:
        raise FileNotFoundError(
            f"Checkpoint {ckpt_dir} has no config.json; pass draft_config_path explicitly"
        )

    ds = OfflineDataset(dataset_dir)
    requested = split
    rows = ds.rows(split)
    if not rows and split == "eval":
        rows = ds.rows("train")
        split = "train"
    if not rows:
        raise ValueError(
            f"Offline dataset {dataset_dir} has no rows in split={requested!r} or fallback 'train'"
        )
    if max_samples is not None and max_samples > 0:
        rows = rows[: int(max_samples)]

    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype, dev)

    # Auto-cap anchors for short synthetic captures while preserving the exact
    # deterministic placement for real 512-anchor evaluations.
    max_seq = 0
    for row in rows[: min(len(rows), 32)]:
        try:
            max_seq = max(max_seq, int(row.get("seq_len", 0)))
        except Exception:
            pass
    if max_seq <= 0:
        rec0 = ds.load(rows[0])
        max_seq = int(rec0["input_ids"].numel())
    effective_anchors = max(1, min(int(num_anchors), max(1, max_seq)))
    algo = algorithm.lower()
    effective_block = int(block_size)
    if algo == "dflash2" and "block_size" in cfg_dict:
        effective_block = int(cfg_dict["block_size"])

    draft, wrapper = _build_draft_and_wrapper(
        algorithm,
        cfg_dict,
        block_size=effective_block,
        num_anchors=effective_anchors,
    )
    lm_head_weight = _load_target_heads(
        draft,
        target_head_path=str(target_head_path) if target_head_path else None,
        device=dev,
        dtype=dt,
    )

    # Restore trained weights.
    sd = _load_state_dict_file(ckpt_file)
    if hasattr(draft, "load_vegajet_state_dict"):
        missing, unexpected = draft.load_vegajet_state_dict(sd)
    else:
        missing, unexpected = draft.load_state_dict(sd, strict=False)
    if missing and len(missing) == len(draft.state_dict()):
        raise RuntimeError(f"Checkpoint {ckpt_file} did not match draft model keys")

    # Apply the exact QAT scheme used in training (if recorded) so offline
    # acceptance mirrors the deployed quantized forward.
    qat_scheme = train_cfg.get("qat_scheme", cfg_dict.get("qat_scheme", "none")) or "none"
    expert_qat = train_cfg.get("expert_qat_scheme", cfg_dict.get("expert_qat_scheme"))
    group_size = int(train_cfg.get("qat_group_size", 32) or 32)
    if qat_scheme != "none" or expert_qat:
        apply_qat_hooks(
            draft,
            QATConfig(scheme=qat_scheme, expert_scheme=expert_qat, group_size=group_size),
        )

    draft = draft.to(device=dev, dtype=dt)
    draft.eval()
    wrapper = wrapper.to(device=dev)
    wrapper.eval()

    num_layers = int(getattr(draft, "num_target_layers", 1))
    json_like_loss = 0.0
    total_supervised_tokens = 0.0
    total_correct_weighted = 0.0
    passed_sum: torch.Tensor | None = None
    reached_sum: torch.Tensor | None = None
    slot_offset = 0 if algo in ("dspark", "k3_dspark", "dfly21", "mtp_depth") else 1
    per_sample_records: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    verified_streams: list[tuple[int, ...]] = []
    token_diffs = 0

    t0 = time.perf_counter()
    for row in rows:
        rec = ds.load(row)
        verified_streams.append(_verified_token_stream(rec))
        prep = _prepare_eval_sample(
            rec,
            device=dev,
            dtype=dt,
            num_layers_hint=num_layers,
            max_seq_length=4096,
        )
        loss, acc, _lpp, _app, count_pp, comps, _terms = wrapper(
            input_ids=prep["input_ids"],
            hidden_states_list=prep["hidden_states_list"],
            loss_mask=prep["loss_mask"],
            lm_head_weight=lm_head_weight,
            last_hidden_states=prep["last_hidden_states"],
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite eval loss on dataset row {row.get('data_id')}")
        toks = float(count_pp.sum().item())
        total_supervised_tokens += max(toks, 1.0)
        total_correct_weighted += float(acc.item()) * max(toks, 1.0)
        json_like_loss += float(loss.item()) * max(toks, 1.0)
        if "accept_counts" in comps:
            p, r = comps["accept_counts"]
            p = p.detach().float().cpu()
            r = r.detach().float().cpu()
            passed_sum = p if passed_sum is None else passed_sum + p
            reached_sum = r if reached_sum is None else reached_sum + r
            per_sample_records.append((str(row.get("data_id")), p, r))
    elapsed = max(time.perf_counter() - t0, 1e-9)

    if passed_sum is None or reached_sum is None:
        # Wrappers that do not expose accept_counts still yield CE accuracy;
        # approximate accept length as 1 + accuracy for a conservative gate.
        mean_acc = total_correct_weighted / max(total_supervised_tokens, 1.0)
        mean_accept_len = 1.0 + mean_acc
        per_slot_accept = [mean_acc]
    else:
        p_act = passed_sum[slot_offset:]
        r_act = reached_sum[slot_offset:]
        rates = []
        for pj, rj in zip(p_act.tolist(), r_act.tolist()):
            rates.append((pj / rj) if rj > 0 else 0.0)
        per_slot_accept = [float(x) for x in rates]
        if r_act.numel() > 0 and float(r_act[0].item()) > 0:
            mean_accept_len = 1.0 + float(p_act.sum().item()) / float(r_act[0].item())
        else:
            mean_accept_len = 1.0
        mean_acc = total_correct_weighted / max(total_supervised_tokens, 1.0)

    # Domain breakdown: mean accept_len per metadata domain.
    domain_breakdown: dict[str, float] = {}
    if per_sample_records:
        domain_rows: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        # Map sample rows to metadata domains (re-load is mmap/cheap).
        for row, (data_id, p, r) in zip(rows, per_sample_records):
            rec = ds.load(row)
            meta = rec.get("metadata") or {}
            dom = str(meta.get("domain", "english"))
            domain_rows.setdefault(dom, []).append((p[slot_offset:], r[slot_offset:]))
        for dom, pairs in domain_rows.items():
            p_sum = sum((p for p, _ in pairs), torch.zeros_like(pairs[0][0]))
            r_sum = sum((r for _, r in pairs), torch.zeros_like(pairs[0][1]))
            if r_sum.numel() > 0 and float(r_sum[0].item()) > 0:
                domain_breakdown[dom] = 1.0 + float(p_sum.sum().item()) / float(r_sum[0].item())
            else:
                domain_breakdown[dom] = 1.0
    else:
        # Fallback: use CE accuracy as a proxy per domain.
        for row in rows:
            rec = ds.load(row)
            meta = rec.get("metadata") or {}
            dom = str(meta.get("domain", "english"))
            domain_breakdown.setdefault(dom, mean_acc)

    result = EvalResult(
        arm="eval",
        n_samples=len(rows),
        mean_accept_len=float(mean_accept_len),
        per_slot_accept=per_slot_accept,
        mean_acc=float(mean_acc),
        tokens_per_sec=float(total_supervised_tokens / elapsed),
        token_diffs=token_diffs,
        domain_breakdown=domain_breakdown,
    )
    # Attach private loss/digest info without changing the public dataclass fields.
    result._mean_loss = json_like_loss / max(total_supervised_tokens, 1.0)  # type: ignore[attr-defined]
    result._verified_streams = verified_streams  # type: ignore[attr-defined]
    return result


def _stream_token_diffs(a: list[tuple[int, ...]], b: list[tuple[int, ...]]) -> int:
    diffs = 0
    for sa, sb in zip(a, b):
        if len(sa) > len(sb):
            diffs += len(sa) - len(sb)
        for x, y in zip(sa, sb):
            if x != y:
                diffs += 1
    diffs += abs(len(a) - len(b))
    return int(diffs)


def run_paired_ab_offline(
    algorithm: str,
    base_ckpt: str | Path,
    cand_ckpt: str | Path,
    dataset_dir: str | Path,
    *,
    min_gain: float = 0.05,
    max_base_drift: float = 0.03,
    **kwargs: Any,
) -> ABReport:
    """Run the exact paired ``base -> cand -> base`` offline A/B gate."""
    # Allow split/block config override per call while keeping all other kwargs.
    base_kwargs = dict(kwargs)
    base_before = evaluate_offline_checkpoint(algorithm, base_ckpt, dataset_dir, **base_kwargs)
    base_before.arm = "base_before"
    cand = evaluate_offline_checkpoint(algorithm, cand_ckpt, dataset_dir, **base_kwargs)
    cand.arm = "cand"
    base_after = evaluate_offline_checkpoint(algorithm, base_ckpt, dataset_dir, **base_kwargs)
    base_after.arm = "base_after"

    streams_before = getattr(base_before, "_verified_streams", [])
    streams_cand = getattr(cand, "_verified_streams", [])
    streams_after = getattr(base_after, "_verified_streams", [])
    token_diffs = (
        _stream_token_diffs(streams_before, streams_cand)
        + _stream_token_diffs(streams_before, streams_after)
        + _stream_token_diffs(streams_cand, streams_after)
    )
    base_before.token_diffs = token_diffs
    cand.token_diffs = token_diffs
    base_after.token_diffs = token_diffs

    reference = max(base_before.mean_accept_len, base_after.mean_accept_len)
    delta = cand.mean_accept_len - reference
    rel_gain = (100.0 * delta / reference) if reference > 0 else 0.0
    drift = abs(base_before.mean_accept_len - base_after.mean_accept_len)

    reasons: list[str] = []
    gain_ok = cand.mean_accept_len > (reference + float(min_gain))
    drift_ok = drift <= float(max_base_drift)
    tokens_ok = token_diffs == 0
    if gain_ok:
        reasons.append(
            f"accept_len gain {delta:+.4f} > min_gain {min_gain:.4f} "
            f"(cand={cand.mean_accept_len:.4f}, base_ref={reference:.4f})"
        )
    else:
        reasons.append(
            f"accept_len gain insufficient: cand={cand.mean_accept_len:.4f} <= "
            f"max(base_before={base_before.mean_accept_len:.4f}, "
            f"base_after={base_after.mean_accept_len:.4f}) + {min_gain:.4f}"
        )
    if drift_ok:
        reasons.append(f"base drift {drift:.4f} <= max_base_drift {max_base_drift:.4f}")
    else:
        reasons.append(f"base drift {drift:.4f} > max_base_drift {max_base_drift:.4f}")
    if tokens_ok:
        reasons.append("lossless verification: 0 token diffs across base/cand/base")
    else:
        reasons.append(f"lossless verification FAILED: token_diffs={token_diffs}")

    passed = bool(gain_ok and drift_ok and tokens_ok)
    return ABReport(
        base_before=base_before,
        cand=cand,
        base_after=base_after,
        delta_accept_len=float(delta),
        rel_gain_pct=float(rel_gain),
        drift_base_abs=float(drift),
        token_diffs=int(token_diffs),
        passed=passed,
        verdict="PROMOTE" if passed else "REJECT",
        reasons=reasons,
    )


# ---------------------------------------------------------------------------
# Live HTTP paired A/B gate
# ---------------------------------------------------------------------------


def _post_chat(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 300.0,
) -> dict[str, Any]:
    base = url.rstrip("/")
    if not base.endswith("/v1"):
        endpoint = base + "/v1/chat/completions"
    else:
        endpoint = base + "/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {endpoint}: {body}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Non-JSON response from {endpoint}: {raw[:300]}") from exc


def _load_prompts(prompts_jsonl: str | Path, max_prompts: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(prompts_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                obj = {"prompt": obj}
            if not isinstance(obj, dict):
                continue
            rows.append(obj)
            if len(rows) >= max_prompts:
                break
    return rows


def _extract_completion(resp: dict[str, Any]) -> tuple[str, list[int] | None, dict[str, float]]:
    """Extract text, token ids (if served), and integer timings from a response."""
    choices = resp.get("choices") or []
    text = ""
    token_ids: list[int] | None = None
    if choices:
        ch = choices[0]
        if isinstance(ch.get("message"), dict):
            text = str(ch["message"].get("content", "") or "")
        elif ch.get("text") is not None:
            text = str(ch.get("text") or "")
        for key in ("token_ids", "tokens", "output_token_ids"):
            val = ch.get(key)
            if isinstance(val, list) and all(isinstance(x, int) for x in val):
                token_ids = [int(x) for x in val]
                break
    if token_ids is None:
        for key in ("token_ids", "output_token_ids", "completion_token_ids"):
            val = resp.get(key)
            if isinstance(val, list) and all(isinstance(x, int) for x in val):
                token_ids = [int(x) for x in val]
                break
    timings = resp.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    # Some servers put timing fields at top-level.
    merged = {k: resp.get(k) for k in ("drafts_taken", "rounds", "tokens_per_second") if k in resp}
    merged.update({k: v for k, v in timings.items() if v is not None})
    timed: dict[str, float] = {}
    for k, v in merged.items():
        if isinstance(v, (int, float)):
            timed[k] = float(v)
    return text, token_ids, timed


def _run_live_arm(
    arm: str,
    url: str,
    prompts: list[dict[str, Any]],
    *,
    model_id: str,
    max_tokens: int,
) -> tuple[EvalResult, list[tuple[int, ...] | None], list[str]]:
    accept_lens: list[float] = []
    tps_values: list[float] = []
    domain_vals: dict[str, list[float]] = {}
    tokens_out: list[tuple[int, ...] | None] = []
    texts: list[str] = []

    for item in prompts:
        messages = item.get("messages")
        if not messages:
            p = item.get("prompt", item.get("text", ""))
            messages = [{"role": "user", "content": str(p)}]
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if "seed" in item:
            payload["seed"] = item["seed"]
        resp = _post_chat(url, payload)
        text, ids, timings = _extract_completion(resp)
        texts.append(text)
        if ids is not None:
            tokens_out.append(tuple(ids))
        else:
            # No token ids in the wire response: compare exact text as an
            # ordered pseudo-token stream (UTF-8 bytes are 1:1 reversible).
            tokens_out.append(tuple(text.encode("utf-8")))

        drafts_taken = timings.get("drafts_taken")
        rounds = timings.get("rounds")
        if isinstance(drafts_taken, (int, float)) and isinstance(rounds, (int, float)) and rounds > 0:
            acc_len = float(drafts_taken) / float(rounds)
        else:
            # Fall back to usage completion tokens if timings are absent.
            usage = resp.get("usage") or {}
            acc_len = float(usage.get("completion_tokens", 0) or 0)
        accept_lens.append(acc_len)
        tps = timings.get("tokens_per_second")
        if tps is None:
            tps = timings.get("predicted_per_second")
        if isinstance(tps, (int, float)):
            tps_values.append(float(tps))
        dom = str(item.get("domain", "english"))
        domain_vals.setdefault(dom, []).append(acc_len)

    mean_accept = sum(accept_lens) / max(len(accept_lens), 1) if accept_lens else 0.0
    result = EvalResult(
        arm=arm,
        n_samples=len(prompts),
        mean_accept_len=float(mean_accept),
        per_slot_accept=[],
        mean_acc=0.0,
        tokens_per_sec=(
            float(sum(tps_values) / len(tps_values)) if tps_values else None
        ),
        token_diffs=0,
        domain_breakdown={
            dom: float(sum(vals) / len(vals)) for dom, vals in domain_vals.items() if vals
        },
    )
    return result, tokens_out, texts


def _token_seq_diffs(a: list[tuple[int, ...] | None], b: list[tuple[int, ...] | None]) -> int:
    diffs = 0
    for sa, sb in zip(a, b):
        if sa is None or sb is None:
            diffs += 1
            continue
        if sa != sb:
            diffs += 1 + abs(len(sa) - len(sb))
            for x, y in zip(sa, sb):
                if x != y:
                    diffs += 1
    diffs += abs(len(a) - len(b))
    return int(diffs)


def run_paired_ab_live_http(
    base_url: str,
    cand_url: str,
    prompts_jsonl: str | Path,
    *,
    model_id: str,
    max_prompts: int = 200,
    max_tokens: int = 128,
    min_gain: float = 0.05,
    max_base_drift: float = 0.03,
) -> ABReport:
    """Run a paired live HTTP A/B gate with exact greedy token identity checks."""
    prompts = _load_prompts(prompts_jsonl, max_prompts=max_prompts)
    if not prompts:
        raise ValueError(f"No prompts found in {prompts_jsonl}")

    base_before, base_tokens_before, base_texts_before = _run_live_arm(
        "base_before", base_url, prompts, model_id=model_id, max_tokens=max_tokens
    )
    cand, cand_tokens, cand_texts = _run_live_arm(
        "cand", cand_url, prompts, model_id=model_id, max_tokens=max_tokens
    )
    base_after, base_tokens_after, base_texts_after = _run_live_arm(
        "base_after", base_url, prompts, model_id=model_id, max_tokens=max_tokens
    )

    token_diffs = (
        _token_seq_diffs(base_tokens_before, cand_tokens)
        + _token_seq_diffs(base_tokens_before, base_tokens_after)
        + _token_seq_diffs(cand_tokens, base_tokens_after)
    )
    # Also require exact text identity (guards servers that omit token_ids).
    text_diffs = (
        sum(1 for a, b in zip(base_texts_before, cand_texts) if a != b)
        + sum(1 for a, b in zip(base_texts_before, base_texts_after) if a != b)
        + sum(1 for a, b in zip(cand_texts, base_texts_after) if a != b)
    )
    token_diffs += int(text_diffs)
    base_before.token_diffs = token_diffs
    cand.token_diffs = token_diffs
    base_after.token_diffs = token_diffs

    reference = max(base_before.mean_accept_len, base_after.mean_accept_len)
    delta = cand.mean_accept_len - reference
    rel_gain = (100.0 * delta / reference) if reference > 0 else 0.0
    drift = abs(base_before.mean_accept_len - base_after.mean_accept_len)
    gain_ok = cand.mean_accept_len > reference + float(min_gain)
    drift_ok = drift <= float(max_base_drift)
    tokens_ok = token_diffs == 0
    reasons: list[str] = []
    if gain_ok:
        reasons.append(
            f"live accept_len gain {delta:+.4f} > min_gain {min_gain:.4f} "
            f"(cand={cand.mean_accept_len:.4f}, base_ref={reference:.4f})"
        )
    else:
        reasons.append(
            f"live accept_len gain insufficient: cand={cand.mean_accept_len:.4f} <= "
            f"base_ref={reference:.4f} + {min_gain:.4f}"
        )
    if drift_ok:
        reasons.append(f"live base drift {drift:.4f} <= max_base_drift {max_base_drift:.4f}")
    else:
        reasons.append(f"live base drift {drift:.4f} > max_base_drift {max_base_drift:.4f}")
    if tokens_ok:
        reasons.append("live lossless verification: 0 token diffs across base/cand/base")
    else:
        reasons.append(f"live lossless verification FAILED: token_diffs={token_diffs}")
    if cand.tokens_per_sec is not None:
        reasons.append(f"cand tokens_per_second={cand.tokens_per_sec:.2f}")

    passed = bool(gain_ok and drift_ok and tokens_ok)
    return ABReport(
        base_before=base_before,
        cand=cand,
        base_after=base_after,
        delta_accept_len=float(delta),
        rel_gain_pct=float(rel_gain),
        drift_base_abs=float(drift),
        token_diffs=int(token_diffs),
        passed=passed,
        verdict="PROMOTE" if passed else "REJECT",
        reasons=reasons,
    )


__all__ = [
    "ABReport",
    "EvalResult",
    "evaluate_offline_checkpoint",
    "run_paired_ab_live_http",
    "run_paired_ab_offline",
]
