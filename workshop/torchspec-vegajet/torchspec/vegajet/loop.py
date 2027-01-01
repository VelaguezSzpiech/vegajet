"""Autonomous TorchSpec v2 draft-tuning loop and shared VegaJet dataset helpers.

``DraftTuningLoop`` is descriptor-driven: it reads an :class:`EngineDescriptor`
from :func:`load_fleet_registry` and executes the full English pipeline:

1. Check / ingest an English :class:`OfflineDataset` (or synthesize one for an
   isolated dry-run).
2. CPU-only preflight checks (dataset, aux layers, QAT scheme, Expert LR < 20,
   VRAM budget, optional ``gpuq`` availability).
3. Sweep TorchSpec v2 winning-preset candidates (plus optional continual
   lower-LR pass).
4. Repack the winning checkpoint into the engine's deployed VegaJet format.
5. Paired ``base -> cand -> base`` lossless A/B gate via :mod:`eval_ab`.
6. Append a structured row to ``<output_root>/DRAFT-TRIALS.tsv`` and write
   ``<run_dir>/REPORT.json``.  Promoted artifacts are written strictly inside
   ``<output_root>/promoted/<engine_id>/`` with a SHA-256 manifest and exact
   launch command -- live production binaries and live model weights are never
   mutated.

Engines marked ``read_only_workspace=True`` (e.g. ``nano``) are refused unless
``--allow-readonly-experiment`` is set; even then output must be an isolated
directory outside every descriptor workspace path.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from torchspec.offline.dataset import OfflineDataset
from torchspec.vegajet.eval_ab import ABReport, run_paired_ab_offline
from torchspec.vegajet.presets import (
    FLEET_PRESETS,
    EngineDescriptor,
    TrainingPreset,
    get_preset,
    load_fleet_registry,
)
from torchspec.vegajet.qat import SUPPORTED_QAT_SCHEMES, QATConfig
from torchspec.vegajet.trainer import TrainConfig, VegaJetOfflineTrainer

DEFAULT_VRAM_BUDGET_GIB = 24.0
MAX_EXPERT_LR_MULTIPLIER = 20.0


# ---------------------------------------------------------------------------
# Synthetic / capture dataset helpers
# ---------------------------------------------------------------------------


def synthetic_draft_config(
    algorithm: str,
    *,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    vocab_size: int = 256,
    num_hidden_layers: int = 1,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    block_size: int = 4,
    num_target_layers: int = 2,
    target_layer_ids: list[int] | None = None,
    markov_rank: int = 32,
    enable_moe: bool = False,
) -> dict[str, Any]:
    """Return a tiny but architecturally real draft config for CPU smoke/dry runs."""
    algo = algorithm.lower()
    if num_target_layers < 1:
        num_target_layers = 1
    if target_layer_ids is None:
        target_layer_ids = list(range(1, num_target_layers + 1))
    if len(target_layer_ids) != num_target_layers:
        target_layer_ids = list(range(1, num_target_layers + 1))
    target_depth = max(max(target_layer_ids, default=1) + 1, 4)
    cfg: dict[str, Any] = {
        "hidden_size": int(hidden_size),
        "intermediate_size": int(intermediate_size),
        "num_hidden_layers": int(num_hidden_layers),
        "num_attention_heads": int(num_attention_heads),
        "num_key_value_heads": int(num_key_value_heads),
        "vocab_size": int(vocab_size),
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 512,
        "rope_theta": 10000.0,
        "num_target_layers": int(num_target_layers),
        "target_hidden_size": int(hidden_size),
        "target_num_hidden_layers": int(target_depth),
        "target_layer_ids": list(target_layer_ids),
        "mask_token_id": int(vocab_size) - 1,
        "tie_word_embeddings": False,
    }
    if algo in ("dspark", "k3_dspark"):
        cfg.update(
            {
                "markov_rank": int(markov_rank),
                "markov_head_type": "vanilla",
                "enable_confidence_head": True,
                "confidence_head_with_markov": True,
                "enable_moe": bool(enable_moe),
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "n_shared_experts": 1,
            }
        )
        if algo == "k3_dspark":
            cfg.update(
                {
                    "q_lora_rank": 16,
                    "kv_lora_rank": 16,
                    "qk_nope_head_dim": 4,
                    "qk_rope_head_dim": 4,
                    "v_head_dim": 8,
                }
            )
    elif algo == "dflash2":
        conv_group = 16 if int(hidden_size) % 16 == 0 else 1
        cfg.update(
            {
                "block_size": int(block_size),
                "conv_kernel_size": min(2, int(block_size)),
                "conv_group_size": conv_group,
                "selector_rank": 16,
                "selector_top_k": min(8, int(vocab_size)),
                "attention_mode": "gqa",
                "input_embedding_scale": 1.0,
                "output_multiplier": 1.0,
                "final_logit_softcapping": None,
            }
        )
    return cfg


def create_synthetic_dataset(
    out_dir: str | Path,
    *,
    algorithm: str = "dspark",
    num_train: int = 4,
    num_eval: int = 3,
    seq_len: int = 24,
    hidden_size: int = 32,
    vocab_size: int = 128,
    num_target_layers: int = 2,
    aux_layer_ids: list[int] | None = None,
    block_size: int = 4,
    seed: int = 1234,
    deterministic_constant: bool = True,
    overwrite: bool = True,
) -> Path:
    """Create a valid TorchSpec ``pt`` OfflineDataset for CPU smoke/dry tests.

    The synthetic English sample is deliberately learnable (a fixed next-token
    stream with fixed target hidden states) so a few optimizer steps reduce loss
    in a reliable way, while preserving all real tensor schemas and metadata.
    """
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    aux = list(aux_layer_ids) if aux_layer_ids else list(range(1, num_target_layers + 1))
    nf = len(aux)
    capture = {
        "target_model_path": "synthetic-english-en",
        "aux_hidden_states_layers": aux,
        "store_last_hidden_states": True,
        "engine": {"type": "vegajet", "layer_limit": None, "extra_args": {}},
    }
    ds = OfflineDataset(
        out,
        create=True,
        overwrite=overwrite,
        last_hidden_states_prenorm=False,
        capture=capture,
    )
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    domains = ("coding", "tool", "reasoning", "prose")
    token_id = 7 if vocab_size > 8 else 1
    if token_id == vocab_size - 1 and vocab_size > 3:
        token_id = vocab_size - 2

    def write_split(split: str, count: int, offset: int) -> None:
        for i in range(count):
            if deterministic_constant:
                ids = torch.full((seq_len,), int(token_id), dtype=torch.int64)
                hs = torch.full((seq_len, nf * hidden_size), 0.125, dtype=torch.float32)
                last_hs = torch.full((seq_len, hidden_size), 0.125, dtype=torch.float32)
            else:
                period = [3, 5, 7, 11]
                ids = torch.tensor(
                    [(int(token_id) + period[(offset + i + p) % len(period)]) % (vocab_size - 1)
                     for p in range(seq_len)],
                    dtype=torch.int64,
                )
                hs = torch.randn((seq_len, nf * hidden_size), generator=g).to(torch.float32) * 0.1
                last_hs = torch.randn((seq_len, hidden_size), generator=g).to(torch.float32) * 0.1
            dom = domains[(offset + i) % len(domains)]
            ds.append(
                split,
                data_id=f"{split}-{offset + i:05d}",
                tensors={
                    "input_ids": ids,
                    "hidden_states": hs,
                    "last_hidden_states": last_hs,
                },
                packed_loss_mask=None,
                metadata={
                    "language": "en",
                    "domain": dom,
                    "source": "synthetic",
                    "algorithm": algorithm,
                    "block_size": int(block_size),
                },
            )

    write_split("train", max(1, int(num_train)), 0)
    write_split("eval", max(1, int(num_eval)), 1000)
    return out


def generate_english_corpus(out_jsonl: str | Path, *, num_samples: int = 200, seed: int = 7) -> Path:
    """Write a deterministic JSONL corpus of English coding/tool/reasoning/prose prompts."""
    out = Path(out_jsonl).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    coding_topics = [
        "write a Python function that merges overlapping intervals",
        "implement an LRU cache with a doubly linked list",
        "debug a race condition in an async HTTP retry loop",
        "refactor a recursive tree walk to avoid Python recursion limits",
        "explain how to make a SQL query use a composite index",
    ]
    tool_topics = [
        "use the terminal to find the five largest files under /var/log",
        "inspect the git diff, identify the regression, and propose a minimal patch",
        "call the issue tracker API and summarize all open bugs labeled urgent",
        "run the test suite, parse failures, and report the root cause",
        "update the deployment manifest and verify the health endpoint",
    ]
    reasoning_topics = [
        "compare two algorithms for scheduling jobs with deadlines and explain the tradeoff",
        "derive the expected number of comparisons for randomized quicksort",
        "prove that a connected acyclic graph with n vertices has n-1 edges",
        "analyze cache locality in a matrix transpose and suggest tiling sizes",
        "reason about consistency guarantees under network partitions",
    ]
    prose_topics = [
        "write a short technical note explaining speculative decoding to new engineers",
        "draft a concise release announcement for a performance improvement",
        "summarize how quantization-aware training preserves serving quality",
        "describe a clear incident postmortem for a failed deployment",
        "write a friendly welcome message for an open source contributor",
    ]
    groups = [
        ("coding", coding_topics),
        ("tool", tool_topics),
        ("reasoning", reasoning_topics),
        ("prose", prose_topics),
    ]
    styles = [
        "Be precise and show the key steps.",
        "Keep the answer concise and practical.",
        "Include edge cases and verification.",
        "Explain the tradeoffs clearly.",
        "Provide a compact example.",
    ]
    rng_state = int(seed)
    with out.open("w", encoding="utf-8") as f:
        for i in range(max(0, int(num_samples))):
            rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
            dom, topics = groups[i % len(groups)]
            topic = topics[(rng_state // 97 + i) % len(topics)]
            style = styles[(rng_state // 31) % len(styles)]
            prompt = f"English {dom} task #{i + 1}: {topic}. {style}"
            row = {
                "id": f"en-{dom}-{i + 1:05d}",
                "language": "en",
                "domain": dom,
                "prompt": prompt,
                "messages": [{"role": "user", "content": prompt}],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def _read_vjhs(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Parse a ``VJHS`` dump: header + i32 ids + f32/f16 hidden[n_tokens, n_states, D]."""
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"VJHS":
        raise ValueError(f"{path} is not a VJHS dump (bad magic)")
    version, n_tokens, n_states, dim = struct.unpack_from("<IIII", raw, 4)
    if version != 1:
        raise ValueError(f"Unsupported VJHS version {version} in {path}")
    off = 20
    ids_bytes = n_tokens * 4
    if len(raw) < off + ids_bytes:
        raise ValueError(f"Truncated VJHS ids in {path}")
    ids = torch.frombuffer(bytearray(raw[off : off + ids_bytes]), dtype=torch.int32).to(torch.int64)
    off += ids_bytes
    payload = raw[off:]
    n_elems = n_tokens * n_states * dim
    if len(payload) >= n_elems * 4:
        hidden = torch.frombuffer(bytearray(payload[: n_elems * 4]), dtype=torch.float32).clone()
    elif len(payload) >= n_elems * 2:
        hidden = (
            torch.frombuffer(bytearray(payload[: n_elems * 2]), dtype=torch.float16)
            .to(torch.float32)
            .clone()
        )
    else:
        raise ValueError(
            f"Truncated VJHS hidden payload in {path}: need {n_elems} values at f32/f16"
        )
    return ids, hidden.reshape(n_tokens, n_states, dim)


def _read_vjlg(path: Path) -> torch.Tensor:
    """Parse a ``VJLG`` v1 dump: header + f32 logits[n_rows, vocab]."""
    raw = path.read_bytes()
    if len(raw) < 16 or raw[:4] != b"VJLG":
        raise ValueError(f"{path} is not a VJLG dump (bad magic)")
    version, n_rows, vocab = struct.unpack_from("<III", raw, 4)
    if version != 1:
        raise ValueError(f"Unsupported VJLG version {version} in {path}")
    payload = raw[16:]
    n_elems = n_rows * vocab
    if len(payload) < n_elems * 4:
        raise ValueError(f"Truncated VJLG payload in {path}")
    logits = torch.frombuffer(bytearray(payload[: n_elems * 4]), dtype=torch.float32).clone()
    return logits.reshape(n_rows, vocab)


def _read_npz_dump(
    path: Path,
    *,
    aux_layer_ids: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parse a ``ds41-dump-hidden/1`` .npz into ids, aux hidden states and final hidden state."""
    import numpy as np

    z = np.load(str(path), allow_pickle=False)
    if "tokens" in z:
        ids_np = z["tokens"]
    elif "input_ids" in z:
        ids_np = z["input_ids"]
    else:
        raise ValueError(f"{path} has no 'tokens' array")
    ids = torch.from_numpy(np.asarray(ids_np, dtype=np.int64)).reshape(-1)

    available: dict[int, str] = {}
    for key in z.files:
        m = re.fullmatch(r"h_layer_(\d+)", key)
        if m:
            available[int(m.group(1))] = key

    def get_layer(key: str) -> torch.Tensor:
        arr = np.asarray(z[key])
        if arr.ndim == 3:
            arr = arr[:, 0, :]
        return torch.from_numpy(arr.astype("float32", copy=False)).clone()

    chosen_ids = [lid for lid in aux_layer_ids if lid in available]
    if not chosen_ids:
        # Fall back to all available layer tensors in ascending layer-id order.
        chosen_ids = sorted(available)
    if not chosen_ids:
        raise ValueError(f"{path} contains no h_layer_<L> tensors")
    parts = [get_layer(available[lid]) for lid in chosen_ids]
    hidden = torch.cat(parts, dim=-1)

    last_key = None
    for cand in ("h_last", "h_final", "last_hidden_states", "h_layer_final"):
        if cand in z:
            last_key = cand
            break
    if last_key is not None:
        last_hidden = get_layer(last_key)
    else:
        highest = max(available)
        last_hidden = get_layer(available[highest])
    if last_hidden.shape[-1] != parts[-1].shape[-1]:
        last_hidden = parts[-1]
    return ids, hidden, last_hidden


def capture_dumps_to_dataset(
    out_dir: str | Path,
    *,
    vjhs_files: list[str | Path] | None = None,
    npz_files: list[str | Path] | None = None,
    vjlg_files: list[str | Path] | None = None,
    aux_layer_ids: list[int] | None = None,
    split: str = "train",
    eval_fraction: float = 0.0,
    overwrite: bool = False,
    metadata_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert VegaJet ``VJHS`` / ``ds41-dump-hidden`` dumps into an OfflineDataset."""
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    aux = list(aux_layer_ids or [])
    vjhs_list = [Path(p) for p in (vjhs_files or [])]
    npz_list = [Path(p) for p in (npz_files or [])]
    vjlg_list = [Path(p) for p in (vjlg_files or [])]
    if not vjhs_list and not npz_list:
        raise ValueError("capture requires --vjhs and/or --npz dump files")

    # Determine aux layer ids from first NPZ if not provided by descriptor.
    if not aux and npz_list:
        import numpy as np

        z = np.load(str(npz_list[0]), allow_pickle=False)
        aux = sorted(
            int(m.group(1))
            for k in z.files
            if (m := re.fullmatch(r"h_layer_(\d+)", k)) is not None
        )

    capture = {
        "target_model_path": "vegajet-capture",
        "aux_hidden_states_layers": aux,
        "store_last_hidden_states": True,
        "engine": {"type": "vegajet", "layer_limit": None, "extra_args": {}},
    }
    ds = OfflineDataset(
        out,
        create=True,
        overwrite=overwrite,
        last_hidden_states_prenorm=False,
        capture=capture,
    )
    all_dumps: list[tuple[str, Path]] = [("vjhs", p) for p in vjhs_list] + [
        ("npz", p) for p in npz_list
    ]
    added = 0
    n_train = 0
    n_eval = 0
    for idx, (kind, path) in enumerate(all_dumps):
        if not path.is_file():
            raise FileNotFoundError(f"Capture dump not found: {path}")
        if kind == "vjhs":
            ids, hidden3 = _read_vjhs(path)
            n_states = hidden3.shape[1]
            if aux and len(aux) + 1 <= n_states:
                # Conventional layout: aux layers first, final hidden last.
                aux_t = hidden3[:, : len(aux), :]
                last_t = hidden3[:, len(aux), :]
            elif n_states >= 2:
                aux_t = hidden3[:, :-1, :]
                last_t = hidden3[:, -1, :]
            else:
                aux_t = hidden3
                last_t = hidden3[:, 0, :]
            hidden = aux_t.reshape(aux_t.shape[0], -1)
            last_hidden = last_t
        else:
            ids, hidden, last_hidden = _read_npz_dump(path, aux_layer_ids=aux)

        rec_split = split
        if eval_fraction > 0.0 and split == "train" and len(all_dumps) > 1:
            # Deterministic tail split for small captures.
            cutoff = int(round(len(all_dumps) * (1.0 - eval_fraction)))
            rec_split = "eval" if idx >= cutoff else "train"

        tensors: dict[str, torch.Tensor | None] = {
            "input_ids": ids.to(torch.int64),
            "hidden_states": hidden.to(torch.float32),
            "last_hidden_states": last_hidden.to(torch.float32),
        }
        if vjlg_list and idx < len(vjlg_list) and vjlg_list[idx].is_file():
            lg = _read_vjlg(vjlg_list[idx])
            tensors["target"] = lg.to(torch.float32)
        meta = {"language": "en", "domain": "english", "source": kind}
        if metadata_extra:
            meta.update(metadata_extra)
        appended = ds.append(
            rec_split,
            data_id=f"{path.stem}-{idx:05d}",
            tensors=tensors,
            packed_loss_mask=None,
            metadata=meta,
        )
        if appended:
            added += 1
            if rec_split == "eval":
                n_eval += 1
            else:
                n_train += 1
    return {
        "dataset_dir": str(out.resolve()),
        "added": added,
        "train_samples": n_train,
        "eval_samples": n_eval,
        "aux_layer_ids": aux,
    }


def create_initial_checkpoint(
    algorithm: str,
    cfg_dict: dict[str, Any],
    out_dir: str | Path,
    *,
    block_size: int,
    num_anchors: int,
    dataset_dir: str | Path | None = None,
    qat_scheme: str = "none",
    expert_qat_scheme: str | None = None,
    seed: int = 42,
    device: str = "cpu",
    dtype: str = "float32",
) -> Path:
    """Save an untrained (seeded) draft checkpoint in trainer format."""
    cfg = TrainConfig(
        algorithm=algorithm,
        offline_data_path=str(dataset_dir or ""),
        output_dir=str(Path(out_dir).expanduser()),
        draft_config_dict=dict(cfg_dict),
        block_size=int(block_size),
        num_anchors=int(num_anchors),
        epochs=1,
        max_steps=1,
        grad_accum=1,
        qat_scheme=qat_scheme,
        expert_qat_scheme=expert_qat_scheme,
        seed=int(seed),
        device=device,
        dtype=dtype,
    )
    trainer = VegaJetOfflineTrainer(cfg)
    trainer.setup()
    return trainer.save_checkpoint(out_dir, tag="final")


# ---------------------------------------------------------------------------
# Repack helper (defers importing the optional repack module)
# ---------------------------------------------------------------------------


def invoke_repack(
    format_name: str,
    src: str | Path,
    dst: str | Path,
    *,
    verify: bool = False,
) -> dict[str, Any]:
    """Call ``torchspec.vegajet.repack.repack_checkpoint`` across common signatures."""
    try:
        from torchspec.vegajet import repack as repack_mod
    except Exception as exc:
        raise RuntimeError(
            "torchspec.vegajet.repack is not available in this checkout; "
            "cannot repack checkpoint into VegaJet format"
        ) from exc
    fn = getattr(repack_mod, "repack_checkpoint", None)
    if fn is None:
        raise RuntimeError("torchspec.vegajet.repack has no repack_checkpoint() function")

    sig = inspect.signature(fn)
    name_map = {
        "format": format_name,
        "fmt": format_name,
        "format_name": format_name,
        "repack_format": format_name,
        "target_format": format_name,
        "src": str(src),
        "source": str(src),
        "src_path": str(src),
        "input": str(src),
        "input_path": str(src),
        "checkpoint": str(src),
        "checkpoint_path": str(src),
        "src_checkpoint": str(src),
        "dst": str(dst),
        "dest": str(dst),
        "destination": str(dst),
        "dst_path": str(dst),
        "output": str(dst),
        "output_path": str(dst),
        "out": str(dst),
        "dst_path_or_dir": str(dst),
        "verify": bool(verify),
        "verify_bytes": bool(verify),
        "check": bool(verify),
    }
    kwargs: dict[str, Any] = {}
    pos_args: list[Any] = []
    unknown_required: list[str] = []
    for p in sig.parameters.values():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if p.name in name_map:
            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_args.append(name_map[p.name])
            else:
                kwargs[p.name] = name_map[p.name]
        elif p.default is inspect.Parameter.empty:
            unknown_required.append(p.name)
    if unknown_required:
        raise TypeError(
            f"repack_checkpoint() has unsupported required parameters: {unknown_required}"
        )
    result = fn(*pos_args, **kwargs)
    if isinstance(result, dict):
        return result
    if result is None:
        return {"status": "ok", "format": format_name, "dst": str(dst), "verify": bool(verify)}
    return {"status": "ok", "format": format_name, "dst": str(dst), "result": str(result)}


# ---------------------------------------------------------------------------
# CPU preflight checks
# ---------------------------------------------------------------------------


def _check_gpuq() -> dict[str, Any]:
    path = shutil.which("gpuq")
    return {"ok": True, "available": path is not None, "path": path}


def run_preflight_checks(
    descriptor: EngineDescriptor | None,
    preset: TrainingPreset,
    *,
    dataset_dir: str | Path | None = None,
    expected_hidden_size: int | None = None,
    expected_num_aux_layers: int | None = None,
    device: str = "cpu",
    require_gpu: bool = False,
    vram_budget_gib: float = DEFAULT_VRAM_BUDGET_GIB,
    expert_lr_multiplier: float | None = None,
) -> dict[str, Any]:
    """Run CPU-only preflight checks and return a structured report."""
    checks: list[dict[str, Any]] = []
    hard_ok = True

    def add(name: str, ok: bool, detail: Any, *, hard: bool = True) -> None:
        nonlocal hard_ok
        checks.append({"name": name, "ok": bool(ok), "detail": detail, "hard": bool(hard)})
        if hard and not ok:
            hard_ok = False

    # Engine descriptor / preset registration.
    if descriptor is not None:
        add(
            "engine_descriptor",
            True,
            {
                "engine_id": descriptor.engine_id,
                "algorithm": descriptor.algorithm,
                "preset": descriptor.preset,
                "repack_format": descriptor.repack_format,
                "read_only_workspace": descriptor.read_only_workspace,
                "aux_layer_ids": list(descriptor.aux_layer_ids),
            },
        )
        add(
            "aux_layers",
            len(descriptor.aux_layer_ids) > 0,
            {"aux_layer_ids": list(descriptor.aux_layer_ids)},
        )
    else:
        add("engine_descriptor", True, {"engine_id": None, "note": "preset-only preflight"})

    # QAT scheme validation.
    try:
        QATConfig(
            scheme=preset.qat_scheme,
            expert_scheme=preset.expert_qat_scheme,
        )
        add(
            "qat_scheme",
            True,
            {
                "scheme": preset.qat_scheme,
                "expert_scheme": preset.expert_qat_scheme,
                "supported": list(SUPPORTED_QAT_SCHEMES),
            },
        )
    except Exception as exc:
        add("qat_scheme", False, {"scheme": preset.qat_scheme, "error": str(exc)})

    # Non-divergent Expert LR guard.
    lr_mult = (
        float(expert_lr_multiplier)
        if expert_lr_multiplier is not None
        else float(preset.expert_lr_multiplier)
    )
    add(
        "expert_lr_multiplier",
        0.0 < lr_mult < MAX_EXPERT_LR_MULTIPLIER,
        {
            "value": lr_mult,
            "max_non_divergent": MAX_EXPERT_LR_MULTIPLIER,
            "preset_value": preset.expert_lr_multiplier,
        },
    )

    # VRAM budget (conservative descriptor-based estimate).
    est_gib = 0.0
    if descriptor is not None:
        h = int(descriptor.hidden_size)
        v = int(descriptor.vocab_size)
        layers = int(descriptor.extra.get("num_draft_layers", 3) or 3)
        inter = int(descriptor.extra.get("intermediate_size", max(4 * h, 1024)) or max(4 * h, 1024))
        params = v * h + layers * (4 * h * h + 3 * h * inter)
        # bf16 weights + Adam state + activations margin.
        est_gib = params * 6 / (1024**3) + 2.0
    add(
        "vram_budget",
        vram_budget_gib <= DEFAULT_VRAM_BUDGET_GIB and vram_budget_gib > 0,
        {
            "limit_gib": float(vram_budget_gib),
            "hard_limit_gib": DEFAULT_VRAM_BUDGET_GIB,
            "estimated_peak_gib": round(min(est_gib, 999.0), 3),
        },
    )

    # Dataset integrity / language / aux-layer shape checks.
    if dataset_dir:
        try:
            ds = OfflineDataset(dataset_dir)
            train_rows = ds.rows("train")
            eval_rows = ds.rows("eval")
            total = len(train_rows) + len(eval_rows)
            if total == 0:
                raise ValueError("dataset has 0 train and 0 eval rows")
            sample_row = (train_rows or eval_rows)[0]
            rec = ds.load(sample_row)
            if "input_ids" not in rec or "hidden_states" not in rec:
                raise ValueError("sample is missing input_ids or hidden_states")
            ids = rec["input_ids"]
            hs = rec["hidden_states"]
            seq_len = int(ids.numel())
            hidden_dim = int(hs.shape[-1])
            exp_layers = (
                expected_num_aux_layers
                if expected_num_aux_layers is not None
                else len(descriptor.aux_layer_ids) if descriptor is not None else None
            )
            if exp_layers and hidden_dim % int(exp_layers) != 0:
                raise ValueError(
                    f"hidden_states last dim {hidden_dim} is not divisible by {exp_layers} aux layers"
                )
            inferred_hidden = hidden_dim // int(exp_layers) if exp_layers else hidden_dim
            exp_hidden = (
                expected_hidden_size
                if expected_hidden_size is not None
                else (descriptor.hidden_size if descriptor is not None else None)
            )
            if exp_hidden is not None and inferred_hidden != int(exp_hidden):
                raise ValueError(
                    f"hidden_states implies hidden_size={inferred_hidden}, expected {exp_hidden}"
                )
            # Check language on up to 16 samples.
            non_english = 0
            checked = 0
            for row in (train_rows + eval_rows)[:16]:
                m = (ds.load(row).get("metadata") or {})
                lang = str(m.get("language", "en")).lower()
                checked += 1
                if lang not in ("en", "english", "en-us", "en-gb"):
                    non_english += 1
            if non_english:
                raise ValueError(f"{non_english}/{checked} samples are not English")
            add(
                "dataset_integrity",
                True,
                {
                    "dataset_dir": str(Path(dataset_dir).expanduser().resolve()),
                    "train_samples": len(train_rows),
                    "eval_samples": len(eval_rows),
                    "seq_len": seq_len,
                    "hidden_dim": hidden_dim,
                    "aux_layers": exp_layers,
                    "language": "en",
                },
            )
        except Exception as exc:
            add("dataset_integrity", False, {"dataset_dir": str(dataset_dir), "error": str(exc)})
    else:
        add(
            "dataset_integrity",
            True,
            {"status": "skipped", "reason": "no --data specified"},
            hard=False,
        )

    gpuq = _check_gpuq()
    if require_gpu:
        add(
            "gpuq_available",
            bool(gpuq["available"]),
            gpuq,
        )
    else:
        add("gpuq_available", True, {**gpuq, "required": False}, hard=False)

    return {
        "ok": bool(hard_ok),
        "checks": checks,
        "failed": [c["name"] for c in checks if c["hard"] and not c["ok"]],
        "device": device,
        "gpuq": gpuq,
    }


# ---------------------------------------------------------------------------
# Autonomous tuning loop
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_tsv(value: Any) -> str:
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


class DraftTuningLoop:
    """Descriptor-driven autonomous English draft-tuning and A/B promotion loop."""

    def __init__(
        self,
        engine: str | EngineDescriptor | None = None,
        output_root: str | Path | None = None,
        *,
        engine_id: str | None = None,
        data: str | Path | None = None,
        preset: str | None = None,
        max_steps: int | None = None,
        dry_run: bool = False,
        allow_readonly_experiment: bool = False,
        device: str | None = None,
        max_candidates: int | None = None,
        run_id: str | None = None,
        min_gain: float = 0.05,
        max_base_drift: float = 0.03,
        registry_path: str | Path | None = None,
        vram_budget_gib: float = DEFAULT_VRAM_BUDGET_GIB,
        max_samples_eval: int = 200,
    ) -> None:
        if isinstance(engine, EngineDescriptor):
            self.descriptor = engine
            registry = {engine.engine_id: engine}
        else:
            eid = engine or engine_id
            if not eid:
                raise ValueError("DraftTuningLoop requires an engine id or EngineDescriptor")
            registry = load_fleet_registry(registry_path)
            if eid not in registry:
                raise KeyError(f"Unknown VegaJet engine {eid!r}; registered: {sorted(registry)}")
            self.descriptor = registry[eid]
        self.registry = registry
        self.engine_id = self.descriptor.engine_id
        self.preset_name = preset or self.descriptor.preset
        self.preset = get_preset(self.preset_name)
        self.data = str(data) if data is not None else None
        self.max_steps = max_steps
        self.dry_run = bool(dry_run)
        self.allow_readonly_experiment = bool(allow_readonly_experiment)
        self.device = device or ("cpu" if self.dry_run else "auto")
        self.max_candidates = (
            int(max_candidates)
            if max_candidates is not None
            else (1 if self.dry_run else 2)
        )
        self.run_id = run_id or (
            f"{self.engine_id}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        )
        self.min_gain = float(min_gain)
        self.max_base_drift = float(max_base_drift)
        self.vram_budget_gib = float(vram_budget_gib)
        self.max_samples_eval = int(max_samples_eval)

        if output_root is None:
            if self.descriptor.read_only_workspace and self.allow_readonly_experiment:
                raise ValueError(
                    "--allow-readonly-experiment requires an explicit isolated --out directory"
                )
            output_root = Path("/srv/dev-bulk/builds/torchspec-vegajet")
        self.output_root = Path(output_root).expanduser().resolve()

        self._protected_paths = self._descriptor_protected_paths()
        if self.descriptor.read_only_workspace and not self.allow_readonly_experiment:
            raise PermissionError(
                f"Engine {self.engine_id!r} has read_only_workspace=True "
                f"({self.descriptor.display_name}); refusing to mutate its live workspace. "
                "Re-run with --allow-readonly-experiment and an isolated --out directory to "
                "run an experiment that never touches live files."
            )
        if self.descriptor.read_only_workspace and self.allow_readonly_experiment:
            self._assert_isolated_output(self.output_root)

    def _descriptor_protected_paths(self) -> list[Path]:
        vals: list[Any] = [
            self.descriptor.draft_bf16_path,
            self.descriptor.draft_quant_path,
            self.descriptor.target_model_path,
            self.descriptor.extra.get("live_bin"),
            self.descriptor.extra.get("overlay_dir"),
            self.descriptor.extra.get("live_dir"),
            self.descriptor.extra.get("workspace"),
        ]
        out: list[Path] = []
        for v in vals:
            if v:
                try:
                    out.append(Path(str(v)).expanduser().resolve())
                except Exception:
                    pass
        return out

    def _assert_isolated_output(self, root: Path) -> None:
        for protected in self._protected_paths:
            if (
                root == protected
                or root in protected.parents
                or protected in root.parents
            ):
                raise PermissionError(
                    f"Output directory {root} overlaps protected live workspace path {protected}; "
                    "read-only experiment needs a strictly isolated output directory."
                )

    # -- stage helpers -------------------------------------------------

    def _stage1_dataset(self, run_dir: Path) -> tuple[Path, bool, dict[str, Any]]:
        dataset_dir: Path | None = None
        synthetic_mode = False
        source = "provided"
        if self.data:
            p = Path(self.data).expanduser()
            if p.is_dir() and (p / "dataset.json").is_file():
                dataset_dir = p
            elif p.is_dir() and (list(p.glob("*.vjhs")) or list(p.glob("*.npz"))):
                from torchspec.vegajet.loop import capture_dumps_to_dataset

                aux = list(self.descriptor.aux_layer_ids)
                conv = capture_dumps_to_dataset(
                    run_dir / "dataset_ingested",
                    vjhs_files=sorted(p.glob("*.vjhs")) or None,
                    npz_files=sorted(p.glob("*.npz")) or None,
                    aux_layer_ids=aux,
                    overwrite=True,
                )
                dataset_dir = Path(conv["dataset_dir"])
                source = "converted_dumps"
            elif not p.exists() and self.dry_run:
                source = "synthetic_missing_data_dry_run"
            else:
                raise FileNotFoundError(
                    f"Dataset path {p} is not an OfflineDataset (missing dataset.json) "
                    "or a directory of .vjhs/.npz dumps"
                )
        elif not self.dry_run:
            raise ValueError("DraftTuningLoop requires --data (OfflineDataset) unless --dry-run")

        if dataset_dir is None:
            # Dry-run synthetic CPU capture, isolated strictly inside output_root.
            synthetic_mode = True
            aux = list(self.descriptor.aux_layer_ids) or [1, 2]
            ds_dir = run_dir / "dataset"
            create_synthetic_dataset(
                ds_dir,
                algorithm=self.descriptor.algorithm,
                num_train=4,
                num_eval=3,
                seq_len=24,
                hidden_size=32,
                vocab_size=128,
                num_target_layers=len(aux),
                aux_layer_ids=aux,
                block_size=4,
                overwrite=True,
            )
            dataset_dir = ds_dir
            source = "synthetic_dry_run"

        ds = OfflineDataset(dataset_dir)
        info = {
            "dataset_dir": str(dataset_dir.resolve()),
            "source": source,
            "synthetic": synthetic_mode,
            "train_samples": ds.count("train"),
            "eval_samples": ds.count("eval"),
            "metadata": ds.metadata,
        }
        return dataset_dir, synthetic_mode, info

    def _engine_config_for_real_run(self) -> dict[str, Any]:
        d = self.descriptor
        aux = list(d.aux_layer_ids) or [1, 2]
        extra = d.extra
        h = int(d.hidden_size)
        cfg: dict[str, Any] = {
            "hidden_size": h,
            "intermediate_size": int(extra.get("intermediate_size", 4 * h)),
            "num_hidden_layers": int(extra.get("num_draft_layers", 3)),
            "num_attention_heads": int(extra.get("num_attention_heads", max(1, h // 128))),
            "num_key_value_heads": int(extra.get("num_key_value_heads", max(1, h // 256))),
            "vocab_size": int(d.vocab_size),
            "num_target_layers": len(aux),
            "target_hidden_size": h,
            "target_num_hidden_layers": max(max(aux, default=1) + 1, 4),
            "target_layer_ids": aux,
            "mask_token_id": int(d.vocab_size) - 1,
        }
        for key in (
            "block_size",
            "markov_rank",
            "enable_confidence_head",
            "enable_moe",
            "n_routed_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "n_shared_experts",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
            "num_attention_heads",
            "logit_correction_rank",
            "depth",
        ):
            if key in extra:
                cfg[key] = extra[key]
        return cfg

    def _stage3_train_candidates(
        self,
        run_dir: Path,
        dataset_dir: Path,
        *,
        synthetic_mode: bool,
        algorithm: str,
        cfg_dict: dict[str, Any],
        block_size: int,
        num_anchors: int,
        dtype: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        candidates_root = run_dir / "candidates"
        candidates_root.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        prev_final: Path | None = None
        for idx in range(max(1, self.max_candidates)):
            name = "winning_preset" if idx == 0 else f"continual_low_lr_{idx}"
            cand_dir = candidates_root / name
            overrides: dict[str, Any] = {
                "offline_data_path": str(dataset_dir),
                "output_dir": str(cand_dir),
                "draft_config_dict": dict(cfg_dict),
                "block_size": int(block_size),
                "num_anchors": int(num_anchors),
                "device": self.device,
                "dtype": dtype,
                "vram_limit_gib": self.vram_budget_gib,
            }
            if synthetic_mode:
                overrides.update(
                    {
                        "algorithm": algorithm,
                        "epochs": 1,
                        "max_steps": int(self.max_steps or 2),
                        "grad_accum": 1,
                    }
                )
            if self.max_steps is not None and not synthetic_mode:
                overrides["max_steps"] = int(self.max_steps)
            if idx > 0:
                if prev_final is None or not prev_final.exists():
                    break
                overrides["continual_training"] = True
                overrides["load_path"] = str(prev_final)
                overrides.setdefault("epochs", max(1, min(2, self.preset.epochs // 2)))
                if self.max_steps is None and not synthetic_mode:
                    overrides["max_steps"] = max(1, self.preset.epochs // 2)
            try:
                cfg = TrainConfig.from_preset(self.preset_name, **overrides)
                if "algorithm" not in overrides:
                    cfg.algorithm = algorithm
                trainer = VegaJetOfflineTrainer(cfg)
                summary = trainer.train()
                final_ckpt = Path(summary["checkpoint_dir"]) if summary.get("checkpoint_dir") else (
                    cand_dir / "final"
                )
                prev_final = final_ckpt
                rec = {
                    "name": name,
                    "status": "ok",
                    "checkpoint_dir": str(final_ckpt),
                    "initial_loss": summary.get("initial_loss"),
                    "final_loss": summary.get("final_loss"),
                    "loss_decreased": summary.get("loss_decreased"),
                    "eval": summary.get("eval", {}),
                    "steps_completed": summary.get("steps_completed"),
                    "total_sec": summary.get("total_sec"),
                    "peak_vram_gib": summary.get("peak_vram_gib"),
                    "config": {
                        "algorithm": cfg.algorithm,
                        "block_size": cfg.block_size,
                        "num_anchors": cfg.num_anchors,
                        "epochs": cfg.epochs,
                        "max_steps": cfg.max_steps,
                        "learning_rate": cfg.learning_rate,
                        "min_lr": cfg.min_lr,
                        "lr_decay_style": cfg.lr_decay_style,
                        "qat_scheme": cfg.qat_scheme,
                        "expert_qat_scheme": cfg.expert_qat_scheme,
                        "expert_lr_multiplier": cfg.expert_lr_multiplier,
                        "freeze_router": cfg.freeze_router,
                        "continual_training": cfg.continual_training,
                        "load_path": cfg.load_path,
                    },
                }
                records.append(rec)
            except Exception as exc:
                records.append({"name": name, "status": "error", "error": str(exc)})
                if not self.dry_run:
                    raise
        ok_recs = [r for r in records if r.get("status") == "ok"]
        if not ok_recs:
            raise RuntimeError(f"All candidates failed: {records}")
        # Choose highest final held-out eval_accept_len, tie-break lower final loss.
        def score(r: dict[str, Any]) -> tuple[float, float]:
            ev = r.get("eval") or {}
            acc = float(ev.get("eval_accept_len", float("-inf")))
            fl = float(r.get("final_loss") if r.get("final_loss") is not None else float("inf"))
            return (acc, -fl)

        chosen = max(ok_recs, key=score)
        return records, chosen

    def _resolve_base_checkpoint(self, run_dir: Path, dataset_dir: Path, *, synthetic_mode: bool, algorithm: str, cfg_dict: dict[str, Any], block_size: int, num_anchors: int, dtype: str) -> tuple[Path, str]:
        if not synthetic_mode:
            for candidate in (
                self.descriptor.draft_bf16_path,
                self.descriptor.draft_quant_path,
            ):
                if not candidate:
                    continue
                p = Path(candidate).expanduser()
                if p.is_dir() and (p / "dataset.json").exists():
                    continue
                if p.is_dir() and (
                    (p / "model.safetensors").is_file() or (p / "final" / "model.safetensors").is_file()
                ) and ((p / "config.json").is_file() or (p / "final" / "config.json").is_file()):
                    return p, f"descriptor:{candidate}"
                if p.is_file() and p.suffix == ".safetensors":
                    # Single-file production draft: create a run-local checkpoint dir
                    # containing a symlink/copy plus config.json; never mutate source.
                    bdir = run_dir / "base_ckpt"
                    bdir.mkdir(parents=True, exist_ok=True)
                    dst = bdir / "model.safetensors"
                    if not dst.exists():
                        try:
                            os.symlink(p, dst)
                        except OSError:
                            shutil.copy2(p, dst)
                    cfg_path = bdir / "config.json"
                    if not cfg_path.exists():
                        cfg_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
                    return bdir, f"descriptor_single_file:{candidate}"
        bdir = run_dir / "base_ckpt"
        if not (bdir / "final" / "model.safetensors").is_file():
            create_initial_checkpoint(
                algorithm,
                cfg_dict,
                bdir,
                block_size=block_size,
                num_anchors=num_anchors,
                dataset_dir=dataset_dir,
                qat_scheme=self.preset.qat_scheme,
                expert_qat_scheme=self.preset.expert_qat_scheme,
                device=self.device,
                dtype=dtype,
            )
        return bdir / "final", "seeded_initial_checkpoint"

    def _launch_command(self, artifact: Path) -> str:
        d = self.descriptor
        if d.overlay_env_var:
            return f"{d.overlay_env_var}={artifact} {d.live_command}"
        if d.repack_format == "hy41_dfly21_q8":
            return f"{d.live_command} --draft-q8 {artifact}"
        if d.repack_format in ("dflash2_serving", "mtp_safetensors"):
            return f"{d.live_command} --draft {artifact}"
        return f"{d.live_command} # artifact={artifact}"

    def _promote_artifact(
        self,
        run_dir: Path,
       *,
        chosen_ckpt: Path,
        repack_info: dict[str, Any],
        ab: ABReport,
    ) -> tuple[Path | None, str]:
        promoted_dir = self.output_root / "promoted" / self.engine_id
        promoted_dir.mkdir(parents=True, exist_ok=True)

        repack_dst = repack_info.get("dst")
        src_files: list[tuple[Path, str]] = []
        if repack_dst and Path(repack_dst).is_file():
            src_files.append((Path(repack_dst), Path(repack_dst).name))
        elif repack_dst and Path(repack_dst).is_dir():
            for f in sorted(Path(repack_dst).rglob("*")):
                if f.is_file():
                    src_files.append((f, str(f.relative_to(Path(repack_dst)))))
        else:
            # Dry-run fallback: promote the trainer checkpoint safetensors.
            ckpt_model = chosen_ckpt / "model.safetensors"
            if not ckpt_model.is_file():
                ckpt_file, _ = _find_checkpoint_file_safe(chosen_ckpt)
                ckpt_model = ckpt_file
            src_files.append((ckpt_model, ckpt_model.name))
            for meta_name in ("config.json", "train_config.json"):
                mf = chosen_ckpt / meta_name
                if mf.is_file():
                    src_files.append((mf, meta_name))

        copied: list[Path] = []
        hashes: dict[str, str] = {}
        for src, rel in src_files:
            dst = promoted_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(dst)
            hashes[rel] = _sha256_file(dst)

        primary = copied[0] if copied else promoted_dir
        launch = self._launch_command(primary)
        manifest = {
            "engine_id": self.engine_id,
            "display_name": self.descriptor.display_name,
            "repack_format": self.descriptor.repack_format,
            "source_checkpoint": str(chosen_ckpt),
            "run_dir": str(run_dir),
            "dry_run": self.dry_run,
            "isolated_experiment_only": bool(self.descriptor.read_only_workspace),
            "files": hashes,
            "launch_command": launch,
            "ab_gate": {
                "verdict": ab.verdict,
                "passed": ab.passed,
                "delta_accept_len": ab.delta_accept_len,
                "rel_gain_pct": ab.rel_gain_pct,
                "drift_base_abs": ab.drift_base_abs,
                "token_diffs": ab.token_diffs,
            },
            "created_unix": time.time(),
        }
        (promoted_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        launch_note = []
        if self.descriptor.read_only_workspace:
            launch_note.append(
                "# ISOLATED EXPERIMENT ONLY - do not copy into any live Nano workspace."
            )
        launch_note += [
            f"# engine: {self.engine_id} ({self.descriptor.display_name})",
            f"# repack_format: {self.descriptor.repack_format}",
            "# Live production binaries/weights were not modified by torchspec-vj.",
            launch,
        ]
        (promoted_dir / "LAUNCH.txt").write_text("\n".join(launch_note) + "\n", encoding="utf-8")
        launch_sh = promoted_dir / "launch.sh"
        launch_sh.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + launch + "\n", encoding="utf-8")
        try:
            launch_sh.chmod(0o755)
        except OSError:
            pass
        return promoted_dir, launch

    def _append_tsv(self, row: dict[str, Any]) -> Path:
        tsv = self.output_root / "DRAFT-TRIALS.tsv"
        self.output_root.mkdir(parents=True, exist_ok=True)
        columns = [
            "timestamp",
            "run_id",
            "engine",
            "algorithm",
            "preset",
            "verdict",
            "passed",
            "base_before_accept_len",
            "cand_accept_len",
            "base_after_accept_len",
            "delta_accept_len",
            "rel_gain_pct",
            "drift_base_abs",
            "token_diffs",
            "min_gain",
            "max_base_drift",
            "chosen_checkpoint",
            "repack_format",
            "dry_run",
            "reasons",
        ]
        is_new = not tsv.exists() or tsv.stat().st_size == 0
        with tsv.open("a", encoding="utf-8") as f:
            if is_new:
                f.write("\t".join(columns) + "\n")
            f.write("\t".join(_sanitize_tsv(row.get(c, "")) for c in columns) + "\n")
        return tsv

    # -- main pipeline -------------------------------------------------

    def run(self) -> dict[str, Any]:
        run_dir = self.output_root / "runs" / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {
            "run_id": self.run_id,
            "engine_id": self.engine_id,
            "display_name": self.descriptor.display_name,
            "preset": self.preset_name,
            "algorithm": self.descriptor.algorithm,
            "repack_format": self.descriptor.repack_format,
            "dry_run": self.dry_run,
            "device": self.device,
            "read_only_workspace": self.descriptor.read_only_workspace,
            "isolated_experiment": bool(self.descriptor.read_only_workspace),
            "output_root": str(self.output_root),
            "run_dir": str(run_dir),
        }
        stages: dict[str, Any] = {}
        report["stages"] = stages

        # Stage 1: dataset / capture.
        dataset_dir, synthetic_mode, ds_info = self._stage1_dataset(run_dir)
        stages["stage1_capture"] = ds_info

        # Tiny synthetic config for dry-run, engine-shaped config for real runs.
        algorithm = self.descriptor.algorithm
        synthetic_fallback = False
        block_size = int(self.preset.block_size)
        num_anchors = int(self.preset.num_anchors)
        dtype = "float32" if (self.device == "cpu" or synthetic_mode) else "bfloat16"
        if synthetic_mode:
            # If an algorithm-specific module is absent in this checkout, keep the
            # isolated dry-run pipeline functional using tiny DSpark.
            if algorithm in ("dfly21", "mtp_depth"):
                module = (
                    "torchspec.vegajet.models.dfly21"
                    if algorithm == "dfly21"
                    else "torchspec.vegajet.models.mtp_draft"
                )
                try:
                    __import__(module)
                except Exception:
                    algorithm = "dspark"
                    synthetic_fallback = True
            aux = list(self.descriptor.aux_layer_ids) or [1, 2]
            block_size = 4
            num_anchors = 8
            cfg_dict = synthetic_draft_config(
                algorithm,
                hidden_size=32,
                intermediate_size=64,
                vocab_size=128,
                num_target_layers=len(aux),
                target_layer_ids=aux,
                block_size=block_size,
                markov_rank=32,
            )
            report["synthetic_ok"] = {
                "synthetic": True,
                "algorithm": algorithm,
                "algorithm_fallback": synthetic_fallback,
                "block_size": block_size,
                "num_anchors": num_anchors,
                "draft_config": cfg_dict,
            }
        else:
            cfg_dict = self._engine_config_for_real_run()

        report["effective_algorithm"] = algorithm
        report["draft_config"] = cfg_dict

        # Stage 2: CPU-only preflight.
        preflight = run_preflight_checks(
            self.descriptor,
            self.preset,
            dataset_dir=dataset_dir,
            expected_hidden_size=32 if synthetic_mode else self.descriptor.hidden_size,
            expected_num_aux_layers=(len(self.descriptor.aux_layer_ids) or 2)
            if synthetic_mode
            else (len(self.descriptor.aux_layer_ids) or None),
            device=self.device,
            require_gpu=(not synthetic_mode and self.device != "cpu"),
            vram_budget_gib=self.vram_budget_gib,
        )
        stages["stage2_preflight"] = preflight
        if not preflight["ok"]:
            report["verdict"] = "REJECT"
            report["passed"] = False
            report["error"] = f"preflight failed: {preflight['failed']}"
            (run_dir / "REPORT.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            raise RuntimeError(report["error"])

        # Stage 3: candidate sweep.
        candidates, chosen = self._stage3_train_candidates(
            run_dir,
            dataset_dir,
            synthetic_mode=synthetic_mode,
            algorithm=algorithm,
            cfg_dict=cfg_dict,
            block_size=block_size,
            num_anchors=num_anchors,
            dtype=dtype,
        )
        assert chosen is not None
        chosen_ckpt = Path(chosen["checkpoint_dir"])
        stages["stage3_candidates"] = {"candidates": candidates, "chosen": chosen["name"]}

        # Prepare base checkpoint (seeded initial for synthetic/dry-run; descriptor for real).
        base_ckpt, base_source = self._resolve_base_checkpoint(
            run_dir,
            dataset_dir,
            synthetic_mode=synthetic_mode,
            algorithm=algorithm,
            cfg_dict=cfg_dict,
            block_size=block_size,
            num_anchors=num_anchors,
            dtype=dtype,
        )
        report["base_checkpoint"] = {"path": str(base_ckpt), "source": base_source}

        # Stage 4: repack into deployed target format.
        repack_dir = run_dir / "repack"
        repack_dir.mkdir(parents=True, exist_ok=True)
        repack_dst = repack_dir / f"{self.descriptor.repack_format}.safetensors"
        repack_info: dict[str, Any]
        ckpt_model_file = chosen_ckpt / "model.safetensors"
        if not ckpt_model_file.is_file():
            ckpt_model_file = chosen_ckpt
        try:
            repack_result = invoke_repack(
                self.descriptor.repack_format,
                ckpt_model_file,
                repack_dst,
                verify=True,
            )
            repack_info = {
                "status": "ok",
                "format": self.descriptor.repack_format,
                "src": str(ckpt_model_file),
                "dst": str(repack_dst),
                "result": repack_result,
            }
        except Exception as exc:
            if not self.dry_run:
                stages["stage4_repack"] = {
                    "status": "error",
                    "format": self.descriptor.repack_format,
                    "error": str(exc),
                }
                report["verdict"] = "REJECT"
                report["passed"] = False
                report["error"] = str(exc)
                (run_dir / "REPORT.json").write_text(
                    json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                raise
            repack_info = {
                "status": "skipped_dry_run",
                "format": self.descriptor.repack_format,
                "src": str(ckpt_model_file),
                "dst": None,
                "reason": str(exc),
            }
        stages["stage4_repack"] = repack_info

        # Stage 5: paired base -> cand -> base A/B gate.
        ab = run_paired_ab_offline(
            algorithm,
            base_ckpt,
            chosen_ckpt,
            dataset_dir,
            min_gain=self.min_gain,
            max_base_drift=self.max_base_drift,
            block_size=block_size,
            num_anchors=num_anchors,
            split="eval",
            device=self.device,
            dtype=dtype,
            max_samples=self.max_samples_eval,
        )
        stages["stage5_ab_gate"] = ab.to_dict()
        report["ab_gate"] = ab.to_dict()
        report["verdict"] = ab.verdict if ab.passed else "REJECT"
        report["passed"] = bool(ab.passed)

        # Stage 6: ledger + report + optional isolated promotion.
        promoted_dir = None
        launch_command = None
        if ab.passed:
            promoted_dir, launch_command = self._promote_artifact(
                run_dir,
                chosen_ckpt=chosen_ckpt,
                repack_info=repack_info,
                ab=ab,
            )
        stages["stage6_promotion"] = {
            "promoted": bool(ab.passed),
            "promoted_dir": str(promoted_dir) if promoted_dir else None,
            "launch_command": launch_command,
            "live_weights_mutated": False,
        }
        report["promoted_artifact"] = str(promoted_dir) if promoted_dir else None
        report["launch_command"] = launch_command

        tsv_row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "run_id": self.run_id,
            "engine": self.engine_id,
            "algorithm": algorithm,
            "preset": self.preset_name,
            "verdict": report["verdict"],
            "passed": report["passed"],
            "base_before_accept_len": f"{ab.base_before.mean_accept_len:.6f}",
            "cand_accept_len": f"{ab.cand.mean_accept_len:.6f}",
            "base_after_accept_len": f"{ab.base_after.mean_accept_len:.6f}",
            "delta_accept_len": f"{ab.delta_accept_len:.6f}",
            "rel_gain_pct": f"{ab.rel_gain_pct:.4f}",
            "drift_base_abs": f"{ab.drift_base_abs:.6f}",
            "token_diffs": ab.token_diffs,
            "min_gain": self.min_gain,
            "max_base_drift": self.max_base_drift,
            "chosen_checkpoint": str(chosen_ckpt),
            "repack_format": self.descriptor.repack_format,
            "dry_run": self.dry_run,
            "reasons": " | ".join(ab.reasons),
        }
        tsv_path = self._append_tsv(tsv_row)
        report["tsv_path"] = str(tsv_path)
        (run_dir / "REPORT.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return report


def _find_checkpoint_file_safe(path: Path) -> tuple[Path, Path]:
    if path.is_file():
        return path, path.parent
    for base in (path, path / "final"):
        for name in ("model.safetensors", "draft_model.safetensors", "pytorch_model.bin"):
            f = base / name
            if f.is_file():
                return f, base
    safes = sorted(path.glob("*.safetensors"))
    if safes:
        return safes[-1], path
    raise FileNotFoundError(f"No checkpoint file found in {path}")


__all__ = [
    "DraftTuningLoop",
    "capture_dumps_to_dataset",
    "create_initial_checkpoint",
    "create_synthetic_dataset",
    "generate_english_corpus",
    "invoke_repack",
    "run_preflight_checks",
    "synthetic_draft_config",
]
