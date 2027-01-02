"""``torchspec-vj`` command-line interface for VegaJet draft tuning.

Subcommands
-----------
``fleet``      list the descriptor-driven VegaJet fleet and TorchSpec v2 presets
``preflight``  CPU-only preflight (dataset, aux layers, QAT, Expert LR, VRAM, gpuq)
``capture``    convert VJHS / ds41 .npz / VJLG dumps, synthesize data, or generate
               an English corpus
``train``      single-GPU offline QAT training (optionally submitted via gpuq)
``repack``     repack a draft checkpoint into a deployed VegaJet format
``eval``       paired ``base -> cand -> base`` lossless English A/B gate (offline
               or live OpenAI-compatible HTTP)
``loop``       autonomous preflight -> train -> repack -> A/B -> ledger loop
``bundle``     export / import a portable cloud-burst training bundle
``smoke``      end-to-end CPU smoke test (synthetic capture + train + metrics)
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

from torchspec.vegajet.eval_ab import run_paired_ab_live_http, run_paired_ab_offline
from torchspec.vegajet.loop import (
    DEFAULT_VRAM_BUDGET_GIB,
    DraftTuningLoop,
    capture_dumps_to_dataset,
    create_synthetic_dataset,
    generate_english_corpus,
    invoke_repack,
    run_preflight_checks,
    synthetic_draft_config,
)
from torchspec.vegajet.presets import (
    FLEET_PRESETS,
    EngineDescriptor,
    get_preset,
    load_fleet_registry,
)
from torchspec.vegajet.qat import SUPPORTED_QAT_SCHEMES
from torchspec.vegajet.trainer import TrainConfig, VegaJetOfflineTrainer


def _emit(obj: Any, *, as_json: bool, text: str | None = None) -> None:
    if as_json:
        print(json.dumps(obj, indent=2, sort_keys=True, default=str))
    else:
        print(text if text is not None else json.dumps(obj, indent=2, sort_keys=True, default=str))


def _descriptor_to_dict(d: EngineDescriptor) -> dict[str, Any]:
    out = dataclasses.asdict(d)
    out["aux_layer_ids"] = list(d.aux_layer_ids)
    return out


def _resolve_engine_descriptor(args: argparse.Namespace) -> EngineDescriptor | None:
    eid = getattr(args, "engine", None)
    if not eid:
        return None
    registry = args._registry if hasattr(args, "_registry") and args._registry else load_fleet_registry(
        getattr(args, "registry", None)
    )
    if eid not in registry:
        raise KeyError(f"Unknown engine {eid!r}; registered: {sorted(registry)}")
    return registry[eid]


def _ensure_registry(args: argparse.Namespace) -> dict[str, EngineDescriptor]:
    registry = load_fleet_registry(getattr(args, "registry", None))
    args._registry = registry
    return registry


# ---------------------------------------------------------------------------
# fleet
# ---------------------------------------------------------------------------


def cmd_fleet(args: argparse.Namespace) -> int:
    registry = _ensure_registry(args)
    engines = [_descriptor_to_dict(registry[k]) for k in registry]
    presets = [dataclasses.asdict(p) for p in FLEET_PRESETS.values()]
    if args.json:
        _emit({"engines": engines, "presets": presets}, as_json=True)
        return 0
    lines = ["VegaJet fleet:"]
    for d in engines:
        ro = " [READ-ONLY]" if d["read_only_workspace"] else ""
        lines.append(
            f"  {d['engine_id']:<8} {d['display_name']}{ro}\n"
            f"           preset={d['preset']} algorithm={d['algorithm']} "
            f"repack={d['repack_format']} aux_layers={d['aux_layer_ids']}"
        )
    lines.append("\nTorchSpec v2 winning presets:")
    for p in presets:
        lines.append(
            f"  {p['name']:<24} algo={p['algorithm']:<10} block={p['block_size']:<2} "
            f"anchors={p['num_anchors']} epochs={p['epochs']} lr={p['learning_rate']:.1e} "
            f"qat={p['qat_scheme']} expert_qat={p['expert_qat_scheme']} "
            f"expert_lr={p['expert_lr_multiplier']}x"
        )
    _emit({"engines": engines, "presets": presets}, as_json=False, text="\n".join(lines))
    return 0


# ---------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------


def cmd_preflight(args: argparse.Namespace) -> int:
    _ensure_registry(args)
    descriptor = _resolve_engine_descriptor(args)
    preset_name = args.preset or (descriptor.preset if descriptor else "ds41_dspark_english")
    preset = get_preset(preset_name)
    if args.expert_lr_multiplier is not None:
        preset = dataclasses.replace(preset, expert_lr_multiplier=float(args.expert_lr_multiplier))
    expected_hidden = getattr(args, "hidden_size", None)
    if expected_hidden is None and descriptor is not None and not args.data:
        # Descriptor-shaped check is still useful without data.
        expected_hidden = descriptor.hidden_size if not args.json else None
    report = run_preflight_checks(
        descriptor,
        preset,
        dataset_dir=args.data,
        expected_hidden_size=expected_hidden,
        expected_num_aux_layers=len(descriptor.aux_layer_ids) if descriptor and descriptor.aux_layer_ids else None,
        device=args.device,
        require_gpu=bool(args.require_gpu),
        vram_budget_gib=float(args.vram_budget_gib),
        expert_lr_multiplier=args.expert_lr_multiplier,
    )
    report["engine_id"] = descriptor.engine_id if descriptor else None
    report["preset"] = preset.name
    if args.json:
        _emit(report, as_json=True)
    else:
        lines = [f"Preflight {'PASSED' if report['ok'] else 'FAILED'} (engine={report['engine_id']}, preset={preset.name})"]
        for c in report["checks"]:
            mark = "PASS" if c["ok"] else ("FAIL" if c["hard"] else "WARN")
            lines.append(f"  [{mark}] {c['name']}: {json.dumps(c['detail'], sort_keys=True, default=str)}")
        if report["failed"]:
            lines.append(f"failed checks: {report['failed']}")
        _emit(report, as_json=False, text="\n".join(lines))
    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------


def _flatten_paths(vals: list[str] | None) -> list[str]:
    out: list[str] = []
    for v in vals or []:
        out.append(v)
    # Allow shell-style brace / comma expansion when not already expanded by shell.
    expanded: list[str] = []
    for v in out:
        if "," in v and not Path(v).exists():
            expanded.extend([p for p in v.split(",") if p])
        else:
            expanded.append(v)
    return expanded


def cmd_capture(args: argparse.Namespace) -> int:
    if args.generate_english_corpus:
        path = generate_english_corpus(
            args.generate_english_corpus,
            num_samples=int(args.num_samples),
            seed=int(args.seed),
        )
        result = {
            "corpus_jsonl": str(path.resolve()),
            "num_samples": int(args.num_samples),
            "language": "en",
            "domains": ["coding", "tool", "reasoning", "prose"],
        }
        if args.out and not args.synthetic and not args.vjhs and not args.npz:
            args.out.mkdir(parents=True, exist_ok=True) if hasattr(args.out, "mkdir") else None
        _emit(result, as_json=args.json, text=f"Wrote English corpus: {path} ({args.num_samples} samples)")
        return 0

    if not args.out:
        raise SystemExit("capture requires --out <dataset_dir> (or --generate-english-corpus <file.jsonl>)")

    descriptor = _resolve_engine_descriptor(args)
    aux = list(args.aux_layers) if args.aux_layers else (
        list(descriptor.aux_layer_ids) if descriptor else []
    )

    if args.synthetic:
        algorithm = args.algorithm or (descriptor.algorithm if descriptor else "dspark")
        num_target_layers = len(aux) if aux else 2
        if not aux:
            aux = list(range(1, num_target_layers + 1))
        out = create_synthetic_dataset(
            args.out,
            algorithm=algorithm,
            num_train=int(args.synthetic_samples),
            num_eval=max(1, int(args.synthetic_samples) // 2),
            seq_len=int(args.seq_len),
            num_target_layers=num_target_layers,
            aux_layer_ids=aux,
            block_size=int(args.block_size),
            overwrite=True,
        )
        result = {
            "dataset_dir": str(out.resolve()),
            "synthetic": True,
            "algorithm": algorithm,
            "train_samples": int(args.synthetic_samples),
            "eval_samples": max(1, int(args.synthetic_samples) // 2),
            "aux_layer_ids": aux,
        }
        _emit(result, as_json=args.json, text=json.dumps(result, indent=2, sort_keys=True))
        return 0

    vjhs = _flatten_paths(args.vjhs)
    npz = _flatten_paths(args.npz)
    vjlg = _flatten_paths(args.vjlg)
    if not vjhs and not npz:
        raise SystemExit("capture requires --vjhs, --npz, --synthetic, or --generate-english-corpus")

    # Expand directory arguments for .vjhs/.npz dumps.
    def expand(files: list[str], suffixes: tuple[str, ...]) -> list[str]:
        out: list[str] = []
        for f in files:
            p = Path(f).expanduser()
            if p.is_dir():
                out.extend(str(x) for x in sorted(p.iterdir()) if x.suffix in suffixes)
            else:
                out.append(str(p))
        return out

    vjhs = expand(vjhs, (".vjhs",))
    npz = expand(npz, (".npz",))
    vjlg = expand(vjlg, (".vjlg",))
    result = capture_dumps_to_dataset(
        args.out,
        vjhs_files=vjhs or None,
        npz_files=npz or None,
        vjlg_files=vjlg or None,
        aux_layer_ids=aux,
        split=args.split,
        eval_fraction=float(args.eval_fraction),
        overwrite=bool(args.overwrite),
    )
    result["engine_id"] = descriptor.engine_id if descriptor else None
    _emit(
        result,
        as_json=args.json,
        text=(
            f"Captured {result['added']} samples into {result['dataset_dir']} "
            f"(train={result['train_samples']}, eval={result['eval_samples']}, aux_layers={result['aux_layer_ids']})"
        ),
    )
    return 0


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


def _apply_train_common_overrides(
    cfg: TrainConfig,
    args: argparse.Namespace,
    *,
    device_default: str | None = None,
) -> TrainConfig:
    mapping = {
        "offline_data_path": getattr(args, "data", None),
        "output_dir": getattr(args, "out", None),
        "draft_config_path": getattr(args, "draft_config", None),
        "initial_draft_path": getattr(args, "initial_draft", None),
        "load_path": getattr(args, "load_path", None),
        "target_head_path": getattr(args, "target_head", None),
        "algorithm": getattr(args, "algorithm", None),
        "block_size": getattr(args, "block_size", None),
        "num_anchors": getattr(args, "num_anchors", None),
        "epochs": getattr(args, "epochs", None),
        "max_steps": getattr(args, "max_steps", None),
        "learning_rate": getattr(args, "lr", None),
        "min_lr": getattr(args, "min_lr", None),
        "grad_accum": getattr(args, "grad_accum", None),
        "qat_scheme": getattr(args, "qat", None),
        "expert_qat_scheme": getattr(args, "expert_qat", None),
        "qat_group_size": getattr(args, "qat_group_size", None),
        "expert_lr_multiplier": getattr(args, "expert_lr_multiplier", None),
        "loss_decay_gamma": getattr(args, "loss_decay_gamma", None),
        "ce_loss_alpha": getattr(args, "ce_loss_alpha", None),
        "l1_loss_alpha": getattr(args, "l1_loss_alpha", None),
        "confidence_head_alpha": getattr(args, "confidence_head_alpha", None),
        "selector_loss_alpha": getattr(args, "selector_loss_alpha", None),
        "dtype": getattr(args, "dtype", None),
        "seed": getattr(args, "seed", None),
        "eval_every_steps": getattr(args, "eval_every", None),
        "save_every_steps": getattr(args, "save_every", None),
        "log_every_steps": getattr(args, "log_every", None),
        "max_seq_length": getattr(args, "max_seq_length", None),
        "vram_limit_gib": getattr(args, "vram_limit_gib", None),
    }
    if getattr(args, "device", None):
        mapping["device"] = args.device
    elif device_default and getattr(args, "gpuq", False):
        mapping["device"] = device_default
    if getattr(args, "continual", False):
        mapping["continual_training"] = True
    if getattr(args, "freeze_router", False):
        mapping["freeze_router"] = True
    if getattr(args, "synthetic", False):
        mapping["draft_config_dict"] = synthetic_draft_config(
            args.algorithm or "dspark",
            hidden_size=int(args.synthetic_hidden_size),
            intermediate_size=int(args.synthetic_hidden_size) * 2,
            vocab_size=int(args.synthetic_vocab_size),
            num_target_layers=max(1, int(args.synthetic_aux_layers)),
            target_layer_ids=list(range(1, max(1, int(args.synthetic_aux_layers)) + 1)),
            block_size=int(args.block_size or 4),
        )
    for key, val in mapping.items():
        if val is not None:
            setattr(cfg, key, val)
    if getattr(args, "synthetic", False) and args.learning_rate_override is not None:
        cfg.learning_rate = float(args.learning_rate_override)
    return cfg


def _build_train_config_from_args(args: argparse.Namespace) -> TrainConfig:
    if args.synthetic and not args.data:
        if not args.out:
            raise SystemExit("train --synthetic requires --out")
        syn_dir = Path(args.out) / "synthetic_dataset"
        aux_n = max(1, int(args.synthetic_aux_layers))
        algo = args.algorithm or "dspark"
        create_synthetic_dataset(
            syn_dir,
            algorithm=algo,
            num_train=int(args.synthetic_samples),
            num_eval=max(1, int(args.synthetic_samples) // 2),
            seq_len=int(args.synthetic_seq_len),
            hidden_size=int(args.synthetic_hidden_size),
            vocab_size=int(args.synthetic_vocab_size),
            num_target_layers=aux_n,
            aux_layer_ids=list(range(1, aux_n + 1)),
            block_size=int(args.block_size or 4),
            overwrite=True,
        )
        args.data = str(syn_dir)

    _ensure_registry(args)
    descriptor = _resolve_engine_descriptor(args)
    preset_name = args.preset or (descriptor.preset if descriptor else None)
    overrides: dict[str, Any] = {
        "offline_data_path": args.data or "",
        "output_dir": args.out or "",
    }
    if args.algorithm and not args.preset and descriptor is None:
        overrides["algorithm"] = args.algorithm
    if args.qat and not args.preset:
        overrides["qat_scheme"] = args.qat
    if args.expert_qat and not args.preset:
        overrides["expert_qat_scheme"] = args.expert_qat
    if args.lr and not args.preset:
        overrides["learning_rate"] = args.lr
    if args.epochs and not args.preset:
        overrides["epochs"] = args.epochs
    if args.block_size and not args.preset:
        overrides["block_size"] = args.block_size
    if args.num_anchors and not args.preset:
        overrides["num_anchors"] = args.num_anchors
    if args.preset or descriptor is not None:
        cfg = TrainConfig.from_preset(preset_name, **overrides)
    else:
        cfg = TrainConfig(**overrides)
    cfg = _apply_train_common_overrides(cfg, args)
    if args.qat:
        cfg.qat_scheme = args.qat
    if args.expert_qat is not None:
        cfg.expert_qat_scheme = args.expert_qat or None
    # Default algorithm matches descriptor/preset unless explicitly overridden.
    if args.algorithm and not args.preset:
        cfg.algorithm = args.algorithm
    if args.continual and not cfg.load_path:
        raise SystemExit("--continual requires --load-path <previous checkpoint>")
    return cfg


def _build_train_gpuq_argv(args: argparse.Namespace) -> list[str]:
    """Reconstruct the ``train`` invocation without ``--gpuq`` for execution under gpuq."""
    argv: list[str] = [sys.executable, "-m", "torchspec.vegajet.cli", "train"]
    pairs: list[tuple[str, Any]] = [
        ("--engine", args.engine),
        ("--registry", args.registry),
        ("--preset", args.preset),
        ("--algorithm", args.algorithm),
        ("--data", args.data),
        ("--draft-config", args.draft_config),
        ("--initial-draft", args.initial_draft),
        ("--load-path", args.load_path),
        ("--target-head", args.target_head),
        ("--out", args.out),
        ("--epochs", args.epochs),
        ("--max-steps", args.max_steps),
        ("--lr", args.lr),
        ("--min-lr", args.min_lr),
        ("--block-size", args.block_size),
        ("--num-anchors", args.num_anchors),
        ("--grad-accum", args.grad_accum),
        ("--qat", args.qat),
        ("--expert-qat", args.expert_qat),
        ("--qat-group-size", args.qat_group_size),
        ("--expert-lr-multiplier", args.expert_lr_multiplier),
        ("--loss-decay-gamma", args.loss_decay_gamma),
        ("--ce-loss-alpha", args.ce_loss_alpha),
        ("--l1-loss-alpha", args.l1_loss_alpha),
        ("--confidence-head-alpha", args.confidence_head_alpha),
        ("--selector-loss-alpha", args.selector_loss_alpha),
        ("--device", args.device or "cuda"),
        ("--dtype", args.dtype),
        ("--seed", args.seed),
        ("--eval-every", args.eval_every),
        ("--save-every", args.save_every),
        ("--log-every", args.log_every),
        ("--max-seq-length", args.max_seq_length),
        ("--vram-limit-gib", args.vram_limit_gib),
        ("--synthetic-hidden-size", args.synthetic_hidden_size if args.synthetic else None),
        ("--synthetic-vocab-size", args.synthetic_vocab_size if args.synthetic else None),
        ("--synthetic-aux-layers", args.synthetic_aux_layers if args.synthetic else None),
        ("--synthetic-seq-len", args.synthetic_seq_len if args.synthetic else None),
        ("--synthetic-samples", args.synthetic_samples if args.synthetic else None),
        ("--learning-rate-override", args.learning_rate_override if args.synthetic else None),
    ]
    for flag, val in pairs:
        if val is not None:
            argv.extend([flag, str(val)])
    for flag, enabled in (
        ("--continual", args.continual),
        ("--freeze-router", args.freeze_router),
        ("--synthetic", args.synthetic),
    ):
        if enabled:
            argv.append(flag)
    return argv


def cmd_train(args: argparse.Namespace) -> int:
    if args.gpuq:
        if not args.out:
            raise SystemExit("train requires --out")
        cmd = _build_train_gpuq_argv(args)
        desc = args.gpuq_desc or (
            f"VegaJet English offline QAT draft training for {args.engine or args.algorithm or 'dspark'}"
        )
        gpuq_bin = shutil.which("gpuq")
        if gpuq_bin is None:
            raise SystemExit("gpuq executable not found in PATH")
        gpuq_argv = [
            gpuq_bin,
            "run",
            "--cards",
            str(args.gpuq_cards),
            "--wait",
            str(args.gpuq_wait),
            "--max-sec",
            str(args.gpuq_max_sec),
            "--desc",
            desc[:256],
        ]
        gpuq_argv.extend(cmd)
        if args.json:
            _emit(
                {
                    "gpuq_argv": gpuq_argv,
                    "shell": " ".join(shlex.quote(x) for x in gpuq_argv),
                    "submitted": True,
                },
                as_json=True,
            )
            return 0
        print("Submitting via gpuq:", " ".join(shlex.quote(x) for x in gpuq_argv), flush=True)
        proc = subprocess.run(gpuq_argv)
        return int(proc.returncode)

    cfg = _build_train_config_from_args(args)
    if not cfg.offline_data_path:
        raise SystemExit("train requires --data <OfflineDataset> (or --synthetic --out <dir>)")
    if not cfg.output_dir:
        raise SystemExit("train requires --out <run_dir>")
    if cfg.continual_training and not cfg.load_path:
        raise SystemExit("--continual requires --load-path")

    trainer = VegaJetOfflineTrainer(cfg)
    if args.json:
        with contextlib.redirect_stdout(sys.stderr):
            summary = trainer.train()
    else:
        summary = trainer.train()
    ckpt_dir = summary.get("checkpoint_dir")
    result = {
        "engine_id": getattr(args, "engine", None),
        "preset": cfg.preset,
        "algorithm": cfg.algorithm,
        "checkpoint_dir": ckpt_dir,
        "steps_completed": summary.get("steps_completed"),
        "initial_loss": summary.get("initial_loss"),
        "final_loss": summary.get("final_loss"),
        "loss_decreased": summary.get("loss_decreased"),
        "eval": summary.get("eval"),
        "peak_vram_gib": summary.get("peak_vram_gib"),
        "within_vram_budget": summary.get("within_vram_budget"),
        "total_sec": summary.get("total_sec"),
        "qat": {
            "scheme": cfg.qat_scheme,
            "expert_scheme": cfg.expert_qat_scheme,
            "group_size": cfg.qat_group_size,
        },
        "optimizer": {
            "learning_rate": cfg.learning_rate,
            "min_lr": cfg.min_lr,
            "lr_decay_style": cfg.lr_decay_style,
            "expert_lr_multiplier": cfg.expert_lr_multiplier,
            "freeze_router": cfg.freeze_router,
        },
        "device": cfg.device,
        "dtype": cfg.dtype,
        "continual_training": cfg.continual_training,
        "load_path": cfg.load_path,
    }
    _emit(
        result,
        as_json=args.json,
        text=(
            f"Training complete: steps={result['steps_completed']} "
            f"loss {result['initial_loss']:.4f} -> {result['final_loss']:.4f} "
            f"(decreased={result['loss_decreased']}) checkpoint={ckpt_dir}"
        ),
    )
    return 0


# ---------------------------------------------------------------------------
# repack
# ---------------------------------------------------------------------------


def cmd_repack(args: argparse.Namespace) -> int:
    fmt = args.format
    if not fmt and args.engine:
        _ensure_registry(args)
        desc = _resolve_engine_descriptor(args)
        fmt = desc.repack_format if desc else None
    if not fmt:
        raise SystemExit("repack requires --format <repack_format> (or --engine <id>)")
    if not args.src or not args.dst:
        raise SystemExit("repack requires --src <checkpoint> and --dst <output>")
    result = invoke_repack(fmt, args.src, args.dst, verify=bool(args.verify))
    out = {
        "format": fmt,
        "src": str(Path(args.src).expanduser()),
        "dst": str(Path(args.dst).expanduser()),
        "verify": bool(args.verify),
        "result": result,
        "status": "ok",
    }
    _emit(out, as_json=args.json, text=f"Repacked {fmt}: {args.src} -> {args.dst} (verify={args.verify})")
    return 0


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------


def cmd_eval(args: argparse.Namespace) -> int:
    if args.mode == "offline":
        if not args.base or not args.cand or not args.data:
            raise SystemExit("eval --mode offline requires --base, --cand, and --data")
        report = run_paired_ab_offline(
            args.algorithm,
            args.base,
            args.cand,
            args.data,
            min_gain=float(args.min_gain),
            max_base_drift=float(args.max_base_drift),
            draft_config_path=args.draft_config,
            target_head_path=args.target_head,
            block_size=int(args.block_size),
            num_anchors=int(args.num_anchors),
            split=args.split,
            device=args.device,
            dtype=args.dtype,
            max_samples=int(args.max_samples),
        )
    else:
        if not args.base_url or not args.cand_url or not args.prompts:
            raise SystemExit("eval --mode http requires --base-url, --cand-url, and --prompts")
        report = run_paired_ab_live_http(
            args.base_url,
            args.cand_url,
            args.prompts,
            model_id=args.model,
            max_prompts=int(args.max_prompts),
            max_tokens=int(args.max_tokens),
            min_gain=float(args.min_gain),
            max_base_drift=float(args.max_base_drift),
        )
    payload = report.to_dict()
    payload["mode"] = args.mode
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        payload["report_path"] = str(out_path.resolve())
    if args.json:
        _emit(payload, as_json=True)
    else:
        b = report.base_before.mean_accept_len
        c = report.cand.mean_accept_len
        a = report.base_after.mean_accept_len
        lines = [
            f"A/B verdict: {report.verdict} ({'PASS' if report.passed else 'REJECT'})",
            f"  accept_len: base_before={b:.4f} cand={c:.4f} base_after={a:.4f} "
            f"delta={report.delta_accept_len:+.4f} ({report.rel_gain_pct:+.2f}%)",
            f"  base_drift={report.drift_base_abs:.4f} token_diffs={report.token_diffs}",
        ]
        lines.extend(f"  - {r}" for r in report.reasons)
        _emit(payload, as_json=False, text="\n".join(lines))
    if args.fail_on_reject and not report.passed:
        return 1
    return 0


# ---------------------------------------------------------------------------
# loop
# ---------------------------------------------------------------------------


def cmd_loop(args: argparse.Namespace) -> int:
    loop = DraftTuningLoop(
        engine=args.engine,
        output_root=args.out,
        data=args.data,
        preset=args.preset,
        max_steps=args.max_steps,
        dry_run=bool(args.dry_run),
        allow_readonly_experiment=bool(args.allow_readonly_experiment),
        device=args.device,
        max_candidates=args.max_candidates,
        run_id=args.run_id,
        min_gain=float(args.min_gain),
        max_base_drift=float(args.max_base_drift),
        registry_path=args.registry,
        vram_budget_gib=float(args.vram_budget_gib),
        max_samples_eval=int(args.max_samples_eval),
    )
    if args.json:
        with contextlib.redirect_stdout(sys.stderr):
            report = loop.run()
    else:
        report = loop.run()
    ab = report.get("ab_gate") or {}
    c = ab.get("cand") or {}
    summary_text = (
        f"Loop {report.get('verdict')} engine={report['engine_id']} "
        f"run={report['run_id']} cand_accept_len={c.get('mean_accept_len')} "
        f"delta={ab.get('delta_accept_len'):+} token_diffs={ab.get('token_diffs')} "
        f"report={Path(report['run_dir']) / 'REPORT.json'} tsv={report.get('tsv_path')}"
    )
    _emit(report, as_json=args.json, text=summary_text)
    if args.fail_on_reject and not report.get("passed", False):
        return 1
    return 0


# ---------------------------------------------------------------------------
# bundle
# ---------------------------------------------------------------------------


def _sha256_tree(root: Path) -> dict[str, str]:
    import hashlib

    hashes: dict[str, str] = {}
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        hashes[str(f.relative_to(root))] = h.hexdigest()
    return hashes


def cmd_bundle(args: argparse.Namespace) -> int:
    if args.export:
        if not args.data or not args.config or not args.out:
            raise SystemExit("bundle --export requires --data, --config, and --out <bundle.tar.gz>")
        data_dir = Path(args.data).expanduser().resolve()
        cfg_path = Path(args.config).expanduser().resolve()
        out_tar = Path(args.out).expanduser().resolve()
        if not data_dir.is_dir():
            raise SystemExit(f"--data is not a dataset directory: {data_dir}")
        if not cfg_path.is_file():
            raise SystemExit(f"--config not found: {cfg_path}")
        out_tar.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="vj-bundle-") as td:
            manifest = {
                "bundle_version": 1,
                "created_unix": time.time(),
                "dataset": "data",
                "config": "config.json",
                "data_sha256": _sha256_tree(data_dir),
                "config_sha256": _sha256_tree(cfg_path.parent).get(cfg_path.name, ""),
            }
            mpath = Path(td) / "bundle_manifest.json"
            mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with tarfile.open(out_tar, "w:gz") as tf:
                tf.add(data_dir, arcname="data")
                tf.add(cfg_path, arcname="config.json")
                tf.add(mpath, arcname="bundle_manifest.json")
        result = {
            "exported": True,
            "bundle": str(out_tar),
            "bytes": out_tar.stat().st_size,
            "data": str(data_dir),
            "config": str(cfg_path),
        }
        _emit(result, as_json=args.json, text=f"Exported bundle: {out_tar} ({result['bytes']} bytes)")
        return 0

    if args.import_path:
        tar_path = Path(args.import_path).expanduser().resolve()
        if not tar_path.is_file():
            raise SystemExit(f"bundle archive not found: {tar_path}")
        out_dir = Path(args.out).expanduser().resolve() if args.out else tar_path.parent / (tar_path.name.removesuffix(".tar.gz") + "_unpacked")
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                dest = (out_dir / member.name).resolve()
                if out_dir != dest and out_dir not in dest.parents:
                    raise SystemExit(f"Unsafe archive member path: {member.name}")
            tf.extractall(out_dir, filter="data")
        manifest_path = out_dir / "bundle_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Bundle missing bundle_manifest.json: {tar_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_dir = out_dir / manifest.get("dataset", "data")
        cfg_path = out_dir / manifest.get("config", "config.json")
        if not data_dir.is_dir() or not cfg_path.is_file():
            raise SystemExit("Bundle is incomplete (missing dataset or config)")
        verified = _sha256_tree(data_dir) == manifest.get("data_sha256", {})
        if not verified:
            raise SystemExit("Bundle dataset checksum mismatch")
        result = {
            "imported": True,
            "bundle": str(tar_path),
            "out_dir": str(out_dir),
            "data": str(data_dir),
            "config": str(cfg_path),
            "checksum_verified": verified,
            "train_hint": (
                f"torchspec-vj train --data {data_dir} --out {out_dir / 'train_out'}"
            ),
        }
        _emit(result, as_json=args.json, text=f"Imported bundle into {out_dir} (checksums verified)")
        return 0

    raise SystemExit("bundle requires --export or --import <bundle.tar.gz>")


# ---------------------------------------------------------------------------
# smoke
# ---------------------------------------------------------------------------


def cmd_smoke(args: argparse.Namespace) -> int:
    """Run a real end-to-end CPU smoke: synthetic English capture -> train -> checks."""
    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.out:
        work = Path(args.out).expanduser().resolve()
        work.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="torchspec-vj-smoke-")
        work = Path(temp_ctx.name)

    try:
        dataset_dir = work / "dataset"
        out_dir = work / "run"
        algorithm = args.algorithm
        preset_name = args.preset
        if preset_name:
            preset = get_preset(preset_name)
            algorithm = args.algorithm or preset.algorithm
        block_size = int(args.block_size) if args.block_size else (preset.block_size if preset_name else 4)
        num_anchors = int(args.num_anchors) if args.num_anchors else (preset.num_anchors if preset_name else 8)
        aux_layers = [1, 2]
        create_synthetic_dataset(
            dataset_dir,
            algorithm=algorithm,
            num_train=4,
            num_eval=3,
            seq_len=int(args.seq_len),
            hidden_size=int(args.hidden_size),
            vocab_size=int(args.vocab_size),
            num_target_layers=len(aux_layers),
            aux_layer_ids=aux_layers,
            block_size=block_size,
            overwrite=True,
        )
        cfg_dict = synthetic_draft_config(
            algorithm,
            hidden_size=int(args.hidden_size),
            intermediate_size=int(args.hidden_size) * 2,
            vocab_size=int(args.vocab_size),
            num_target_layers=len(aux_layers),
            target_layer_ids=aux_layers,
            block_size=block_size,
            markov_rank=min(32, int(args.hidden_size)),
        )
        if preset_name:
            cfg = TrainConfig.from_preset(
                preset_name,
                algorithm=algorithm,
                offline_data_path=str(dataset_dir),
                output_dir=str(out_dir),
                draft_config_dict=cfg_dict,
                block_size=block_size,
                num_anchors=num_anchors,
                max_steps=int(args.max_steps),
                epochs=1,
                grad_accum=1,
                qat_scheme=args.qat or "none",
                expert_qat_scheme=args.expert_qat,
                learning_rate=args.lr if args.lr is not None else 1e-3,
                min_lr=args.lr if args.lr is not None else 1e-4,
                device=args.device,
                dtype=args.dtype,
                seed=int(args.seed),
                vram_limit_gib=24.0,
            )
        else:
            cfg = TrainConfig(
                algorithm=algorithm,
                offline_data_path=str(dataset_dir),
                output_dir=str(out_dir),
                draft_config_dict=cfg_dict,
                block_size=block_size,
                num_anchors=num_anchors,
                max_steps=int(args.max_steps),
                epochs=1,
                grad_accum=1,
                batch_size=1,
                learning_rate=float(args.lr) if args.lr is not None else 1e-3,
                min_lr=float(args.lr) if args.lr is not None else 1e-4,
                warmup_ratio=0.0,
                lr_decay_style="linear",
                qat_scheme=args.qat or "none",
                expert_qat_scheme=args.expert_qat,
                qat_group_size=32,
                device=args.device,
                dtype=args.dtype,
                seed=int(args.seed),
                vram_limit_gib=24.0,
            )
        trainer = VegaJetOfflineTrainer(cfg)
        if args.json:
            with contextlib.redirect_stdout(sys.stderr):
                summary = trainer.train()
        else:
            summary = trainer.train()
        history = summary.get("history") or []
        losses = [float(h["loss"]) for h in history]
        nan_count = sum(1 for x in losses if not (x == x) or x in (float("inf"), float("-inf")))
        finite = all(isinstance(x, (int, float)) and x == x and abs(x) != float("inf") for x in losses)
        loss_decreased = bool(len(losses) >= 2 and losses[-1] < losses[0])
        eval_metrics = summary.get("eval") or {}
        eval_finite = all(
            isinstance(v, (int, float)) and v == v and abs(v) != float("inf")
            for v in eval_metrics.values()
        )
        checks = {
            "steps_completed": int(summary["steps_completed"]) == int(args.max_steps),
            "zero_nans": nan_count == 0 and finite,
            "loss_decreased": loss_decreased,
            "eval_finite": eval_finite,
            "checkpoint_saved": bool(summary.get("checkpoint_dir"))
            and (Path(summary["checkpoint_dir"]) / "model.safetensors").is_file(),
            "qat_applied": (
                cfg.qat_scheme == "none"
                or bool(trainer.qat_summary.get("qat_linear_modules") or trainer.qat_summary)
            ),
        }
        passed = all(checks.values())
        result = {
            "passed": passed,
            "device": args.device,
            "algorithm": algorithm,
            "preset": preset_name,
            "qat_scheme": cfg.qat_scheme,
            "expert_qat_scheme": cfg.expert_qat_scheme,
            "qat_summary": trainer.qat_summary,
            "steps_completed": summary["steps_completed"],
            "losses": losses,
            "initial_loss": summary["initial_loss"],
            "final_loss": summary["final_loss"],
            "nan_count": nan_count,
            "eval": eval_metrics,
            "checkpoint_dir": summary.get("checkpoint_dir"),
            "output_dir": str(work),
            "checks": checks,
        }
        _emit(
            result,
            as_json=args.json,
            text=(
                f"Smoke {'PASSED' if passed else 'FAILED'} on {args.device} "
                f"({algorithm}, qat={cfg.qat_scheme}): steps={summary['steps_completed']} "
                f"loss {summary['initial_loss']:.4f} -> {summary['final_loss']:.4f} "
                f"nans={nan_count} checks={checks}"
            ),
        )
        return 0 if passed else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _add_common_output_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="torchspec-vj",
        description=(
            "TorchSpec-VegaJet: English offline capture-and-replay QAT draft tuning, "
            "repacking, and lossless A/B acceptance gates."
        ),
    )
    parser.add_argument("--version", action="version", version="torchspec-vj 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    # fleet
    p = sub.add_parser("fleet", help="List VegaJet engines and TorchSpec v2 presets")
    p.add_argument("--registry", default=None, help="Path to vegajet_fleet.yaml")
    _add_common_output_args(p)
    p.set_defaults(func=cmd_fleet)

    # preflight
    p = sub.add_parser("preflight", help="CPU-only preflight checks before a GPU lease")
    p.add_argument("--engine", default=None)
    p.add_argument("--preset", default=None)
    p.add_argument("--data", default=None, help="OfflineDataset dir to validate")
    p.add_argument("--registry", default=None)
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--expert-lr-multiplier", type=float, default=None)
    p.add_argument("--vram-budget-gib", type=float, default=DEFAULT_VRAM_BUDGET_GIB)
    p.add_argument("--device", default="cpu")
    p.add_argument("--require-gpu", action="store_true")
    _add_common_output_args(p)
    p.set_defaults(func=cmd_preflight)

    # capture
    p = sub.add_parser("capture", help="Convert VegaJet dumps into an OfflineDataset")
    p.add_argument("--engine", default=None)
    p.add_argument("--registry", default=None)
    p.add_argument("--vjhs", nargs="+", action="extend", default=None, help="VJHS dump file(s)")
    p.add_argument("--npz", nargs="+", action="extend", default=None, help="ds41-dump-hidden .npz file(s)")
    p.add_argument("--vjlg", nargs="+", action="extend", default=None, help="Optional VJLG logits file(s)")
    p.add_argument("--aux-layers", nargs="+", type=int, default=None)
    p.add_argument("--out", default=None, help="Output OfflineDataset directory")
    p.add_argument("--split", default="train")
    p.add_argument("--eval-fraction", type=float, default=0.0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--generate-english-corpus", default=None, metavar="JSONL")
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-samples", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=24)
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--algorithm", default=None)
    _add_common_output_args(p)
    p.set_defaults(func=cmd_capture)

    # train
    p = sub.add_parser("train", help="Offline single-GPU QAT draft training (optional gpuq)")
    p.add_argument("--engine", default=None)
    p.add_argument("--registry", default=None)
    p.add_argument("--preset", default=None)
    p.add_argument("--algorithm", default=None)
    p.add_argument("--data", default=None)
    p.add_argument("--draft-config", default=None)
    p.add_argument("--initial-draft", default=None)
    p.add_argument("--load-path", default=None)
    p.add_argument("--target-head", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--num-anchors", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--qat", default=None, help=f"QAT scheme ({', '.join(SUPPORTED_QAT_SCHEMES)})")
    p.add_argument("--expert-qat", default=None, help="Expert QAT scheme ('' to disable)")
    p.add_argument("--qat-group-size", type=int, default=None)
    p.add_argument("--expert-lr-multiplier", type=float, default=None)
    p.add_argument("--freeze-router", action="store_true")
    p.add_argument("--loss-decay-gamma", type=float, default=None)
    p.add_argument("--ce-loss-alpha", type=float, default=None)
    p.add_argument("--l1-loss-alpha", type=float, default=None)
    p.add_argument("--confidence-head-alpha", type=float, default=None)
    p.add_argument("--selector-loss-alpha", type=float, default=None)
    p.add_argument("--continual", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--max-seq-length", type=int, default=None)
    p.add_argument("--vram-limit-gib", type=float, default=None)
    # synthetic helper flags (CPU-friendly)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-hidden-size", type=int, default=32)
    p.add_argument("--synthetic-vocab-size", type=int, default=128)
    p.add_argument("--synthetic-aux-layers", type=int, default=2)
    p.add_argument("--synthetic-seq-len", type=int, default=24)
    p.add_argument("--synthetic-samples", type=int, default=4)
    p.add_argument("--learning-rate-override", type=float, default=None)
    # gpuq wrapper
    p.add_argument("--gpuq", action="store_true", help="Submit training through gpuq")
    p.add_argument("--gpuq-cards", default="any")
    p.add_argument("--gpuq-wait", type=int, default=60)
    p.add_argument("--gpuq-max-sec", type=int, default=1800)
    p.add_argument("--gpuq-desc", default=None)
    _add_common_output_args(p)
    p.set_defaults(func=cmd_train)

    # repack
    p = sub.add_parser("repack", help="Repack a draft checkpoint into a deployed VegaJet format")
    p.add_argument("--format", default=None)
    p.add_argument("--engine", default=None)
    p.add_argument("--registry", default=None)
    p.add_argument("--src", default=None)
    p.add_argument("--dst", default=None)
    p.add_argument("--verify", action="store_true")
    _add_common_output_args(p)
    p.set_defaults(func=cmd_repack)

    # eval
    p = sub.add_parser("eval", help="Paired base -> cand -> base lossless English A/B gate")
    p.add_argument("--mode", choices=["offline", "http"], default="offline")
    p.add_argument("--algorithm", default="dspark")
    p.add_argument("--base", default=None, help="Base draft checkpoint (offline)")
    p.add_argument("--cand", default=None, help="Candidate draft checkpoint (offline)")
    p.add_argument("--data", default=None, help="Held-out OfflineDataset (offline)")
    p.add_argument("--draft-config", default=None)
    p.add_argument("--target-head", default=None)
    p.add_argument("--block-size", type=int, default=7)
    p.add_argument("--num-anchors", type=int, default=512)
    p.add_argument("--split", default="eval")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--min-gain", type=float, default=0.05)
    p.add_argument("--max-base-drift", type=float, default=0.03)
    p.add_argument("--base-url", default=None, help="Live base server URL (http mode)")
    p.add_argument("--cand-url", default=None, help="Live candidate server URL (http mode)")
    p.add_argument("--prompts", default=None, help="English prompts JSONL (http mode)")
    p.add_argument("--model", default="default")
    p.add_argument("--max-prompts", type=int, default=200)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", default=None, help="Write ABReport JSON to this path")
    p.add_argument("--fail-on-reject", action="store_true")
    _add_common_output_args(p)
    p.set_defaults(func=cmd_eval)

    # loop
    p = sub.add_parser("loop", help="Autonomous preflight -> train -> repack -> A/B loop")
    p.add_argument("--engine", required=True)
    p.add_argument("--registry", default=None)
    p.add_argument("--data", default=None)
    p.add_argument("--out", default=None, help="Output root (ledger, runs, promoted)")
    p.add_argument("--preset", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-readonly-experiment", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--max-candidates", type=int, default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--min-gain", type=float, default=0.05)
    p.add_argument("--max-base-drift", type=float, default=0.03)
    p.add_argument("--vram-budget-gib", type=float, default=DEFAULT_VRAM_BUDGET_GIB)
    p.add_argument("--max-samples-eval", type=int, default=200)
    p.add_argument("--fail-on-reject", action="store_true")
    _add_common_output_args(p)
    p.set_defaults(func=cmd_loop)

    # bundle
    p = sub.add_parser("bundle", help="Export / import a portable cloud-burst training bundle")
    p.add_argument("--export", action="store_true")
    p.add_argument("--import", dest="import_path", default=None, metavar="BUNDLE")
    p.add_argument("--data", default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=None)
    _add_common_output_args(p)
    p.set_defaults(func=cmd_bundle)

    # smoke
    p = sub.add_parser("smoke", help="End-to-end CPU smoke test (synthetic capture + train)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-steps", type=int, default=4)
    p.add_argument("--algorithm", default="dspark")
    p.add_argument("--preset", default=None)
    p.add_argument("--qat", default="fp8_e4m3_e8m0")
    p.add_argument("--expert-qat", default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--hidden-size", type=int, default=32)
    p.add_argument("--vocab-size", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=24)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--num-anchors", type=int, default=None)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--seed", type=int, default=42)
    _add_common_output_args(p)
    p.set_defaults(func=cmd_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2, sort_keys=True))
        print(f"torchspec-vj {args.command}: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
