"""CPU tests for the TorchSpec-VegaJet CLI, A/B gate, and autonomous loop.

All tests are CPU-only and never touch GPU hardware, gpuq leases, or live
engine workspaces.  Temporary artifacts are written under pytest's ``tmp_path``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from torchspec.vegajet.cli import main as cli_main
from torchspec.vegajet.eval_ab import (
    ABReport,
    EvalResult,
    evaluate_offline_checkpoint,
    run_paired_ab_offline,
)
from torchspec.vegajet.loop import (
    DraftTuningLoop,
    capture_dumps_to_dataset,
    create_initial_checkpoint,
    create_synthetic_dataset,
    generate_english_corpus,
    synthetic_draft_config,
)


# ---------------------------------------------------------------------------
# (a) fleet & preflight
# ---------------------------------------------------------------------------


def test_cli_fleet_json(capsys):
    rc = cli_main(["fleet", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    engine_ids = {e["engine_id"] for e in out["engines"]}
    assert {"hy41", "ds41", "qwen4", "nano"}.issubset(engine_ids)
    by_id = {e["engine_id"]: e for e in out["engines"]}
    assert by_id["hy41"]["algorithm"] == "dfly21"
    assert by_id["ds41"]["repack_format"] == "ds41_dspark_overlay"
    assert by_id["nano"]["read_only_workspace"] is True
    preset_names = {p["name"] for p in out["presets"]}
    assert "hy41_dfly21_english" in preset_names
    assert "ds41_dspark_q2_english" in preset_names
    for preset in out["presets"]:
        assert preset["expert_lr_multiplier"] < 20.0
        assert preset["num_anchors"] == 512


def test_cli_preflight_hy41_json_exit_zero(capsys):
    rc = cli_main(["preflight", "--engine", "hy41", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["engine_id"] == "hy41"
    assert out["failed"] == []
    check_names = {c["name"] for c in out["checks"]}
    assert {"engine_descriptor", "qat_scheme", "expert_lr_multiplier", "vram_budget"}.issubset(
        check_names
    )
    assert not any(
        c["name"] == "expert_lr_multiplier" and c["detail"]["value"] >= 20.0
        for c in out["checks"]
    )


def test_cli_preflight_rejects_dangerous_expert_lr(capsys):
    rc = cli_main(
        ["preflight", "--engine", "ds41", "--expert-lr-multiplier", "20", "--json"]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert "expert_lr_multiplier" in out["failed"]


# ---------------------------------------------------------------------------
# (b) CPU smoke: 4 steps dspark + fp8_e4m3_e8m0 QAT, decreasing loss, zero NaNs
# ---------------------------------------------------------------------------


def test_cli_smoke_cpu_dspark_qat(tmp_path, capsys):
    out_dir = tmp_path / "smoke"
    rc = cli_main(
        [
            "smoke",
            "--device",
            "cpu",
            "--max-steps",
            "4",
            "--algorithm",
            "dspark",
            "--qat",
            "fp8_e4m3_e8m0",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["passed"] is True
    assert result["steps_completed"] == 4
    assert result["nan_count"] == 0
    assert result["qat_scheme"] == "fp8_e4m3_e8m0"
    assert result["qat_summary"]["linear_wrapped"] > 0
    assert len(result["losses"]) == 4
    assert all(x == x and abs(x) != float("inf") for x in result["losses"])
    assert result["losses"][-1] < result["losses"][0]
    assert result["final_loss"] < result["initial_loss"]
    assert result["checks"]["loss_decreased"] is True
    ckpt = Path(result["checkpoint_dir"])
    assert (ckpt / "model.safetensors").is_file()
    assert (ckpt / "config.json").is_file()
    assert (ckpt / "train_config.json").is_file()
    train_cfg = json.loads((ckpt / "train_config.json").read_text())
    assert train_cfg["qat_scheme"] == "fp8_e4m3_e8m0"
    assert train_cfg["algorithm"] == "dspark"
    assert train_cfg["device"] == "cpu"


def test_console_script_entrypoint_help():
    proc = subprocess.run(
        [sys.executable, "-m", "torchspec.vegajet.cli", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    for cmd in ("fleet", "preflight", "capture", "train", "repack", "eval", "loop", "bundle", "smoke"):
        assert cmd in proc.stdout


# ---------------------------------------------------------------------------
# (c) paired offline A/B gate
# ---------------------------------------------------------------------------


def test_run_paired_ab_offline_valid_report(tmp_path):
    dataset_dir = create_synthetic_dataset(
        tmp_path / "ds",
        algorithm="dspark",
        num_train=2,
        num_eval=2,
        seq_len=16,
        hidden_size=32,
        vocab_size=128,
        num_target_layers=2,
        aux_layer_ids=[1, 2],
        block_size=4,
    )
    cfg_dict = synthetic_draft_config(
        "dspark",
        hidden_size=32,
        intermediate_size=64,
        vocab_size=128,
        num_target_layers=2,
        target_layer_ids=[1, 2],
        block_size=4,
        markov_rank=32,
    )
    base_ckpt = create_initial_checkpoint(
        "dspark",
        cfg_dict,
        tmp_path / "base",
        block_size=4,
        num_anchors=8,
        dataset_dir=dataset_dir,
        qat_scheme="fp8_e4m3_e8m0",
        device="cpu",
        dtype="float32",
    )
    cand_ckpt = create_initial_checkpoint(
        "dspark",
        cfg_dict,
        tmp_path / "cand",
        block_size=4,
        num_anchors=8,
        dataset_dir=dataset_dir,
        qat_scheme="fp8_e4m3_e8m0",
        device="cpu",
        dtype="float32",
    )

    report = run_paired_ab_offline(
        "dspark",
        base_ckpt,
        cand_ckpt,
        dataset_dir,
        min_gain=0.05,
        max_base_drift=0.03,
        block_size=4,
        num_anchors=8,
        split="eval",
        device="cpu",
        dtype="float32",
        max_samples=10,
    )
    assert isinstance(report, ABReport)
    for arm in (report.base_before, report.cand, report.base_after):
        assert isinstance(arm, EvalResult)
        assert arm.n_samples == 2
        assert arm.mean_accept_len >= 1.0
        assert len(arm.per_slot_accept) == 4
        assert arm.tokens_per_sec is not None and arm.tokens_per_sec > 0
        assert arm.domain_breakdown
    assert report.base_before.arm == "base_before"
    assert report.cand.arm == "cand"
    assert report.base_after.arm == "base_after"
    # Same seeded checkpoint evaluated base -> cand -> base must be deterministic.
    assert report.base_before.mean_accept_len == pytest.approx(report.base_after.mean_accept_len)
    assert report.drift_base_abs == pytest.approx(0.0)
    assert report.token_diffs == 0
    assert report.verdict == "REJECT"  # identical checkpoints cannot gain
    assert report.passed is False
    assert report.reasons
    serialized = json.dumps(report.to_dict())
    assert '"verdict": "REJECT"' in serialized

    # Direct checkpoint evaluation is also deterministic.
    ev1 = evaluate_offline_checkpoint(
        "dspark",
        base_ckpt,
        dataset_dir,
        block_size=4,
        num_anchors=8,
        split="eval",
        device="cpu",
        dtype="float32",
        max_samples=10,
    )
    ev2 = evaluate_offline_checkpoint(
        "dspark",
        base_ckpt,
        dataset_dir,
        block_size=4,
        num_anchors=8,
        split="eval",
        device="cpu",
        dtype="float32",
        max_samples=10,
    )
    assert ev1.mean_accept_len == pytest.approx(ev2.mean_accept_len)
    assert ev1.per_slot_accept == pytest.approx(ev2.per_slot_accept)
    assert ev1.mean_acc == pytest.approx(ev2.mean_acc)


# ---------------------------------------------------------------------------
# (d) autonomous loop: read-only refusal + isolated CPU synthetic dry-run
# ---------------------------------------------------------------------------


def test_loop_refuses_mutating_readonly_nano(tmp_path):
    with pytest.raises(PermissionError):
        DraftTuningLoop(engine="nano", output_root=tmp_path / "nano-out", dry_run=True)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torchspec.vegajet.cli",
            "loop",
            "--engine",
            "nano",
            "--dry-run",
            "--out",
            str(tmp_path / "nano-cli-out"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert "read_only_workspace" in proc.stderr or "read-only" in proc.stderr
    assert not (tmp_path / "nano-cli-out" / "DRAFT-TRIALS.tsv").exists()


def test_loop_dry_run_synthetic_cpu_writes_ledger(tmp_path):
    out_root = tmp_path / "loop-out"
    loop = DraftTuningLoop(
        engine="ds41",
        output_root=out_root,
        max_steps=2,
        max_candidates=1,
        dry_run=True,
        device="cpu",
        run_id="unit-ds41-dry",
        max_samples_eval=10,
    )
    report = loop.run()

    assert report["engine_id"] == "ds41"
    assert report["run_id"] == "unit-ds41-dry"
    assert report["dry_run"] is True
    assert report["verdict"] in ("PROMOTE", "REJECT")
    assert report["stages"]["stage1_capture"]["synthetic"] is True
    assert report["stages"]["stage1_capture"]["train_samples"] == 4
    assert report["stages"]["stage1_capture"]["eval_samples"] == 3
    assert report["stages"]["stage2_preflight"]["ok"] is True
    assert report["stages"]["stage3_candidates"]["chosen"] == "winning_preset"
    cand = report["stages"]["stage3_candidates"]["candidates"][0]
    assert cand["status"] == "ok"
    assert cand["steps_completed"] == 2
    assert cand["loss_decreased"] is True
    assert report["stages"]["stage4_repack"]["status"] == "skipped_dry_run"
    ab = report["stages"]["stage5_ab_gate"]
    assert ab["token_diffs"] == 0
    assert ab["drift_base_abs"] <= 0.03
    assert report["stages"]["stage6_promotion"]["live_weights_mutated"] is False

    run_report_path = out_root / "runs" / "unit-ds41-dry" / "REPORT.json"
    assert run_report_path.is_file()
    saved = json.loads(run_report_path.read_text())
    assert saved["run_id"] == "unit-ds41-dry"
    assert saved["verdict"] == report["verdict"]

    tsv = out_root / "DRAFT-TRIALS.tsv"
    assert tsv.is_file()
    lines = tsv.read_text().strip().splitlines()
    assert len(lines) == 2
    header = lines[0].split("\t")
    row = lines[1].split("\t")
    assert len(header) == len(row)
    fields = dict(zip(header, row))
    assert fields["run_id"] == "unit-ds41-dry"
    assert fields["engine"] == "ds41"
    assert fields["algorithm"] == "dspark"
    assert fields["preset"] == "ds41_dspark_english"
    assert fields["verdict"] == report["verdict"]
    assert fields["dry_run"] == "True"
    assert fields["repack_format"] == "ds41_dspark_overlay"
    assert int(fields["token_diffs"]) == 0

    if report["passed"]:
        promoted = out_root / "promoted" / "ds41"
        assert (promoted / "manifest.json").is_file()
        manifest = json.loads((promoted / "manifest.json").read_text())
        assert manifest["engine_id"] == "ds41"
        assert manifest["files"]
        for rel, digest in manifest["files"].items():
            assert len(digest) == 64
            assert (promoted / rel).is_file()
        assert manifest["launch_command"]
        assert (promoted / "LAUNCH.txt").is_file()


def test_loop_readonly_nano_isolated_experiment_runs(tmp_path):
    out_root = tmp_path / "nano-isolated"
    loop = DraftTuningLoop(
        engine="nano",
        output_root=out_root,
        max_steps=1,
        max_candidates=1,
        dry_run=True,
        allow_readonly_experiment=True,
        device="cpu",
        run_id="unit-nano-isolated",
        max_samples_eval=5,
    )
    report = loop.run()
    assert report["isolated_experiment"] is True
    assert report["stages"]["stage6_promotion"]["live_weights_mutated"] is False
    assert (out_root / "DRAFT-TRIALS.tsv").is_file()
    if report["promoted_artifact"]:
        manifest = json.loads(
            (Path(report["promoted_artifact"]) / "manifest.json").read_text()
        )
        assert manifest["isolated_experiment_only"] is True
        launch_txt = (Path(report["promoted_artifact"]) / "LAUNCH.txt").read_text()
        assert "ISOLATED EXPERIMENT ONLY" in launch_txt


# ---------------------------------------------------------------------------
# capture / corpus / bundle helpers
# ---------------------------------------------------------------------------


def test_capture_dumps_and_english_corpus(tmp_path):
    corpus = generate_english_corpus(tmp_path / "english.jsonl", num_samples=12, seed=7)
    rows = [json.loads(line) for line in corpus.read_text().splitlines() if line.strip()]
    assert len(rows) == 12
    assert all(r["language"] == "en" for r in rows)
    assert {r["domain"] for r in rows} == {"coding", "tool", "reasoning", "prose"}

    # Build one synthetic NPZ dump matching ds41-dump-hidden/1 layout.
    import numpy as np

    n, d = 8, 16
    np.savez(
        tmp_path / "dump0.npz",
        tokens=np.arange(n, dtype=np.int32),
        h_layer_1=np.ones((n, d), dtype=np.float32) * 0.5,
        h_layer_2=np.ones((n, d), dtype=np.float32) * 1.5,
        h_last=np.ones((n, d), dtype=np.float32) * 2.5,
    )
    out = capture_dumps_to_dataset(
        tmp_path / "captured",
        npz_files=[tmp_path / "dump0.npz"],
        aux_layer_ids=[1, 2],
        overwrite=True,
    )
    assert out["added"] == 1
    assert out["train_samples"] == 1
    assert out["aux_layer_ids"] == [1, 2]
    assert (tmp_path / "captured" / "dataset.json").is_file()


def test_bundle_export_import_roundtrip(tmp_path, capsys):
    ds = create_synthetic_dataset(
        tmp_path / "bundle-ds",
        algorithm="dspark",
        num_train=1,
        num_eval=1,
        seq_len=8,
        hidden_size=16,
        vocab_size=64,
        num_target_layers=1,
        aux_layer_ids=[1],
        block_size=4,
    )
    cfg = tmp_path / "train_config.json"
    cfg.write_text(json.dumps({"algorithm": "dspark", "learning_rate": 1e-4}))
    bundle = tmp_path / "burst.tar.gz"
    rc = cli_main(
        [
            "bundle",
            "--export",
            "--data",
            str(ds),
            "--config",
            str(cfg),
            "--out",
            str(bundle),
            "--json",
        ]
    )
    assert rc == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported["exported"] is True
    assert bundle.is_file() and bundle.stat().st_size > 0

    rc = cli_main(["bundle", "--import", str(bundle), "--out", str(tmp_path / "unpacked"), "--json"])
    assert rc == 0
    imported = json.loads(capsys.readouterr().out)
    assert imported["imported"] is True
    assert imported["checksum_verified"] is True
    assert Path(imported["data"]).is_dir()
    assert Path(imported["config"]).is_file()


def test_train_cli_synthetic_cpu_json(tmp_path, capsys):
    out = tmp_path / "train-out"
    rc = cli_main(
        [
            "train",
            "--synthetic",
            "--algorithm",
            "dspark",
            "--qat",
            "fp8_e4m3_e8m0",
            "--max-steps",
            "2",
            "--lr",
            "1e-3",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--out",
            str(out),
            "--json",
        ]
    )
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["steps_completed"] == 2
    assert result["loss_decreased"] is True
    assert result["qat"]["scheme"] == "fp8_e4m3_e8m0"
    assert (Path(result["checkpoint_dir"]) / "model.safetensors").is_file()
