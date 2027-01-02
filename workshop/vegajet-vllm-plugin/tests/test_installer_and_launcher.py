# SPDX-License-Identifier: AGPL-3.0-only
"""Acceptance #1 fail-safe negative controls for installer, preflight, and launcher."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREFLIGHT = ROOT / "scripts" / "preflight.py"
INSTALL_SH = ROOT / "install.sh"
SERVE_SH = ROOT / "serve-vegajet-vllm.sh"


def test_missing_shard_fails_safely(tmp_path: Path) -> None:
    empty_model_dir = tmp_path / "empty_model"
    empty_model_dir.mkdir()
    r = subprocess.run(
        [sys.executable, str(PREFLIGHT), "--model-dir", str(empty_model_dir), "--json"],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    data = json.loads(r.stdout)
    assert data["model_shards"]["ok"] is False


def test_bad_asset_digest_fails_safely(tmp_path: Path) -> None:
    bad_assets = tmp_path / "assets"
    bad_assets.mkdir()
    (bad_assets / "fake.whl").write_bytes(b"corrupted")
    manifest = tmp_path / "Assets.sha256"
    manifest.write_text("0" * 64 + "  fake.whl\n")
    r = subprocess.run(
        [
            sys.executable,
            str(PREFLIGHT),
            "--assets-dir",
            str(bad_assets),
            "--manifest",
            str(manifest),
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0
    data = json.loads(r.stdout)
    assert data["assets"]["ok"] is False
    assert any("digest mismatch" in m for m in data["assets"]["issues"])


def test_incompatible_rocm_abi_fails_safely(tmp_path: Path) -> None:
    fake_rocm = tmp_path / "rocm-bad"
    (fake_rocm / "lib").mkdir(parents=True)
    r = subprocess.run(
        [
            sys.executable,
            str(PREFLIGHT),
            "--rocm-dir",
            str(fake_rocm),
            "--require-gpu-ready",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 2
    data = json.loads(r.stdout)
    assert data["rocm102_abi"]["ok"] is False


def test_unavailable_port_detected_safely() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy_port = s.getsockname()[1]
        r = subprocess.run(
            [
                sys.executable,
                str(PREFLIGHT),
                "--host",
                "127.0.0.1",
                "--port",
                str(busy_port),
                "--require-gpu-ready",
                "--json",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 2
        data = json.loads(r.stdout)
        assert data["port_free"]["ok"] is False


def test_launcher_refuses_start_without_gpu_clearance(tmp_path: Path) -> None:
    hold_ckpt = tmp_path / "hold.json"
    hold_ckpt.write_text(json.dumps({"gpu_clearance": {"status": "HOLD", "reason": "test hold"}}))
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "VEGAJET_CHECKPOINT": str(hold_ckpt),
    }
    r = subprocess.run([str(SERVE_SH), "start"], env=env, capture_output=True, text=True)
    assert r.returncode != 0
