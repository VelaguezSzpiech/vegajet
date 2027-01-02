"""Tests for playbook.py (#6), climb_init.py (#5), and cross-module audit fixes."""
from __future__ import annotations

import importlib
import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

OPS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(OPS_DIR))

import climb_init  # noqa: E402
import playbook  # noqa: E402

CLIMB_PY = Path(__import__('os').path.expandvars("$HOME/.agents/skills/hillclimb/scripts/climb.py"))


def _write_fake_runner(path: Path, exit_code: int = 0) -> Path:
    path.write_text(
        f"""#!/usr/bin/env python3
import json, sys
if {exit_code} != 0:
    sys.exit({exit_code})
plan = json.loads(sys.stdin.read())
for idx, arm in enumerate(plan["arms"]):
    for c in plan["cases"]:
        print(json.dumps({{
            "arm": arm,
            "arm_index": idx,
            "case_id": c["case_id"],
            "regime": c["regime"],
            "N": c["concurrency"],
            "M": 1,
            "exact": True,
            "tokens_out": 200,
            "ttft_ms": 10.0,
            "decode_tok_s": 100.0,
            "wall_s": 2.0,
            "thermal_pause_s": 0.0,
        }}))
""",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_playbook_pending_mark_and_real_modules(tmp_path: Path):
    reg = tmp_path / "playbooks.json"
    shutil.copy2(OPS_DIR / "playbooks.json", reg)

    pending_hy41 = playbook.pending_for_engine("hy41", "all", reg)
    assert len(pending_hy41) >= 6
    gains = [w["expected_gain_ms"] for w in pending_hy41]
    assert gains == sorted(gains, reverse=True)

    # Every vegajet_spine.* module referenced in playbooks.json must actually exist
    spine_root = Path("/srv/dev/projects/vegajet-spine")
    if spine_root.is_dir():
        sys.path.insert(0, str(spine_root))
        data = playbook.load_registry(reg)
        for w in data["wins"]:
            mod = w["module"]
            if mod.startswith("vegajet_spine."):
                importlib.import_module(mod)

    pending_nano_ids = {w["id"] for w in playbook.pending_for_engine("nano", "all", reg)}
    assert "int8_bar0_allreduce" not in pending_nano_ids

    rc = playbook.main(["--registry", str(reg), "mark", "hy41", "int8_bar0_allreduce", "--status", "done", "--note", "verified"])
    assert rc == 0
    pending_after = {w["id"] for w in playbook.pending_for_engine("hy41", "all", reg)}
    assert "int8_bar0_allreduce" not in pending_after


def test_playbook_mri_diff_validation_and_floor_preservation(tmp_path: Path):
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    # Floor present in before, omitted in after -> must preserve before's floor!
    before.write_text(json.dumps({"buckets": {"A": {"ms": 5.0, "floor_ms": 4.8}}}))
    after.write_text(json.dumps({"buckets": {"A": {"ms": 4.9}}}))
    rep = playbook.compute_mri_diff(before, after)
    assert rep["top_target"]["floor_ms"] == pytest.approx(4.8, abs=1e-4)
    assert rep["top_target"]["gap_ms"] == pytest.approx(0.1, abs=1e-4)

    # Non-finite, empty buckets, missing timing column must fail closed
    bad_empty = tmp_path / "empty.json"
    bad_empty.write_text('{"buckets": {}}')
    with pytest.raises(ValueError):
        playbook.compute_mri_diff(bad_empty, after)

    bad_inf = tmp_path / "inf.json"
    bad_inf.write_text('{"buckets": {"A": {"ms": "Infinity"}}}')
    with pytest.raises(ValueError):
        playbook.compute_mri_diff(bad_inf, after)

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("bucket,value\ndense,8\n")
    with pytest.raises(ValueError):
        playbook.compute_mri_diff(bad_csv, after)


def test_climb_init_fail_closed_real_runner_spaces_and_injection(tmp_path: Path):
    # 1. Fail-closed without runner (does NOT fabricate _state.json; score.sh exits 75)
    flow_no_runner = tmp_path / "my flow with spaces"
    prof = climb_init.load_profile("hy41", None)
    climb_init.init_flow(prof, flow_no_runner, regime="single")
    assert not (flow_no_runner / "_state.json").exists()
    r_score = subprocess.run([str(flow_no_runner / "score.sh"), "HY41_BASE=1"], capture_output=True, text=True)
    assert r_score.returncode == 75

    # 2. Real runner initializes climb.py cleanly (including duplicate [base, base] arms & spaces in path!)
    runner = _write_fake_runner(tmp_path / "fake_runner.py")
    climb_init.init_flow(prof, flow_no_runner, regime="single", force=True, runner=str(runner))
    assert (flow_no_runner / "_state.json").is_file()

    # 3. Shell injection resistance in repo_dir + YAML # inside quotes
    marker = tmp_path / "pwned"
    inj_dir = tmp_path / "dir_$(touch pwned)#1"
    inj_dir.mkdir()
    yml = tmp_path / "custom.yaml"
    yml.write_text(
        f'engine: mymodel\n'
        f'name: My Custom Model\n'
        f'repo_dir: "{inj_dir}" # trailing comment\n'
        f'base_spec: MY_BASE=1\n'
        f'direction: higher\n'
        f'reps: 2\n'
    )
    prof2 = climb_init.load_profile(None, str(yml))
    assert prof2["repo_dir"] == str(inj_dir)
    flow2 = tmp_path / "mymodel-single"
    climb_init.init_flow(prof2, flow2, regime="single", runner=str(runner))
    env = {"PATH": "/usr/bin:/bin", "VJ_SKIP_HEAT_CHECK": "1"}
    r_chk = subprocess.run([str(flow2 / "check.sh"), "MY_BASE=1"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r_chk.returncode == 0
    assert not marker.exists()


def test_real_climb_tempfail_requeues_in_factory(tmp_path: Path):
    """End-to-end regression for P0-1/P0-4: climb.py exit 75 requeues in real factory.py."""
    flow = tmp_path / "flow"
    runner_ok = _write_fake_runner(tmp_path / "ok_runner.py", exit_code=0)
    runner_busy = _write_fake_runner(tmp_path / "busy_runner.py", exit_code=75)
    prof = climb_init.load_profile("hy41", None)
    climb_init.init_flow(prof, flow, regime="single", runner=str(runner_ok))

    env = dict(**{"PATH": "/usr/bin:/bin", "VJ_SKIP_HEAT_CHECK": "1"})
    r_enq = subprocess.run(
        [sys.executable, str(OPS_DIR / "factory.py"), "enqueue", str(flow), "HY41_CAND=1", "--why", "test"],
        capture_output=True, text=True,
    )
    assert r_enq.returncode == 0

    # Drain while runner returns 75 -> climb.py must exit 75 and factory must requeue HY41_CAND=1!
    env_busy = dict(**env, VJ_SCORE_RUNNER=str(runner_busy))
    r_drain = subprocess.run(
        [sys.executable, str(OPS_DIR / "factory.py"), "drain", str(flow), "--climb-bin", str(CLIMB_PY)],
        capture_output=True, text=True, env=env_busy,
    )
    assert r_drain.returncode == 75
    assert "requeued_tempfail" in r_drain.stdout
    q = json.loads(subprocess.check_output(
        [sys.executable, str(OPS_DIR / "factory.py"), "list", str(flow), "--json"], text=True
    ))
    assert [i["spec"] for i in q] == ["HY41_CAND=1"]


def test_sweep_real_factory_and_dispatch_gate_interop(tmp_path: Path):
    """End-to-end regression for P0-2, P1-3, P1-6, P1-7."""
    screen = tmp_path / "screen.py"
    screen.write_text(
        """#!/usr/bin/env python3
import json, sys
print("diagnostic: loading model...")  # P1-3: leading non-JSON line
for s in sys.argv[1:]:
    val = 10.0 if "K=2" in s else 20.0
    print(json.dumps({"cases": {"gemv_4096:1": val}, "exact": True}))
""",
        encoding="utf-8",
    )
    screen.chmod(screen.stat().st_mode | stat.S_IXUSR)

    flow = tmp_path / "flow"
    disp_json = tmp_path / "disp.json"
    disp_hpp = tmp_path / "disp.hpp"
    # Run twice with real factory.py to also verify duplicate winner doesn't abort (P1-6)
    for _ in range(2):
        r = subprocess.run(
            [
                sys.executable, str(OPS_DIR / "sweep.py"),
                "--param", "K=1,2",
                "--screen", str(screen),
                "--enqueue-flow", str(flow),
                "--factory-bin", str(OPS_DIR / "factory.py"),
                "--emit-dispatch", str(disp_json),
            ],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr

    # Native queue (without --factory-bin) must also be readable by real factory.py status
    flow_native = tmp_path / "flow_native"
    r2 = subprocess.run(
        [
            sys.executable, str(OPS_DIR / "sweep.py"),
            "--param", "K=1,2",
            "--screen", str(screen),
            "--enqueue-flow", str(flow_native),
        ],
        capture_output=True, text=True,
    )
    assert r2.returncode == 0, r2.stderr
    r_st = subprocess.run(
        [sys.executable, str(OPS_DIR / "factory.py"), "status", str(flow_native)],
        capture_output=True, text=True,
    )
    assert r_st.returncode == 0, r_st.stderr

    # dispatch_gate.py must build a non-empty C++ header from sweep's --emit-dispatch JSON
    r_dg = subprocess.run(
        [sys.executable, str(OPS_DIR / "dispatch_gate.py"), "--measurements", str(disp_json), "--header-out", str(disp_hpp)],
        capture_output=True, text=True,
    )
    assert r_dg.returncode == 0, r_dg.stderr
    assert "K=2" in disp_hpp.read_text()
