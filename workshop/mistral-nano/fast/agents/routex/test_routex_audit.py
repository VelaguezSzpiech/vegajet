#!/usr/bin/env python3
"""Supplemental offline CPU-only audit tests for legacy_regression_driver.py.

- Strictly offline: VJ_ALLOW_GPU=0, zero real TCP/UDP sockets, zero servers, zero gpuq.
- Patches socket.socket globally in-process and wraps subprocess clients with an
  in-memory HTTPConnection mock (enforcing 127.0.0.1:8137 and raising on any real socket).
- Writes temporary files ONLY under /srv/dev-bulk/builds/m5n/fast/agents/routex/tmp.
- Never modifies release, integration, batchreal, or real HOME/.local/state files.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import unittest

HERE = Path(__file__).resolve().parent
TMP_ROOT = HERE / "tmp"
DRIVER = Path("/srv/dev-bulk/builds/m5n/fast/agents/batchreal/legacy_regression_driver.py")
UNCHANGED = Path("/srv/dev-bulk/builds/m5n/release/src/tools/m5n/nano_delegate.py")
STAGED = Path("/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano_delegate.py")
BIN_DELEGATE = Path("$HOME/.local/bin/nano-delegate")
BIN_SWARM = Path("$HOME/.local/bin/nano-swarm")
BIN_SWARM_TURBO = Path("$HOME/.local/bin/nano-swarm-turbo")
PATCH_FILE = HERE / "suggested_legacy_driver.patch"

sys.path.insert(0, str(DRIVER.parent))
import legacy_regression_driver as lrd  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


WRAPPER_TEMPLATE = r'''#!/usr/bin/env python3
"""Offline zero-socket mock wrapper around real nano_delegate.py."""
import http.client
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import sys

TARGET_SCRIPT = {target!r}
SERVER_PROFILE = {profile!r}
MODE = {mode!r}
LOG_PATH = {log_path!r}


class _NoSocket:
    def __init__(self, *args, **kwargs):
        raise AssertionError("Real socket creation is forbidden in offline audit")


socket.socket = _NoSocket
socket.create_connection = _NoSocket


def _record(entry):
    import fcntl
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(entry) + "\n")
        f.flush()


class _FakeResponse:
    def __init__(self, status, body_dict):
        self.status = status
        self.reason = "OK" if status == 200 else "Error"
        self._raw = json.dumps(body_dict).encode("utf-8")

    def read(self, limit=-1):
        return self._raw if limit < 0 else self._raw[:limit]


class _FakeHTTPConnection:
    def __init__(self, host, port, timeout=None):
        if host != "127.0.0.1" or port != 8137:
            raise AssertionError(f"Unexpected target {{host}}:{{port}}")
        self._response = None

    def request(self, method, path, body=None, headers=None):
        payload = json.loads(body.decode("utf-8")) if body else None
        _record({{
            "method": method,
            "path": path,
            "nano_profile": payload.get("nano_profile") if isinstance(payload, dict) else None,
            "messages_len": len(payload.get("messages", [])) if isinstance(payload, dict) else 0,
            "max_completion_tokens": payload.get("max_completion_tokens") if isinstance(payload, dict) else None,
        }})
        if method == "GET" and path == "/v1/models":
            self._response = _FakeResponse(200, {{
                "object": "list",
                "data": [{{
                    "id": "mistral-5-nano",
                    "object": "model",
                    "context_length": 250880,
                    "lanes": 10,
                    "independent": True,
                    "profile": SERVER_PROFILE,
                }}],
            }})
            return
        if method == "POST" and path == "/v1/chat/completions":
            if payload.get("nano_profile") != SERVER_PROFILE:
                self._response = _FakeResponse(400, {{"error": {{"message": "ValueError: profile mismatch"}}}})
                return
            msgs = payload["messages"]
            user_texts = [m["content"] for m in msgs if m["role"] == "user"]
            last = user_texts[-1]
            stored = None
            for ut in user_texts[:-1]:
                m = re.search(
                    r"CODE=([A-Z0-9-]+), CODENAME=([a-z0-9-]+), NUMBER=(\d+), CITY=([A-Za-z]+)",
                    ut,
                )
                if m:
                    stored = m.groups()
                    break

            # Special mode: Turn 1 lane 1 hits thinking cap and completes on FINISH retry
            if MODE == "thinking_cap_turn1":
                if "Store this private record for lane 1 " in last:
                    # First attempt (no FINISH user prompt yet)
                    pt = sum(len(m["content"]) for m in msgs) // 3 + 20
                    self._response = _FakeResponse(200, {{
                        "id": "mock-cap-1",
                        "model": "mistral-5-nano",
                        "object": "chat.completion",
                        "choices": [{{
                            "index": 0,
                            "message": {{"role": "assistant", "content": "", "token_ids": [101] * 4096}},
                            "finish_reason": "length",
                        }}],
                        "usage": {{"prompt_tokens": pt, "completion_tokens": 4096, "total_tokens": pt + 4096}},
                        "timings": {{"prefill_ms": 1.0, "decode_ms": 2.0, "drafted": 1, "accepted": 1}},
                    }})
                    return
                if last == "Stop reasoning. Using what you worked out above, write the final answer now.":
                    first_user = user_texts[0]
                    m = re.search(r"CODE=([A-Z0-9-]+), CODENAME=([a-z0-9-]+)", first_user)
                    text = f"STORED {{m.group(1)}} {{m.group(2)}}"
                    pt = sum(len(m["content"]) for m in msgs) // 3 + 4120
                    self._response = _FakeResponse(200, {{
                        "id": "mock-cap-2",
                        "model": "mistral-5-nano",
                        "object": "chat.completion",
                        "choices": [{{
                            "index": 0,
                            "message": {{"role": "assistant", "content": text, "token_ids": [1, 2, 3]}},
                            "finish_reason": "stop",
                        }}],
                        "usage": {{"prompt_tokens": pt, "completion_tokens": 8, "total_tokens": pt + 8}},
                        "timings": {{"prefill_ms": 1.0, "decode_ms": 2.0, "drafted": 1, "accepted": 1}},
                    }})
                    return

            if "Store this private record" in last:
                m = re.search(
                    r"CODE=([A-Z0-9-]+), CODENAME=([a-z0-9-]+), NUMBER=(\d+), CITY=([A-Za-z]+)",
                    last,
                )
                code, codename, _, _ = m.groups()
                text = "ACKNOWLEDGED" if MODE == "omit_turn1_confirm" else f"STORED {{code}} {{codename}}"
            elif "recall your assigned private record verbatim" in last:
                code, codename, number, city = stored
                text = f"CODE={{code}} CODENAME={{codename}} NUMBER={{number}} CITY={{city}}"
            elif "NO-PRIOR-RECORD" in last:
                text = "NO-PRIOR-RECORD"
            elif "SIBLING-10-OK" in last:
                text = "SIBLING-10-OK"
            else:
                text = f"RAW-ECHO:{{last}}"

            pt = sum(len(m["content"]) for m in msgs) // 3 + 12
            ct = max(1, len(text) // 3 + 4)
            self._response = _FakeResponse(200, {{
                "id": "mock-1",
                "model": "mistral-5-nano",
                "object": "chat.completion",
                "choices": [{{
                    "index": 0,
                    "message": {{"role": "assistant", "content": text, "token_ids": [1, 2, 3]}},
                    "finish_reason": "stop",
                }}],
                "usage": {{"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}},
                "timings": {{"prefill_ms": 1.0, "decode_ms": 2.0, "drafted": 3, "accepted": 2}},
            }})
            return

        self._response = _FakeResponse(404, {{"error": {{"message": "unknown path"}}}})

    def getresponse(self):
        return self._response

    def close(self):
        pass


http.client.HTTPConnection = _FakeHTTPConnection

spec = importlib.util.spec_from_file_location("nano_delegate_under_test", TARGET_SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(mod.main())
'''


def _make_wrapper(directory: Path, name: str, target: Path, profile: str, mode: str, log_path: Path) -> Path:
    wrapper = directory / f"wrap_{name}.py"
    wrapper.write_text(
        WRAPPER_TEMPLATE.format(
            target=str(target),
            profile=profile,
            mode=mode,
            log_path=str(log_path),
        ),
        encoding="utf-8",
    )
    wrapper.chmod(0o700)
    return wrapper


def _run_driver(driver_path: Path, args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["VJ_ALLOW_GPU"] = "0"
    env.pop("NANO_LEASE_END_MS", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-B", "-u", str(driver_path), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


class TestRoutexAudit(unittest.TestCase):
    def setUp(self):
        self.base = TMP_ROOT / f"audit-{os.getpid()}-{time.monotonic_ns()}"
        self.base.mkdir(mode=0o700, parents=True)
        self.wraps = self.base / "wraps"
        self.wraps.mkdir(mode=0o700)
        self.work = self.base / "work"
        self.work.mkdir(mode=0o700)
        self.req_log = self.base / "reqs.jsonl"

    def tearDown(self):
        shutil.rmtree(self.base, ignore_errors=True)

    def test_installed_links_and_zero_gpuq_in_clients(self):
        # Installed nano-delegate resolves to unchanged R/src/tools/m5n/nano_delegate.py
        self.assertEqual(BIN_DELEGATE.resolve(), UNCHANGED.resolve())
        self.assertEqual(_sha256(BIN_DELEGATE), _sha256(UNCHANGED))
        self.assertNotEqual(_sha256(UNCHANGED), _sha256(STAGED))

        # Installed nano-swarm and nano-swarm-turbo resolve to R/src/tools/m5n/nano-swarm
        # and do NOT export NANO_LEASE_END_MS.
        self.assertEqual(BIN_SWARM.resolve(), BIN_SWARM_TURBO.resolve())
        swarm_text = BIN_SWARM.read_text(encoding="utf-8")
        self.assertNotIn("NANO_LEASE_END_MS", swarm_text)
        self.assertIn("--profile \"$3\"", swarm_text)

        # Neither old nor new nano_delegate.py imports subprocess or invokes gpuq
        for script in (UNCHANGED, STAGED):
            src = script.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(script))
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
            self.assertNotIn("subprocess", imported)
            self.assertNotIn("os.system", src)
            self.assertNotIn("/usr/local/bin/gpuq", src)

        # make_isolated_env strips proxies, python overrides, and NANO_LEASE_END_MS
        old_env = os.environ.copy()
        try:
            os.environ["HTTP_PROXY"] = "http://127.0.0.1:9"
            os.environ["PYTHONPATH"] = "/tmp/evil"
            os.environ["NANO_LEASE_END_MS"] = "12345"
            isolated = lrd.make_isolated_env(self.base / "h", self.base / "t")
            for k in lrd.PROXY_AND_PYTHON_ENV:
                self.assertNotIn(k, isolated)
            self.assertNotIn("NANO_LEASE_END_MS", isolated)
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_routing_proxy_stripped_and_plain_raw_outputs_parity(self):
        for profile in ("q8", "turbo"):
            self.req_log.unlink(missing_ok=True)
            u_wrap = _make_wrapper(self.wraps, f"u_{profile}", UNCHANGED, profile, "normal", self.req_log)
            s_wrap = _make_wrapper(self.wraps, f"s_{profile}", STAGED, profile, "normal", self.req_log)
            flags = ["--turbo"] if profile == "turbo" else []
            dirs = {
                "u": lrd.ensure_client_dirs(self.base / f"c_u_{profile}"),
                "s": lrd.ensure_client_dirs(self.base / f"c_s_{profile}"),
            }
            proxy_env = {
                "HTTP_PROXY": "http://127.0.0.1:9",
                "HTTPS_PROXY": "http://127.0.0.1:9",
                "ALL_PROXY": "socks5://127.0.0.1:9",
            }
            # 10-lane batch routing + exact raw JSON output parity
            payload = json.dumps({"tasks": [{"lane": i, "prompt": f"hello-{i}"} for i in range(1, 11)]})
            ru = lrd.invoke_client(
                u_wrap, ["--batch", *flags],
                home_dir=dirs["u"]["home"], cwd_dir=dirs["u"]["cwd"], tmp_dir=dirs["u"]["tmp"],
                stdin_text=payload, extra_env=proxy_env,
            )
            rs = lrd.invoke_client(
                s_wrap, ["--batch", *flags],
                home_dir=dirs["s"]["home"], cwd_dir=dirs["s"]["cwd"], tmp_dir=dirs["s"]["tmp"],
                stdin_text=payload, extra_env=proxy_env,
            )
            self.assertEqual(ru["returncode"], 0, ru["stderr"])
            self.assertEqual(rs["returncode"], 0, rs["stderr"])
            self.assertEqual(ru["stdout"], rs["stdout"])
            parsed = json.loads(ru["stdout"])
            self.assertEqual(set(parsed.keys()), {"profile", "replies"})
            self.assertEqual(parsed["profile"], profile)
            self.assertEqual([r["lane"] for r in parsed["replies"]], list(range(1, 11)))

            # Single-lane plain-text (non-JSON) raw output parity
            pu = lrd.invoke_client(
                u_wrap, ["--lane", "10", *flags, "plain-prompt"],
                home_dir=dirs["u"]["home"], cwd_dir=dirs["u"]["cwd"], tmp_dir=dirs["u"]["tmp"],
                extra_env=proxy_env,
            )
            ps = lrd.invoke_client(
                s_wrap, ["--lane", "10", *flags, "plain-prompt"],
                home_dir=dirs["s"]["home"], cwd_dir=dirs["s"]["cwd"], tmp_dir=dirs["s"]["tmp"],
                extra_env=proxy_env,
            )
            self.assertEqual(pu["returncode"], 0, pu["stderr"])
            self.assertEqual(ps["returncode"], 0, ps["stderr"])
            self.assertEqual(pu["stdout"], "RAW-ECHO:plain-prompt\n")
            self.assertEqual(pu["stdout"], ps["stdout"])

    def test_disjoint_session_caches_across_profiles_and_cwds(self):
        # All 4 profiles + alt_cwd must produce pairwise distinct session keys
        keys = {
            lrd.session_key("/tmp/a", prof, "same-session")
            for prof in ("q8", "turbo", "fast", "fast-turbo")
        }
        self.assertEqual(len(keys), 4)
        self.assertNotEqual(
            lrd.session_key("/tmp/a", "q8", "same-session"),
            lrd.session_key("/tmp/b", "q8", "same-session"),
        )

        # Full 10-lane driver check leaves real HOME/.local/state/nano-delegate untouched
        real_state = Path.home() / ".local" / "state" / "nano-delegate"
        existed_before = real_state.exists()
        u_wrap = _make_wrapper(self.wraps, "u_disjoint", UNCHANGED, "q8", "normal", self.req_log)
        s_wrap = _make_wrapper(self.wraps, "s_disjoint", STAGED, "q8", "normal", self.req_log)
        proc = _run_driver(DRIVER, [
            "--work-dir", str(self.work),
            "--unchanged", str(u_wrap),
            "--staged", str(s_wrap),
            "--profile", "q8",
            "--sizes", "10",
            "--run-id", "disjoint-10",
        ])
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(real_state.exists(), existed_before)
        report = json.loads((self.work / "runs" / "disjoint-10" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["verdict"], "PASS")
        b10 = report["results"]["batches"]["sizes"]["10"]["clients"]
        self.assertNotEqual(b10["unchanged"]["session_key"], b10["staged"]["session_key"])

    def test_p1_monotonic_lease_clock_mismatch_in_unpatched_driver(self):
        # nano-fast and m5n_fast_lease.hpp define NANO_LEASE_END_MS in CLOCK_MONOTONIC ms.
        mono_end_ms = int((time.monotonic() + 1800) * 1000)
        wall_ms = int(time.time() * 1000)
        # On booted Linux, wall epoch ms is orders of magnitude larger than monotonic ms.
        self.assertGreater(wall_ms, mono_end_ms + 1_000_000_000)
        lease = lrd.read_lease_env({"NANO_LEASE_END_MS": str(mono_end_ms)})
        self.assertTrue(lease["valid"])
        self.assertLess(lease["remaining_ms"], 0)
        ok, msg = lrd.check_lease_gate(lease, require_lease_env=True, min_lease_sec=60.0)
        self.assertFalse(ok)
        self.assertIn("below --min-lease-sec", msg)

        # Also verify unset NANO_LEASE_END_MS (the nano-swarm default) refuses start when --require-lease-env is passed
        u_wrap = _make_wrapper(self.wraps, "u_lease", UNCHANGED, "q8", "normal", self.req_log)
        s_wrap = _make_wrapper(self.wraps, "s_lease", STAGED, "q8", "normal", self.req_log)
        proc = _run_driver(DRIVER, [
            "--work-dir", str(self.work),
            "--unchanged", str(u_wrap),
            "--staged", str(s_wrap),
            "--profile", "q8",
            "--checks", "status",
            "--require-lease-env",
            "--run-id", "unset-lease",
        ])
        self.assertEqual(proc.returncode, 2)
        self.assertIn("NANO_LEASE_END_MS is required", proc.stderr)
        self.assertFalse(self.req_log.exists())

    def test_p1_thinking_capped_turn1_false_failure_in_unpatched_driver(self):
        u_wrap = _make_wrapper(self.wraps, "u_cap", UNCHANGED, "q8", "thinking_cap_turn1", self.req_log)
        s_wrap = _make_wrapper(self.wraps, "s_cap", STAGED, "q8", "thinking_cap_turn1", self.req_log)
        proc = _run_driver(DRIVER, [
            "--work-dir", str(self.work),
            "--unchanged", str(u_wrap),
            "--staged", str(s_wrap),
            "--profile", "q8",
            "--sizes", "10",
            "--checks", "batches",
            "--run-id", "cap-turn1",
        ])
        self.assertEqual(proc.returncode, 1)
        report = json.loads((self.work / "runs" / "cap-turn1" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["verdict"], "FAIL")
        u_turn2 = report["results"]["batches"]["sizes"]["10"]["clients"]["unchanged"]["turn2"]
        self.assertTrue(any("prompt_tokens did not grow" in e for e in u_turn2["errors"]), u_turn2["errors"])
        # Recall actually succeeded on all 10 lanes
        self.assertTrue(report["results"]["batches"]["sizes"]["10"]["comparison"]["both_all_recalled"])

    def test_p2_json_report_dir_self_and_turn1_confirm_not_enforced(self):
        # Passing work_dir itself as --json-report passes is_within() and fails writing report
        u_wrap = _make_wrapper(self.wraps, "u_dir", UNCHANGED, "q8", "omit_turn1_confirm", self.req_log)
        s_wrap = _make_wrapper(self.wraps, "s_dir", STAGED, "q8", "omit_turn1_confirm", self.req_log)
        proc_bad = _run_driver(DRIVER, [
            "--work-dir", str(self.work),
            "--unchanged", str(u_wrap),
            "--staged", str(s_wrap),
            "--profile", "q8",
            "--checks", "status",
            "--json-report", str(self.work),
            "--run-id", "bad-json-report",
        ])
        self.assertNotEqual(proc_bad.returncode, 0)
        self.assertIn("IsADirectoryError", proc_bad.stderr)

        # Turn 1 omitting STORED confirmation still passes batches when Turn 2 recalls cleanly
        proc_ok = _run_driver(DRIVER, [
            "--work-dir", str(self.work),
            "--unchanged", str(u_wrap),
            "--staged", str(s_wrap),
            "--profile", "q8",
            "--sizes", "10",
            "--checks", "batches",
            "--run-id", "omit-confirm",
        ])
        self.assertEqual(proc_ok.returncode, 0, proc_ok.stdout + proc_ok.stderr)
        report = json.loads((self.work / "runs" / "omit-confirm" / "report.json").read_text(encoding="utf-8"))
        ev1 = report["results"]["batches"]["sizes"]["10"]["clients"]["unchanged"]["turn1"]["evals"]["1"]
        self.assertFalse(ev1["confirm_ok"])
        self.assertTrue(ev1["leak_free"])

    def test_patched_driver_resolves_p1_findings(self):
        self.assertTrue(PATCH_FILE.is_file(), f"Missing patch file: {PATCH_FILE}")
        patched_driver = self.base / "legacy_regression_driver_patched.py"
        shutil.copy2(DRIVER, patched_driver)
        patch_res = subprocess.run(
            ["patch", "-p0", str(patched_driver), str(PATCH_FILE)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(patch_res.returncode, 0, patch_res.stdout + patch_res.stderr)

        u_wrap = _make_wrapper(self.wraps, "u_patched", UNCHANGED, "q8", "thinking_cap_turn1", self.req_log)
        s_wrap = _make_wrapper(self.wraps, "s_patched", STAGED, "q8", "thinking_cap_turn1", self.req_log)

        # 1. Valid CLOCK_MONOTONIC NANO_LEASE_END_MS + thinking_capped Turn 1 both PASS
        mono_end_ms = str(int((time.monotonic() + 1800) * 1000))
        proc = _run_driver(
            patched_driver,
            [
                "--work-dir", str(self.work),
                "--unchanged", str(u_wrap),
                "--staged", str(s_wrap),
                "--profile", "q8",
                "--sizes", "10",
                "--checks", "status,batches,lease",
                "--require-lease-env",
                "--min-lease-sec", "60",
                "--run-id", "patched-pass",
            ],
            extra_env={"NANO_LEASE_END_MS": mono_end_ms},
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads((self.work / "runs" / "patched-pass" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["verdict"], "PASS")
        self.assertGreater(report["caller_lease_env"]["remaining_ms"], 1_700_000)

        # 2. --json-report equal to work_dir is cleanly rejected with exit 2
        proc_dir = _run_driver(patched_driver, [
            "--work-dir", str(self.work),
            "--unchanged", str(u_wrap),
            "--staged", str(s_wrap),
            "--profile", "q8",
            "--checks", "status",
            "--json-report", str(self.work),
            "--run-id", "patched-bad-report",
        ])
        self.assertEqual(proc_dir.returncode, 2)
        self.assertIn("--json-report", proc_dir.stderr)


if __name__ == "__main__":
    os.umask(0o077)
    TMP_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    unittest.main(verbosity=2)
