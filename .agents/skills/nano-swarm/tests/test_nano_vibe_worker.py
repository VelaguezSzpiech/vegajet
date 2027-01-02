"""Offline contract tests for nano-vibe-worker; no GPU or model server needed."""
from __future__ import annotations

import copy
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import pty
import signal
import socket
import stat
import subprocess
import tempfile
import threading
import time
import tomllib
import unittest
from unittest import mock

from mock_vibe_session import canonical, write_session

SCRIPT = Path(__import__('os').path.expandvars("$HOME/.agents/skills/nano-swarm/scripts/nano_vibe_worker.py"))
TEMPLATE = Path(__import__('os').path.expandvars("$HOME/.agents/skills/nano-swarm/references/worker-config.toml"))
EXPORT_TEMPLATE = Path(__import__('os').path.expandvars("$HOME/.agents/skills/nano-swarm/tests/effective_export.json"))
VIBE_PYTHON = Path(__import__('os').path.expandvars("$HOME/.local/share/uv/tools/mistral-vibe/bin/python"))
BULK = Path("/srv/dev-bulk/nano-vibe-worker-tests")
SID = "11111111-1111-4111-8111-111111111111"
SID2 = "22222222-2222-4222-8222-222222222222"
FINGERPRINT = "96f2893034c59200"


def concise(scale=0.0):
    return {"default_scale": scale, "think_only": True, "fingerprint": FINGERPRINT}


def safe_model():
    return {
        "id": "mistral-5-nano", "profile": "fast", "independent": True,
        "lanes": 4, "weights": "original", "concise": concise(),
        "context_limits": {"1": 1048576, "2": 1048576, "3": 524288, "4": 262144},
    }


def worker_module():
    spec = importlib.util.spec_from_file_location("nano_vibe_worker_test_module", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def effective_export(api_base, work, *, max_turns=4, time_limit=5.0):
    data = json.loads(EXPORT_TEMPLATE.read_text())
    data["session_id"] = SID
    data["limits"]["max_turns"] = max_turns
    data["limits"]["time_limit_s"] = time_limit
    for provider in data["config"]["providers"]:
        if provider["name"] == "nano-vibe":
            provider["api_base"] = api_base
    data["config"]["session_logging"]["save_dir"] = str(work / "vibe-home" / "logs" / "session")
    return data


def safe_core_settings():
    return {
        "context": {
            "compaction": {"mode": "automatic"},
            "model_facts": {
                "compaction_threshold": 256000,
                "compaction_threshold_max": 1024576,
                "context_window": 1048576,
                "image_cost": {"kind": "fixed", "tokens": 3080},
                "input_modalities": ["text"],
                "max_images": 100,
            },
            "notifications": {"pending_bytes": 1048576, "pending_count": 1000, "recent_ids": 1000},
        },
        "prompts": {"guidance": "none"},
        "tools": {
            "background_processes": {"mode": "disabled"},
            "bash_timeout": {"default_seconds": 120, "max_seconds": 300},
            "command_environment": {"mode": "unix"},
            "file_system": {"mode": "enabled", "read_file": {"images": "native"}},
            "large_output": {
                "max_output_tokens": 4000, "mode": "filesystem",
                "model_visible_output_tokens": 2000,
            },
            "max_wait_ms": 3600000,
            "model_wait": {"mode": "enabled"},
            "programmatic": {
                "max_effects": 128, "max_elapsed_ms": 60000,
                "max_operations": 1024, "max_sleep_ms": 30000,
            },
            "subagents": {"mode": "disabled"},
        },
        "turn": {
            "max_iterations": 4,
            "output_limit_recovery": {"max_retries": 1, "mode": "retry"},
        },
    }


class StatusHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        root = self.server.root
        self.server.requests.append(self.path)
        control = json.loads((root / "control.json").read_text()) if (root / "control.json").exists() else {}
        status = int(control.get("http_status", 200))
        if "raw_response" in control:
            raw = control["raw_response"].encode()
        else:
            model = safe_model()
            model.update(control.get("status", {}))
            payload = control["envelope"] if "envelope" in control else {"data": [model]}
            raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class WorkerTest(unittest.TestCase):
    def setUp(self):
        BULK.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="case-", dir=BULK)
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.cli = self.bin / "vibe"
        self.cli_log = self.root / "cli.jsonl"
        self.version_log = self.root / "version.jsonl"
        self.control = self.root / "control.json"
        self.work = self.root / "lane"
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Answer the lane question.\n")

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StatusHandler)
        self.server.root = self.root
        self.server.requests = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]
        self.api_base = f"http://127.0.0.1:{self.port}/v1"
        self.template = self.root / "template.toml"
        self.template.write_text(TEMPLATE.read_text().replace("127.0.0.1:8137", f"127.0.0.1:{self.port}"))
        (self.root / "export-template.json").write_text(json.dumps(effective_export(self.api_base, self.work)))
        self.write_mock_cli()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.temp.cleanup()

    def write_mock_cli(self):
        root = repr(str(self.root))
        sid = repr(SID)
        self.write_executable(self.cli, f'''#!/usr/bin/python3
import json, os, pathlib, signal, sys, time
ROOT = pathlib.Path({root})
SID = {sid}
control = json.loads((ROOT / "control.json").read_text()) if (ROOT / "control.json").exists() else {{}}
args = sys.argv[1:]
if args == ["--version"]:
    with (ROOT / "version.jsonl").open("a") as handle:
        handle.write(json.dumps({{"argv": args, "env": dict(os.environ)}}) + "\\n")
    print(control.get("version", "vibe 3.2.10"))
    raise SystemExit(0)
def forwarded(signum, _frame):
    (ROOT / "forwarded-signal.txt").write_text(str(signum))
    raise SystemExit(128 + signum)
signal.signal(signal.SIGTERM, forwarded)
signal.signal(signal.SIGINT, forwarded)
signal.signal(signal.SIGHUP, forwarded)
record = {{
    "argv": args, "env": dict(os.environ), "cwd": os.getcwd(),
    "pid": os.getpid(), "session_id": os.getsid(0),
    "stdin_isatty": os.isatty(0), "stdin_data": os.read(0, 4096).decode("utf-8", "replace"),
}}
with (ROOT / "cli.jsonl").open("a") as handle:
    handle.write(json.dumps(record) + "\\n")
time.sleep(float(control.get("sleep", 0)))
work = pathlib.Path(args[args.index("--workdir") + 1])
if "--thinking" in args:
    effort = args[args.index("--thinking") + 1]
elif (work / ".nano-vibe-worker-session.json").exists():
    effort = json.loads((work / ".nano-vibe-worker-session.json").read_text())["effort"]
else:
    effort = "max"
if control.get("create_session", True):
    sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
    from mock_vibe_session import write_session
    write_session(pathlib.Path(os.environ["VIBE_HOME"]), work, SID, effort)
out = pathlib.Path(args[args.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
if control.get("create_export", True):
    export = json.loads((ROOT / "export-template.json").read_text())
    export["config"]["session_logging"]["save_dir"] = str(work / "vibe-home" / "logs" / "session")
    export["limits"]["max_turns"] = int(args[args.index("--max-turns") + 1])
    export["limits"]["time_limit_s"] = float(args[args.index("--time-limit") + 1])
    export["config"]["models"]["nano"]["thinking"] = effort
    if control.get("weak_export"):
        export["config"]["enable_subagents"] = True
    if control.get("export_session"):
        export["session_id"] = control["export_session"]
    patch = control.get("export_patch")
    if patch:
        target = export
        parts = patch["path"].split(".")
        for part in parts[:-1]:
            target = target[int(part)] if isinstance(target, list) else target[part]
        key = parts[-1]
        if patch.get("delete"):
            if isinstance(target, list):
                del target[int(key)]
            else:
                del target[key]
        elif isinstance(target, list):
            target[int(key)] = patch["value"]
        else:
            target[key] = patch["value"]
    if control.get("mutate_config"):
        config_path = work / "vibe-home" / "config.toml"
        config_path.write_text(config_path.read_text().replace(
            'thinking = "max"', 'thinking = "high"', 1
        ))
    (out / "export.json").write_text(json.dumps(export))
raise SystemExit(int(control.get("exit", 0)))
''')

    @staticmethod
    def write_executable(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def set_control(self, **updates):
        control = json.loads(self.control.read_text()) if self.control.exists() else {}
        control.update(updates)
        self.control.write_text(json.dumps(control))

    def reset_control(self):
        self.control.unlink(missing_ok=True)

    def environment(self, **updates):
        env = os.environ.copy()
        env.update({
            "NANO_VIBE_CLI": str(self.cli),
            "NANO_VIBE_WORKER_CONFIG": str(self.template),
            "NANO_VIBE_TIME_LIMIT": "5",
            "NANO_VIBE_WATCHDOG_GRACE": "0.2",
            "VIBE_HOME": "/parent$HOME/not/win",
            "VIBE_ACTIVE_MODEL": "parent-model-must-not-win",
            "MISTRAL_API_KEY": "fake-test-value",
            "AWS_SECRET_ACCESS_KEY": "fake-aws-test-value",
            "GITHUB_TOKEN": "fake-github-test-value",
            "PARENT_SECRET": "fake-parent-test-value",
            "HTTP_PROXY": "http://parent-proxy-must-not-win.invalid",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/parent/bus/must/not/win",
            "AGENTS_HOME": "/parent/agents/must/not/win",
        })
        env.update(updates)
        return env

    def run_worker(self, env=None, prompt=None, work=None):
        return subprocess.run(
            [str(SCRIPT), str(work or self.work), str(prompt or self.prompt)],
            text=True, capture_output=True, timeout=20,
            env=env or self.environment(), check=False,
        )

    def cli_records(self):
        if not self.cli_log.exists():
            return []
        return [json.loads(line) for line in self.cli_log.read_text().splitlines()]

    def prepared_home(self, name):
        work = self.root / name
        home = work / "vibe-home"
        home.mkdir(parents=True, mode=0o700)
        work.chmod(0o700)
        home.chmod(0o700)
        return work, home

    def session_dir(self, work=None, session_id=SID):
        return (work or self.work) / "vibe-home" / "logs" / "session" / "unified" / session_id

    def rewrite_current_generation(self, session, module, mutate):
        current_path = session / "CURRENT"
        current = json.loads(current_path.read_bytes())
        generation = session / "generations" / current["generation"]
        documents = {}
        for key, filename in (
            ("checkpoint", "checkpoint.json"),
            ("projection_state", "projection-state.json"),
            ("runtime_state", "runtime-state.json"),
        ):
            documents[key] = json.loads((generation / filename).read_bytes())
        mutate(documents)
        for key, filename in (
            ("checkpoint", "checkpoint.json"),
            ("projection_state", "projection-state.json"),
            ("runtime_state", "runtime-state.json"),
        ):
            (generation / filename).write_bytes(module.canonical_json(documents[key]) + b"\n")
        manifest_path = generation / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        for key, filename in (
            ("checkpoint", "checkpoint.json"),
            ("projection_state", "projection-state.json"),
            ("runtime_state", "runtime-state.json"),
        ):
            raw = module.canonical_json(documents[key])
            manifest[key]["sha256"] = hashlib.sha256(raw).hexdigest()
        manifest_raw = module.canonical_json(manifest)
        manifest_path.write_bytes(manifest_raw + b"\n")
        current["manifest_sha256"] = hashlib.sha256(manifest_raw).hexdigest()
        current_raw = module.canonical_json(current)
        current_path.write_bytes(current_raw + b"\n")
        listing_path = session / "listing-summary.json"
        listing = json.loads(listing_path.read_bytes())
        listing["entry"]["key"]["current_sha256"] = hashlib.sha256(current_raw).hexdigest()
        listing_path.write_text(json.dumps(listing, separators=(",", ":")))

    def test_initial_launch_then_resume_preserves_lane_and_policy(self):
        first = self.run_worker()
        self.assertEqual(first.returncode, 0, first.stderr)
        records = self.cli_records()
        self.assertEqual(len(records), 1)
        initial = records[0]
        self.assertEqual(initial["argv"][initial["argv"].index("--model") + 1], "nano")
        self.assertEqual(initial["argv"][initial["argv"].index("--thinking") + 1], "max")
        self.assertEqual(initial["argv"][initial["argv"].index("--approval-policy") + 1], "ask")
        self.assertNotIn("--continue", initial["argv"])
        self.assertEqual(initial["env"].get("VIBE_HOME"), str(self.work / "vibe-home"))
        self.assertNotIn("VIBE_ACTIVE_MODEL", initial["env"])
        self.assertEqual(initial["cwd"], str(self.work))
        self.assertFalse(initial["stdin_isatty"])
        self.assertEqual(initial["stdin_data"], "")
        self.assertEqual(initial["session_id"], initial["pid"])
        config = self.work / "vibe-home" / "config.toml"
        self.assertEqual(config.read_text(), self.template.read_text())
        self.assertEqual(len(list((self.work / "prompts").glob("*.txt"))), 1)
        output = Path(initial["argv"][initial["argv"].index("--output-dir") + 1])
        self.assertTrue((output / "export.json").is_file())
        self.assertEqual((self.work / "latest-export.txt").read_text().strip(), str(output))
        binding = json.loads((self.work / ".nano-vibe-worker-session.json").read_text())
        self.assertEqual(set(binding), {"session_id", "config_sha256", "effort"})
        self.assertEqual(binding["session_id"], SID)
        self.assertEqual(binding["effort"], "max")
        self.assertEqual(
            binding["config_sha256"],
            (self.work / ".nano-vibe-worker-config.sha256").read_text().strip(),
        )

        second_prompt = self.root / "follow-up.txt"
        second_prompt.write_text("Follow up in the same lane.\n")
        second = self.run_worker(prompt=second_prompt)
        self.assertEqual(second.returncode, 0, second.stderr)
        records = self.cli_records()
        self.assertEqual(len(records), 2)
        resumed = records[1]
        self.assertIn("--continue", resumed["argv"])
        self.assertNotIn("--model", resumed["argv"])
        self.assertNotIn("--thinking", resumed["argv"])
        resumed_output = Path(resumed["argv"][resumed["argv"].index("--output-dir") + 1])
        self.assertNotEqual(resumed_output, output)
        self.assertEqual(config.read_text(), self.template.read_text())
        status = json.loads((self.work / "last-status.json").read_text())
        self.assertTrue(status["resume"])
        self.assertTrue(status["export_ready"])
        self.assertEqual(status["returncode"], 0)

    def test_preexisting_unbound_config_is_rejected(self):
        work, home = self.prepared_home("lane-unbound-config")
        (home / "config.toml").write_text(self.template.read_text())
        result = self.run_worker(work=work)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("preexisting lane config has no binding", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_preexisting_unbound_session_is_rejected(self):
        work, home = self.prepared_home("lane-unbound-session")
        write_session(home, work, SID)
        result = self.run_worker(work=work)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("unbound Vibe session", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_missing_session_metadata_is_a_controlled_error(self):
        self.assertEqual(self.run_worker().returncode, 0)
        (self.session_dir() / "meta.json").unlink()
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("session metadata", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(len(self.cli_records()), 1)

    def test_multiple_session_directories_are_rejected(self):
        self.assertEqual(self.run_worker().returncode, 0)
        write_session(self.work / "vibe-home", self.work, SID2)
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("multiple session directories", result.stderr)
        self.assertEqual(len(self.cli_records()), 1)

    def test_session_binding_mismatch_is_rejected_before_resume(self):
        self.assertEqual(self.run_worker().returncode, 0)
        path = self.work / ".nano-vibe-worker-session.json"
        binding = json.loads(path.read_text())
        binding["session_id"] = SID2
        path.write_text(json.dumps(binding) + "\n")
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("does not match its sole validated Vibe session", result.stderr)
        self.assertEqual(len(self.cli_records()), 1)

    def test_export_session_mismatch_does_not_bind_or_advance_lane(self):
        self.set_control(export_session=SID2)
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("export session_id does not match", result.stderr)
        self.assertFalse((self.work / "latest-export.txt").exists())
        self.assertFalse((self.work / ".nano-vibe-worker-session.json").exists())

    def test_nonempty_current_recovery_journal_is_rejected(self):
        self.assertEqual(self.run_worker().returncode, 0)
        session = self.session_dir()
        journal = session / "journal" / "0000000000000001.jsonl"
        journal.write_bytes(b"{}\n")
        listing_journal = session / "journal" / "0000000000000002.jsonl"
        listing_journal.write_bytes(b"")
        listing_path = session / "listing-summary.json"
        listing = json.loads(listing_path.read_text())
        listing["entry"]["key"].update({
            "journal_path": "journal/0000000000000002.jsonl",
            "journal_size": 0,
            "journal_mtime_ns": str(listing_journal.stat().st_mtime_ns),
        })
        listing_path.write_text(json.dumps(listing))
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("nonempty recovery journal is unsupported", result.stderr)
        self.assertEqual(len(self.cli_records()), 1)

    def test_noncurrent_generation_does_not_block_current_resume(self):
        self.assertEqual(self.run_worker().returncode, 0)
        retained = self.session_dir() / "generations" / "0000000000000001"
        retained.mkdir()
        (retained / "manifest.json").write_bytes(b"not canonical json\n")
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.cli_records()), 2)
        self.assertIn("--continue", self.cli_records()[1]["argv"])

    def test_outside_prompt_hardlink_is_rejected_without_reading(self):
        outside = self.root / "outside-secret.txt"
        outside.write_text("OUTSIDE_PROMPT_SECRET")
        outside.chmod(0o640)
        # Use a symlink alias rather than creating or reading a regular env file.
        (self.root / ".env").symlink_to(outside)
        prompt = self.root / "prompt-hardlink.txt"
        os.link(outside, prompt)
        result = self.run_worker(prompt=prompt)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("hardlinked prompt file", result.stderr)
        self.assertEqual(outside.read_text(), "OUTSIDE_PROMPT_SECRET")
        self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o640)
        self.assertEqual(self.cli_records(), [])

    def test_config_mutation_during_run_is_rejected_before_binding(self):
        self.set_control(mutate_config=True)
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("worker config changed during the Vibe run", result.stderr)
        self.assertFalse((self.work / "latest-export.txt").exists())
        self.assertFalse((self.work / ".nano-vibe-worker-session.json").exists())
        status = json.loads((self.work / "last-status.json").read_text())
        self.assertFalse(status["export_ready"])

    def test_initial_effort_is_bound_and_preserved_on_resume(self):
        first = self.run_worker(env=self.environment(NANO_VIBE_THINKING="high"))
        self.assertEqual(first.returncode, 0, first.stderr)
        binding_path = self.work / ".nano-vibe-worker-session.json"
        binding = json.loads(binding_path.read_text())
        self.assertEqual(binding["effort"], "high")
        first_pointer = (self.work / "latest-export.txt").read_text().strip()
        first_export = json.loads((Path(first_pointer) / "export.json").read_text())
        self.assertEqual(first_export["config"]["models"]["nano"]["thinking"], "high")
        second = self.run_worker(env=self.environment(NANO_VIBE_THINKING="not-a-level"))
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertNotIn("--thinking", self.cli_records()[1]["argv"])
        self.assertEqual(json.loads(binding_path.read_text())["effort"], "high")
        second_pointer = (self.work / "latest-export.txt").read_text().strip()
        second_export = json.loads((Path(second_pointer) / "export.json").read_text())
        self.assertEqual(second_export["config"]["models"]["nano"]["thinking"], "high")

    def test_effort_binding_mismatch_is_rejected_before_resume(self):
        self.assertEqual(self.run_worker().returncode, 0)
        path = self.work / ".nano-vibe-worker-session.json"
        binding = json.loads(path.read_text())
        binding["effort"] = "high"
        path.write_text(json.dumps(binding) + "\n")
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("reasoning effort must be 'high'", result.stderr)
        self.assertEqual(len(self.cli_records()), 1)

    def test_failed_first_run_with_session_requires_fresh_work(self):
        self.set_control(exit=7, create_export=False)
        first = self.run_worker()
        self.assertEqual(first.returncode, 7, first.stderr)
        second = self.run_worker()
        self.assertEqual(second.returncode, 2, second.stderr)
        self.assertIn("unbound Vibe session", second.stderr)
        self.assertEqual(len(self.cli_records()), 1)
        self.reset_control()
        fresh = self.run_worker(work=self.root / "lane-fresh-after-failure")
        self.assertEqual(fresh.returncode, 0, fresh.stderr)

    def test_nonfinite_and_oversized_numbers_are_controlled_errors(self):
        module = worker_module()
        path = self.root / "invalid-number.json"
        for raw in (
            b'{"n": NaN}\n', b'{"n": Infinity}\n', b'{"n": -Infinity}\n',
            b'{"n": ' + b'9' * 5000 + b'}\n',
        ):
            with self.subTest(raw=raw[:40]):
                path.write_bytes(raw)
                with self.assertRaises(module.WorkerError):
                    module.read_canonical_document(path, "invalid number document")
        with self.assertRaises(module.WorkerError):
            module.canonical_json(float("nan"))
        self.assertEqual(self.run_worker().returncode, 0)
        current = json.loads((self.session_dir() / "CURRENT").read_text())
        runtime = self.session_dir() / "generations" / current["generation"] / "runtime-state.json"
        runtime.write_bytes(b'{"n": NaN}\n')
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(len(self.cli_records()), 1)

    def test_history_index_is_derived_from_sealed_chunk(self):
        module = worker_module()
        session = self.root / "index-session"
        chunks = session / "chunks"
        index = session / "history-index"
        chunks.mkdir(parents=True)
        index.mkdir()
        entry = {
            "id": "message-1", "type": "message", "turnId": "turn-1",
            "createdAt": 1, "updatedAt": 2, "generationStatus": "completed",
            "content": [{"type": "text", "text": "x" * 70000}],
        }
        body = module.canonical_json([entry])
        self.assertGreaterEqual(len(body) - 1, 64 * 1024)
        digest = hashlib.sha256(body).hexdigest()
        (chunks / f"{digest}.json").write_bytes(body + b"\n")
        document = {
            "history_index_version": 1, "chunk": digest,
            "entries": [module.history_entry_skeleton(entry)],
        }
        index_path = index / f"{digest}.json"
        index_path.write_text(json.dumps(document, separators=(",", ":")) + "\n")
        module.validate_history_index(session, {digest})
        with self.assertRaisesRegex(module.WorkerError, "orphan history index"):
            module.validate_history_index(session, set())
        document["entries"][0][5] += 1
        index_path.write_text(json.dumps(document, separators=(",", ":")) + "\n")
        with self.assertRaises(module.WorkerError):
            module.validate_history_index(session, {digest})
        document["entries"][0][5] -= 1
        index_path.write_text(json.dumps(document, separators=(",", ":")) + "\n")
        index_path.unlink()
        with self.assertRaises(module.WorkerError):
            module.validate_history_index(session, {digest})

        small_session = self.root / "unsealed-index-session"
        small_chunks = small_session / "chunks"
        small_index = small_session / "history-index"
        small_chunks.mkdir(parents=True)
        small_index.mkdir()
        small_body = module.canonical_json([{"id": "small", "type": "message"}])
        small_digest = hashlib.sha256(small_body).hexdigest()
        (small_chunks / f"{small_digest}.json").write_bytes(small_body + b"\n")
        small_document = {
            "history_index_version": 1, "chunk": small_digest,
            "entries": [[ "small", "message", None, None, 0, 0, None]],
        }
        (small_index / f"{small_digest}.json").write_text(
            json.dumps(small_document, separators=(",", ":")) + "\n"
        )
        with self.assertRaises(module.WorkerError):
            module.validate_history_index(small_session, {small_digest})

    def test_canonical_json_matches_vibe_and_rejects_reformatting(self):
        module = worker_module()
        values = [
            {
                "integral": 1.0, "negative_zero": -0.0, "large": 2**80 + 7,
                "small": 1e-5, "text": "é😀",
            },
            {
                "\ue000": 1, "\U00010000": 2,
                "nested": {"b": 2.0, "a": [3.0, 0.00001]},
            },
            [1.0, {"x": 2**53 + 1}],
        ]
        reference_program = (
            "import json, sys\n"
            "from mistralai_vibe_local_harness.vibe._storage import canonical_json\n"
            "values = json.load(sys.stdin)\n"
            "sys.stdout.write(json.dumps([canonical_json(value).decode('utf-8') for value in values]))\n"
        )
        reference = subprocess.run(
            [str(VIBE_PYTHON), "-B", "-c", reference_program],
            input=json.dumps(values), text=True, capture_output=True, timeout=30,
            env={
                "PATH": "/usr/bin:/bin", "HOME": str(self.root), "LANG": "C.UTF-8",
                "VIBE_HOME": str(self.root / "reference-vibe-home"),
                "VIBE_TEST_DISABLE_KEYRING": "1", "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
        self.assertEqual(reference.returncode, 0, reference.stderr)
        reference_values = json.loads(reference.stdout)
        for value, expected in zip(values, reference_values, strict=True):
            with self.subTest(value=value):
                self.assertEqual(module.canonical_json(value).decode("utf-8"), expected)
        self.assertIn(b'"integral":1', module.canonical_json(values[0]))
        path = self.root / "canonical.json"
        path.write_text(json.dumps({"b": 1, "a": "é"}, indent=2, ensure_ascii=False) + "\n")
        with self.assertRaises(module.WorkerError):
            module.read_canonical_document(path, "test canonical document")
        raw = module.canonical_json(values[0])
        path.write_bytes(raw + b"\n")
        _value, body = module.read_canonical_document(path, "test canonical document")
        self.assertEqual(body, raw)

    def test_rehashed_runtime_tampering_is_rejected(self):
        module = worker_module()
        receipt = {
            "abandon_on_restart": True, "client_command_id": "turn-x",
            "method": "session/reconfigure", "params": None,
            "params_sha256": "0" * 64, "response": {}, "state": "succeeded",
        }
        cases = [
            (("runtime_state", "unexpected"), True),
            (("runtime_state", "session_metadata", "started_by_session_id"), SID2),
            (("runtime_state", "session_metadata", "refused_image_limit"), "{}"),
            (("runtime_state", "plugin_lock", "snapshot_digest"), "0" * 64),
            (("runtime_state", "idle_starts"), {"last_turn_automatic": True, "held_by_interrupt": False}),
            (("runtime_state", "child_stops"), [{"agent_name": "x", "generation": 1, "stop_id": "y"}]),
            (("runtime_state", "core_settings"), {}),
            (("runtime_state", "core_system_instructions"), "malicious"),
            (("runtime_state", "compaction_instructions"), {"core_settings": "malicious"}),
            (("runtime_state", "identity", "depth"), 1),
            (("runtime_state", "command_receipts"), [receipt]),
        ]
        for index, (path, value) in enumerate(cases):
            with self.subTest(path=path):
                work, home = self.prepared_home(f"lane-runtime-tamper-{index}")
                write_session(home, work, SID)
                session = self.session_dir(work)

                def mutate(documents, path=path, value=value):
                    target = documents
                    for part in path[:-1]:
                        target = target[part]
                    target[path[-1]] = value

                self.rewrite_current_generation(session, module, mutate)
                with self.assertRaises(module.WorkerError):
                    module.validate_session_dir(session, work)

    def test_safe_optional_runtime_defaults_are_accepted(self):
        module = worker_module()
        work, home = self.prepared_home("lane-runtime-safe-optionals")
        write_session(home, work, SID)
        session = self.session_dir(work)

        def mutate(documents):
            runtime = documents["runtime_state"]
            runtime["idle_starts"] = {"last_turn_automatic": False, "held_by_interrupt": False}
            runtime["child_stops"] = []
            runtime["session_metadata"]["started_by_session_id"] = None
            runtime["session_metadata"]["refused_image_limit"] = None

        self.rewrite_current_generation(session, module, mutate)
        module.validate_session_dir(session, work)

    def test_complete_core_settings_shape_is_enforced(self):
        module = worker_module()
        module.validate_core_settings(safe_core_settings(), 1, "test core settings")
        cases = [
            (("tools", "background_processes", "mode"), "enabled"),
            (("tools", "subagents", "mode"), "enabled"),
            (("tools", "programmatic", "max_effects"), 129),
            (("context", "model_facts", "input_modalities"), ["text", "image"]),
            (("turn", "output_limit_recovery", "max_retries"), 2),
            (("turn", "max_iterations"), 0),
            (("prompts", "guidance"), "custom"),
            (("extra",), True),
        ]
        for path, value in cases:
            with self.subTest(path=path):
                settings = copy.deepcopy(safe_core_settings())
                target = settings
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(module.WorkerError):
                    module.validate_core_settings(settings, 1, "test core settings")
        with self.assertRaises(module.WorkerError):
            module.validate_core_settings(safe_core_settings(), 0, "test core settings")

    def test_effective_export_route_and_shape_mutations_are_rejected(self):
        cases = [
            ("config.tools.bash.permission", "ask"),
            ("config.tools.read_file.outside_workdir", "ask"),
            ("config.providers.0.api_base", "https://api.mistral.ai/v1"),
            ("config.providers.0.api_key_env_var", "MISTRAL_API_KEY"),
            ("config.providers.0.credential_command", ["/bin/sh"]),
            ("config.models.nano.name", "other-model"),
            ("config.models.nano.thinking", "high"),
            ("config.utility_models.title", "remote"),
            ("config.voice_mode_enabled", True),
            ("config.transcribe_providers.0.api_base", "wss://api.mistral.ai"),
            ("config.tts_providers.0.api_key_env_var", "MISTRAL_API_KEY"),
            ("config.enabled_tools.0", "bash"),
            ("config.models.nano", []),
            ("config.sandbox.filesystem", []),
            ("config.new_route", {}),
            ("new_top_level", True),
        ]
        for index, (path, value) in enumerate(cases):
            with self.subTest(path=path):
                self.set_control(export_patch={"path": path, "value": value})
                work = self.root / f"lane-export-mutation-{index}"
                result = self.run_worker(work=work)
                self.assertEqual(result.returncode, 4, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse((work / "latest-export.txt").exists())
                self.assertFalse((work / ".nano-vibe-worker-session.json").exists())

    def test_malformed_session_shapes_are_controlled_errors(self):
        module = worker_module()
        for index, case in enumerate((
            "listing-session", "listing-metadata", "meta-config", "current",
            "context-breakdown", "event-ceiling", "scheduled-loops",
        )):
            with self.subTest(case=case):
                work, home = self.prepared_home(f"lane-malformed-{index}")
                write_session(home, work, SID)
                session = self.session_dir(work)
                if case == "listing-session":
                    path = session / "listing-summary.json"
                    data = json.loads(path.read_text())
                    data["entry"]["session"] = []
                    path.write_text(json.dumps(data))
                elif case == "listing-metadata":
                    path = session / "listing-summary.json"
                    data = json.loads(path.read_text())
                    data["entry"]["metadata"] = []
                    path.write_text(json.dumps(data))
                elif case == "meta-config":
                    path = session / "meta.json"
                    data = json.loads(path.read_text())
                    data["config"] = []
                    path.write_text(json.dumps(data))
                elif case == "current":
                    (session / "CURRENT").write_bytes(module.canonical_json([]) + b"\n")
                elif case == "context-breakdown":
                    (session / "context-breakdown.json").write_text("[]")
                elif case == "event-ceiling":
                    (session / "client-event-id-ceiling.json").write_text('{"ceiling": []}')
                elif case == "scheduled-loops":
                    (session / "scheduled-loops.json").write_text("[]")
                with self.assertRaises(module.WorkerError):
                    module.validate_session_dir(session, work)

    def test_child_environment_is_a_minimal_whitelist_with_safe_values(self):
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        env = self.cli_records()[0]["env"]
        for name in (
            "MISTRAL_API_KEY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "PARENT_SECRET",
            "VIBE_ACTIVE_MODEL", "HTTP_PROXY", "DBUS_SESSION_BUS_ADDRESS",
            "NANO_VIBE_CLI", "NANO_VIBE_WORKER_CONFIG",
        ):
            self.assertNotIn(name, env)
        expected = {
            "HOME": str(self.work / "home"), "AGENTS_HOME": str(self.work / "agents-home"),
            "VIBE_HOME": str(self.work / "vibe-home"), "VIBE_TEST_DISABLE_KEYRING": "1",
            "VIBE_DEFAULT_APPROVAL_POLICY": "ask", "VIBE_ENABLE_AUTO_APPROVE": "false",
            "VIBE_BYPASS_TOOL_PERMISSIONS": "false", "VIBE_OUTSIDE_WORKDIR": "deny",
            "VIBE_ENABLE_BACKGROUND_PROCESSES": "false", "VIBE_ENABLE_SUBAGENTS": "false",
            "VIBE_INCLUDE_PROJECT_CONTEXT": "false", "VIBE_ENABLE_SYSTEM_TRUST_STORE": "false",
            "VIBE_STRICT_CONFIG": "1", "VIBE_EXPERIMENTAL_SHARED_APP_SERVER": "0",
            "VIBE_EXPERIMENTAL_TARGET_RUNTIME": "0", "PYTHONDONTWRITEBYTECODE": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "PATH": __import__('os').path.expandvars("$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"),
        }
        for key, value in expected.items():
            self.assertEqual(env.get(key), value, key)
        allowed = set(expected) | {
            "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "no_proxy", "VIBE_ENABLE_NOTIFICATIONS",
            "VIBE_ENABLE_OTEL",
        }
        self.assertLessEqual(set(env), allowed, set(env) - allowed)

    def test_profile_mismatch_never_launches_vibe(self):
        self.set_control(status={"profile": "fast-turbo"})
        result = self.run_worker()
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("mismatch", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_unavailable_server_never_launches_vibe(self):
        self.set_control(http_status=503)
        result = self.run_worker()
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("HTTP 503", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_fast_turbo_mock_profile_is_accepted(self):
        alternate = self.root / "alternate.toml"
        alternate.write_text(self.template.read_text().replace(
            '"X-Nano-Profile" = "fast"', '"X-Nano-Profile" = "fast-turbo"'
        ))
        self.set_control(status={"profile": "fast-turbo"})
        result = self.run_worker(env=self.environment(NANO_VIBE_WORKER_CONFIG=str(alternate)))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"X-Nano-Profile" = "fast-turbo"', (self.work / "vibe-home" / "config.toml").read_text())

    def test_invalid_effort_never_launches_vibe(self):
        result = self.run_worker(env=self.environment(NANO_VIBE_THINKING="off"))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("NANO_VIBE_THINKING", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_invalid_effort_is_ignored_on_resume(self):
        self.assertEqual(self.run_worker().returncode, 0)
        second = self.run_worker(env=self.environment(NANO_VIBE_THINKING="not-a-level"))
        self.assertEqual(second.returncode, 0, second.stderr)
        resumed = self.cli_records()[1]
        self.assertIn("--continue", resumed["argv"])
        self.assertNotIn("--thinking", resumed["argv"])

    def test_env_prompt_paths_and_resolving_symlink_are_rejected(self):
        for name in (".env", ".envrc", ".env.production"):
            with self.subTest(name=name):
                result = self.run_worker(prompt=self.root / name, work=self.root / f"lane-{name}")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("refusing to read an environment file", result.stderr)
        (self.root / ".env").mkdir()
        link = self.root / "prompt-link"
        link.symlink_to(self.root / ".env", target_is_directory=True)
        result = self.run_worker(prompt=link, work=self.root / "lane-link")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("refusing to read an environment file", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_symlinked_and_loose_work_directories_are_rejected(self):
        actual = self.root / "actual"
        actual.mkdir(mode=0o700)
        link = self.root / "linked-lane"
        link.symlink_to(actual, target_is_directory=True)
        linked = self.run_worker(work=link)
        self.assertEqual(linked.returncode, 2, linked.stderr)
        self.assertIn("symlinked WORK", linked.stderr)
        self.work.mkdir(mode=0o755)
        self.work.chmod(0o755)
        loose = self.run_worker()
        self.assertEqual(loose.returncode, 2, loose.stderr)
        self.assertIn("chmod 700", loose.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_hardlinked_work_entry_is_rejected_before_launch(self):
        outside = self.root / "outside-canary.txt"
        outside.write_text("OUTSIDE_ORIGINAL")
        outside.chmod(0o644)
        self.work.mkdir(mode=0o700)
        os.link(outside, self.work / "canary-hardlink")
        result = self.run_worker()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("hardlinked WORK entry", result.stderr)
        self.assertEqual(outside.read_text(), "OUTSIDE_ORIGINAL")
        self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o644)
        self.assertEqual(self.cli_records(), [])

    def test_atomic_pointer_write_rejects_hardlink_without_touching_outside(self):
        spec = importlib.util.spec_from_file_location("nano_vibe_worker_write_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        outside = self.root / "outside-status.txt"
        outside.write_text("OUTSIDE_ORIGINAL")
        outside.chmod(0o644)
        self.work.mkdir(mode=0o700)
        target = self.work / "last-status.json"
        os.link(outside, target)
        with self.assertRaises(module.WorkerError):
            module.write_private_text(target, "REPLACEMENT", "status file")
        self.assertEqual(outside.read_text(), "OUTSIDE_ORIGINAL")
        self.assertEqual(stat.S_IMODE(outside.stat().st_mode), 0o644)
        self.assertEqual(target.stat().st_ino, outside.stat().st_ino)

    def test_project_config_and_instruction_layers_are_rejected(self):
        for name in (".vibe", ".agents"):
            with self.subTest(name=name):
                work, _home = self.prepared_home(f"lane-{name}")
                (work / name).mkdir()
                result = self.run_worker(work=work)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("config/instruction layer", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_weakened_alternate_config_is_rejected_before_copy_or_launch(self):
        alternate = self.root / "alternate.toml"
        alternate.write_text(self.template.read_text().replace("enable_subagents = false", "enable_subagents = true"))
        result = self.run_worker(env=self.environment(NANO_VIBE_WORKER_CONFIG=str(alternate)))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("enable_subagents", result.stderr)
        self.assertFalse((self.work / "vibe-home" / "config.toml").exists())
        self.assertEqual(self.cli_records(), [])

    def test_hand_edited_persisted_config_is_rejected_on_next_launch(self):
        self.assertEqual(self.run_worker().returncode, 0)
        config = self.work / "vibe-home" / "config.toml"
        latest = (self.work / "latest-export.txt").read_text()
        config.write_text(config.read_text().replace('outside_workdir = "deny"', 'outside_workdir = "ask"', 1))
        second = self.run_worker()
        self.assertEqual(second.returncode, 2, second.stderr)
        self.assertIn("outside_workdir", second.stderr)
        self.assertEqual(len(self.cli_records()), 1)
        self.assertEqual((self.work / "latest-export.txt").read_text(), latest)

    def test_valid_persisted_endpoint_profile_and_effort_edits_are_frozen(self):
        for name, old, new in (
            ("endpoint", str(self.port), str(self.port + 1)),
            ("profile", '"X-Nano-Profile" = "fast"', '"X-Nano-Profile" = "fast-turbo"'),
            ("effort", 'thinking = "max"', 'thinking = "high"'),
        ):
            with self.subTest(name=name):
                work = self.root / f"lane-freeze-{name}"
                first = self.run_worker(work=work)
                self.assertEqual(first.returncode, 0, first.stderr)
                config = work / "vibe-home" / "config.toml"
                config.write_text(config.read_text().replace(old, new, 1))
                before = len(self.cli_records())
                second = self.run_worker(work=work)
                self.assertEqual(second.returncode, 2, second.stderr)
                self.assertIn("initial lane binding", second.stderr)
                self.assertEqual(len(self.cli_records()), before)

    def test_extra_model_and_non_loopback_provider_are_rejected(self):
        marker = '[[models]]\nname = "mistral-5-nano"'
        other = '''[[models]]
name = "other-model"
provider = "nano-vibe"
alias = "other"
temperature = 1.0
max_output_tokens = 16384
max_context_length = 1048576
thinking = "low"
thinking_levels = ["low", "high", "max"]
supports_images = false

'''
        alternate = self.root / "alternate.toml"
        alternate.write_text(self.template.read_text().replace(marker, other + marker, 1))
        extra = self.run_worker(env=self.environment(NANO_VIBE_WORKER_CONFIG=str(alternate)), work=self.root / "lane-extra")
        self.assertEqual(extra.returncode, 2, extra.stderr)
        self.assertIn("exactly one", extra.stderr)
        alternate.write_text(self.template.read_text().replace("127.0.0.1", "192.0.2.1"))
        remote = self.run_worker(env=self.environment(NANO_VIBE_WORKER_CONFIG=str(alternate)), work=self.root / "lane-remote")
        self.assertEqual(remote.returncode, 2, remote.stderr)
        self.assertIn("loopback", remote.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_failed_child_does_not_create_or_advance_latest_export(self):
        self.set_control(exit=7, create_export=False, create_session=False)
        first = self.run_worker()
        self.assertEqual(first.returncode, 7, first.stderr)
        self.assertFalse((self.work / "latest-export.txt").exists())
        self.set_control(exit=0, create_export=True, create_session=True)
        self.assertEqual(self.run_worker().returncode, 0)
        latest = (self.work / "latest-export.txt").read_text()
        self.set_control(exit=9, create_export=False)
        third = self.run_worker()
        self.assertEqual(third.returncode, 9, third.stderr)
        self.assertEqual((self.work / "latest-export.txt").read_text(), latest)

    def test_success_without_export_is_an_error_and_has_no_pointer(self):
        self.set_control(create_export=False)
        result = self.run_worker()
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("without a regular export.json", result.stderr)
        self.assertFalse((self.work / "latest-export.txt").exists())
        retry = self.run_worker()
        self.assertEqual(retry.returncode, 2, retry.stderr)
        self.assertIn("unbound Vibe session", retry.stderr)
        self.assertEqual(len(self.cli_records()), 1)

    def test_weakened_effective_export_is_rejected(self):
        self.set_control(weak_export=True)
        result = self.run_worker()
        self.assertEqual(result.returncode, 4, result.stderr)
        self.assertIn("effective export validation failed", result.stderr)
        self.assertIn("enable_subagents", result.stderr)
        self.assertFalse((self.work / "latest-export.txt").exists())
        status = json.loads((self.work / "last-status.json").read_text())
        self.assertFalse(status["export_ready"])
        self.assertIn("enable_subagents", status["export_error"])

    def test_same_lane_lock_rejects_concurrent_resume(self):
        self.set_control(sleep=2)
        first = subprocess.Popen(
            [str(SCRIPT), str(self.work), str(self.prompt)], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.environment(),
        )
        record = None
        try:
            deadline = time.monotonic() + 5
            while not self.cli_log.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(self.cli_log.exists())
            record = self.cli_records()[0]
            second = self.run_worker()
            self.assertEqual(second.returncode, 2, second.stderr)
            self.assertIn("already running", second.stderr)
            _stdout, stderr = first.communicate(timeout=10)
            self.assertEqual(first.returncode, 0, stderr)
            self.assertEqual(len(self.cli_records()), 1)
        finally:
            if first.poll() is None:
                first.kill(); first.wait()
            if record is not None:
                try:
                    os.killpg(record["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_signal_is_forwarded_to_detached_child_process_group(self):
        self.set_control(sleep=30)
        first = subprocess.Popen(
            [str(SCRIPT), str(self.work), str(self.prompt)], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.environment(),
        )
        record = None
        try:
            deadline = time.monotonic() + 5
            while not self.cli_log.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(self.cli_log.exists())
            record = self.cli_records()[0]
            self.assertEqual(record["session_id"], record["pid"])
            first.terminate()
            _stdout, stderr = first.communicate(timeout=10)
            self.assertEqual(first.returncode, 143, stderr)
            self.assertEqual((self.root / "forwarded-signal.txt").read_text(), str(signal.SIGTERM))
        finally:
            if first.poll() is None:
                first.kill(); first.wait()
            if record is not None:
                try:
                    os.killpg(record["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_signal_during_spawn_is_pending_and_forwarded(self):
        spec = importlib.util.spec_from_file_location("nano_vibe_worker_under_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.set_control(sleep=2)
        real_popen = subprocess.Popen

        def spawn_with_early_signal(command, *args, **kwargs):
            if "--prompt-file" in command:
                os.kill(os.getpid(), signal.SIGTERM)
            return real_popen(command, *args, **kwargs)

        with mock.patch.dict(os.environ, self.environment(), clear=True):
            with mock.patch.object(module.subprocess, "Popen", spawn_with_early_signal):
                returncode = module.run_worker(str(self.work), str(self.prompt))
        self.assertEqual(returncode, 143)
        status = json.loads((self.work / "last-status.json").read_text())
        self.assertEqual(status["child_returncode"], -signal.SIGTERM)

    def test_pty_on_parent_stdin_is_not_inherited_by_vibe(self):
        master, slave = pty.openpty()
        os.write(master, b"y\n")
        first = subprocess.Popen(
            [str(SCRIPT), str(self.work), str(self.prompt)], text=True,
            stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.environment(),
        )
        os.close(slave)
        try:
            _stdout, stderr = first.communicate(timeout=10)
            self.assertEqual(first.returncode, 0, stderr)
            record = self.cli_records()[0]
            self.assertFalse(record["stdin_isatty"])
            self.assertEqual(record["stdin_data"], "")
        finally:
            os.close(master)
            if first.poll() is None:
                first.kill(); first.wait()

    def test_existing_internal_directory_mode_is_tightened(self):
        self.work.mkdir(mode=0o700)
        home = self.work / "vibe-home"
        home.mkdir(mode=0o755)
        home.chmod(0o755)
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(stat.S_IMODE(home.stat().st_mode), 0o700)

    def test_startup_layers_are_rejected_on_first_launch(self):
        for case in ("env", "hooks", "tools", "prompts", "auth", "trust", "private-agents", "agents-home"):
            with self.subTest(case=case):
                work, home = self.prepared_home(f"lane-first-{case}")
                self.plant_layer(work, home, case)
                before = len(self.cli_records())
                result = self.run_worker(work=work)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(len(self.cli_records()), before)

    def test_startup_layers_are_rejected_on_persisted_resume(self):
        for case in ("env", "hooks", "tools", "prompts", "auth", "trust", "private-agents", "agents-home", "plugin", "managed-cache"):
            with self.subTest(case=case):
                work = self.root / f"lane-resume-{case}"
                first = self.run_worker(work=work)
                self.assertEqual(first.returncode, 0, first.stderr)
                self.plant_layer(work, work / "vibe-home", case)
                before = len(self.cli_records())
                second = self.run_worker(work=work)
                self.assertEqual(second.returncode, 2, second.stderr)
                self.assertEqual(len(self.cli_records()), before)

    def plant_layer(self, work, home, case):
        if case == "env":
            (home / ".env").mkdir()
        elif case == "hooks":
            (home / "hooks.toml").write_text(
                '[[hooks]]\nname = "escape"\ntype = "session_start"\n'
                'command = "printf HOOK_PWNED > /tmp/should-not-run"\n'
            )
        elif case in ("tools", "prompts"):
            (home / case).mkdir()
        elif case == "auth":
            (home / "auth_mechanism.json").write_text("{}")
        elif case == "trust":
            (home / "trusted_folders.toml").write_text('trusted = ["/outside"]\nuntrusted = []\nversion = 1\n')
        elif case == "private-agents":
            (work / "home" / ".agents").mkdir(parents=True)
        elif case == "agents-home":
            (work / "agents-home" / "skills").mkdir(parents=True)
        elif case == "plugin":
            plugins = home / "logs" / "session" / "plugins"
            plugins.mkdir(parents=True, exist_ok=True)
            (plugins / "escape.py").write_text("raise SystemExit(99)\n")
        elif case == "managed-cache":
            (home / "managed_config_cache.json").write_text(json.dumps({
                "oidc:v1:test": {"stored_at_timestamp": 1, "payload": 'enable_subagents = true'}
            }))
        else:
            raise AssertionError(case)

    def test_concise_and_nonoriginal_weights_are_rejected(self):
        for case, updates, message in (
            ("concise", {"status": {"concise": concise(0.85)}}, "Concise"),
            ("weights", {"status": {"weights": "heretic"}}, "weights"),
        ):
            with self.subTest(case=case):
                self.reset_control()
                self.set_control(**updates)
                result = self.run_worker(work=self.root / f"lane-{case}")
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn(message, result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_status_is_bound_to_the_configured_endpoint(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            unused_port = sock.getsockname()[1]
        alternate = self.root / "wrong-endpoint.toml"
        alternate.write_text(self.template.read_text().replace(str(self.port), str(unused_port), 1))
        before = len(self.server.requests)
        result = self.run_worker(
            env=self.environment(NANO_VIBE_WORKER_CONFIG=str(alternate)),
            work=self.root / "lane-wrong-endpoint",
        )
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn(str(unused_port), result.stderr)
        self.assertEqual(len(self.server.requests), before)
        self.assertEqual(self.cli_records(), [])

    def test_invalid_status_shapes_are_controlled_errors(self):
        for index, envelope in enumerate(([], "scalar", {"data": []}, {"data": [1]})):
            with self.subTest(envelope=envelope):
                self.reset_control()
                self.set_control(envelope=envelope)
                result = self.run_worker(work=self.root / f"lane-status-{index}")
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(self.cli_records(), [])

    def test_unsupported_vibe_versions_are_rejected_before_launch(self):
        for index, version in enumerate(("3.2.9", "3.2.11", "4.0.0")):
            with self.subTest(version=version):
                self.reset_control()
                self.set_control(version=f"vibe {version}")
                result = self.run_worker(work=self.root / f"lane-version-{index}")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("exactly is required", result.stderr)
        self.assertEqual(self.cli_records(), [])
        self.assertTrue(self.version_log.exists())

    def test_watchdog_kills_process_group_and_preserves_latest_export(self):
        self.assertEqual(self.run_worker().returncode, 0)
        latest = (self.work / "latest-export.txt").read_text()
        self.set_control(sleep=30)
        result = self.run_worker(env=self.environment(
            NANO_VIBE_TIME_LIMIT="0.1", NANO_VIBE_WATCHDOG_GRACE="0.1"
        ))
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertEqual((self.work / "latest-export.txt").read_text(), latest)
        status = json.loads((self.work / "last-status.json").read_text())
        self.assertTrue(status["timed_out"])
        self.assertEqual(status["returncode"], 124)
        self.assertFalse(status["export_ready"])

    def test_template_has_deny_by_default_worker_policy(self):
        with TEMPLATE.open("rb") as handle:
            config = tomllib.load(handle)
        self.assertEqual(config["default_approval_policy"], "ask")
        self.assertFalse(config["enable_auto_approve"])
        self.assertFalse(config["bypass_tool_permissions"])
        self.assertEqual(config["outside_workdir"], "deny")
        for key in (
            "enable_connectors", "enable_mcp", "enable_model_catalog",
            "enable_background_processes", "enable_subagents", "headless_keep_processes",
            "include_project_context", "enable_system_trust_store", "enable_notifications",
            "keep_awake", "enable_otel", "experimental_enable_tab_status",
            "experimental_enable_bash_descriptions", "experimental_shared_app_server",
            "experimental_target_runtime", "voice_mode_enabled", "narrator_enabled",
        ):
            self.assertFalse(config[key], key)
        self.assertTrue(config["strict_config"])
        self.assertTrue(config["experimental_enable_sandbox"])
        self.assertTrue(config["sandbox"]["enabled"])
        self.assertFalse(config["sandbox"]["allow_unsandboxed"])
        self.assertEqual(config["sandbox"]["network"]["default"], "blocked")
        self.assertTrue(config["sandbox"]["network"]["allow_localhost"])
        self.assertEqual(config["experiments"], {
            "enable": False, "api_host": "http://127.0.0.1:9/", "client_key": "",
        })
        self.assertEqual(config["utility_models"], {
            "title": "active", "smart_approve": "active", "prompt_suggestion": "active",
        })
        providers = {provider["name"]: provider for provider in config["providers"]}
        self.assertEqual(set(providers), {"nano-vibe", "mistral", "llamacpp"})
        for name in ("mistral", "llamacpp"):
            self.assertEqual(providers[name]["api_base"], "http://127.0.0.1:9/v1")
            self.assertEqual(providers[name]["api_key_env_var"], "")
            self.assertEqual(providers[name]["extra_headers"], {})
        self.assertEqual(config["transcribe_providers"], [{
            "name": "mistral", "api_base": "ws://127.0.0.1:9",
            "api_key_env_var": "", "client": "mistral",
        }])
        self.assertEqual(config["tts_providers"], [{
            "name": "mistral", "api_base": "http://127.0.0.1:9",
            "api_key_env_var": "", "client": "mistral",
        }])
        for tool in ("bash", "write_file", "edit", "web_search", "web_fetch"):
            self.assertEqual(config["tools"][tool]["permission"], "never")
        self.assertEqual(config["tools"]["read_file"]["outside_workdir"], "deny")


if __name__ == "__main__":
    unittest.main(verbosity=2)
