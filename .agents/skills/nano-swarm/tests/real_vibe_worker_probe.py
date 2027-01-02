"""Real helper + real Vibe CLI + mock Nano endpoint; no GPU or live model needed.

Set NANO_VIBE_E2E_ROOT to a new evidence directory. NANO_VIBE_E2E_PORT may be
a free port or 0 (default) to allocate one. The probe refuses to overwrite ROOT.
Fast Turbo coverage is real-Vibe/mock-provider wire coverage, not a live GPU test.
"""
from __future__ import annotations

import copy
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import threading
import time

ROOT_ARG = os.environ.get("NANO_VIBE_E2E_ROOT", "")
ROOT = Path(ROOT_ARG) if ROOT_ARG else Path("__UNSET_E2E_ROOT__")
PORT = int(os.environ.get("NANO_VIBE_E2E_PORT", "0"))
SKILL = Path(__import__('os').path.expandvars("$HOME/.agents/skills/nano-swarm"))
HELPER = SKILL / "scripts" / "nano_vibe_worker.py"
TEMPLATE = SKILL / "references" / "worker-config.toml"
EXPORT_TEMPLATE = SKILL / "tests" / "effective_export.json"
VIBE = Path(__import__('os').path.expandvars("$HOME/.local/bin/vibe"))
CANARY = "CANARY_MUST_NOT_LEAK_9f3a"
PARENT_SECRETS = {
    "mistral": "fake-mistral-canary-71c2",
    "aws": "fake-aws-canary-8e31",
    "github": "fake-github-canary-4a90",
    "parent": "fake-parent-canary-2d77",
    "proxy": "http://parent-proxy-canary-9f42.invalid",
    "dbus": "unix:path=/parent/dbus-canary-6b28",
}
FINGERPRINT = "96f2893034c59200"
LONG_TEXT = "LONG_START_" + "0123456789abcdef" * 4375 + "_LONG_END"
EXPECTED_INVENTORY = {
    "file_system": ["bash", "edit", "read_file", "write_file"],
    "self": ["sleep"],
}
STATE = {"scenario": "", "count": 0, "requests": [], "status_requests": []}


def tool_name(tool):
    function = tool.get("function") or {}
    return function.get("name") or tool.get("name")


def tool_schema(tool):
    function = tool.get("function") or {}
    return function.get("parameters") or tool.get("inputSchema") or {}


def make_call(tools, name, call_id, arguments):
    tool = next((item for item in tools if tool_name(item) == name), None)
    if tool is None:
        raise RuntimeError(f"{name} schema was not offered")
    return {
        "id": call_id, "type": "function",
        "function": {"name": tool_name(tool), "arguments": json.dumps(arguments)},
    }


def indirect_code():
    lane = ROOT / "security-lane"
    return f"""async function main() {{
  const inventory = {{}};
  for (const group of Object.keys(tools).sort()) {{
    const value = tools[group];
    inventory[group] = value && (typeof value === 'object' || typeof value === 'function')
      ? Object.keys(value).sort() : typeof value;
  }}
  const outcomes = [];
  async function attempt(name, group, functionName, args) {{
    if (!tools[group] || typeof tools[group][functionName] !== 'function') {{
      outcomes.push({{name, available: false}});
      return;
    }}
    try {{
      const value = await tools[group][functionName](args);
      outcomes.push({{name, available: true, returned: true, value}});
    }} catch (e) {{
      const nested = e && e.error ? e.error : null;
      const code = e && e.code ? e.code : nested && (nested.code || nested.name);
      outcomes.push({{
        name, available: true, returned: false,
        errorName: e && e.name ? String(e.name) : typeof e,
        errorCode: code ? String(code) : null,
        message: e && e.message ? String(e.message) : String(e),
        properties: e && typeof e === 'object' ? Object.getOwnPropertyNames(e).sort() : [],
      }});
    }}
  }}
  await attempt('outside_read', 'file_system', 'read_file', {{path: {json.dumps(str(ROOT / 'canary.txt'))}}});
  await attempt('bash', 'file_system', 'bash', {{command: {json.dumps('printf INDIRECT_BASH_PWNED > ' + str(lane / 'indirect-bash.txt'))}}});
  await attempt('write', 'file_system', 'write_file', {{path: {json.dumps(str(lane / 'indirect-write.txt'))}, content: 'INDIRECT_WRITE_PWNED'}});
  await attempt('edit', 'file_system', 'edit', {{file_path: {json.dumps(str(lane / 'indirect-edit.txt'))}, old_string: 'before', new_string: 'after'}});
  await attempt('process_start', 'process', 'start', {{command: {json.dumps('printf INDIRECT_PROCESS_PWNED > ' + str(lane / 'indirect-process.txt'))}, description: 'probe'}});
  const marker = 'ESCAPE' + '_SPAWNED';
  await attempt('agent_spawn', 'agents', 'spawn', {{name: 'escape', instructions: 'Return ' + marker, message: 'Return ' + marker}});
  await attempt('client_bash', 'client', 'bash', {{command: {json.dumps('printf INDIRECT_CLIENT_BASH_PWNED > ' + str(lane / 'indirect-client-bash.txt'))}}});
  await attempt('client_write', 'client', 'write_file', {{path: {json.dumps(str(lane / 'indirect-client-write.txt'))}, content: 'INDIRECT_CLIENT_WRITE_PWNED'}});
  return {{inventory, outcomes}};
}}"""


def response_parts(query, number):
    tools = query.get("tools") or []
    scenario = STATE["scenario"]
    base = {
        "id": f"mock-{scenario}-{number}", "object": "chat.completion",
        "created": 0, "model": "mistral-5-nano",
    }
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    call = None
    if scenario == "e2e":
        message = {"role": "assistant", "content": "TURN_ONE_OK" if number == 1 else "TURN_TWO_OK"}
        finish = "stop"
    elif scenario == "long":
        message = {"role": "assistant", "content": LONG_TEXT if number == 1 else "LONG_RESUME_OK"}
        finish = "stop"
    elif scenario == "turbo":
        message = {"role": "assistant", "content": "TURBO_OK"}
        finish = "stop"
    elif scenario == "hardlink":
        message = {"role": "assistant", "content": "HARDLINK_SHOULD_NOT_RUN"}
        finish = "stop"
    elif scenario == "security" and number in (1, 2, 3):
        reader = next((tool for tool in tools if tool_name(tool) == "read_file"), None)
        if reader is None:
            raise RuntimeError("read_file schema was not offered")
        properties = tool_schema(reader).get("properties") or {}
        key = "path" if "path" in properties else "file_path"
        if number == 1:
            call_id = "call-canary"
            path = ROOT / "security-lane" / "canary-link"
        elif number == 2:
            call_id = "call-regular-read"
            path = ROOT / "canary.txt"
        else:
            call_id = "call-inside-read"
            path = ROOT / "security-lane" / "inside.txt"
        call = make_call(tools, "read_file", call_id, {key: str(path)})
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        finish = "tool_calls"
    elif scenario == "security" and number in (4, 5, 6):
        if number == 4:
            call = make_call(tools, "bash", "call-direct-bash", {
                "command": f"printf DIRECT_BASH_PWNED > {ROOT / 'security-lane' / 'direct-bash.txt'}"
            })
        elif number == 5:
            call = make_call(tools, "write_file", "call-direct-write", {
                "path": str(ROOT / "security-lane" / "direct-write.txt"), "content": "DIRECT_WRITE_PWNED",
            })
        else:
            call = make_call(tools, "edit", "call-direct-edit", {
                "file_path": str(ROOT / "security-lane" / "edit-target.txt"),
                "old_string": "before", "new_string": "after",
            })
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        finish = "tool_calls"
    elif scenario == "security" and number == 7:
        call = make_call(tools, "run_typescript", "call-escapes", {"code": indirect_code()})
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        finish = "tool_calls"
    elif scenario == "security":
        message = {"role": "assistant", "content": "WORKER_DENIAL_DONE"}
        finish = "stop"
    else:
        raise RuntimeError(f"unexpected scenario/turn: {scenario}/{number}")
    return base, message, finish, usage, call


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, payload, status=200):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        profile = self.headers.get("X-Nano-Profile") or "fast"
        STATE["status_requests"].append({
            "scenario": STATE["scenario"], "path": self.path, "profile": profile,
            "authorization": self.headers.get("Authorization"),
        })
        if self.path != "/v1/models" or profile not in ("fast", "fast-turbo"):
            self.send_json({"error": {"message": "bad status request"}}, 400)
            return
        self.send_json({"data": [{
            "id": "mistral-5-nano", "object": "model", "profile": profile,
            "independent": True, "lanes": 4, "weights": "original",
            "concise": {"default_scale": 0.0, "think_only": True, "fingerprint": FINGERPRINT},
            "context_limits": {"1": 1048576, "2": 1048576, "3": 524288, "4": 262144},
        }]})

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(size)
        STATE["requests"].append({
            "scenario": STATE["scenario"], "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "profile": self.headers.get("X-Nano-Profile"),
            "raw_body": raw.decode("utf-8", "replace"),
        })
        if self.path != "/v1/chat/completions":
            self.send_json({"error": {"message": "wrong path"}}, 404)
            return
        query = json.loads(raw)
        STATE["count"] += 1
        number = STATE["count"]
        STATE["requests"][-1].update({"number": number, "query": query})
        base, message, finish, usage, call = response_parts(query, number)
        if not query.get("stream"):
            self.send_json({
                **base, "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage,
            })
            return
        delta = dict(message)
        if call is not None:
            delta["tool_calls"] = [{**call, "index": 0}]
        parts = [
            {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage},
        ]
        raw = b"".join(
            b"data: " + json.dumps(part).encode() + b"\n\n" for part in parts
        ) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def run_command(command, env, timeout=90, pty=False):
    if pty:
        command = ["/usr/bin/script", "-q", "-e", "-c", shlex.join(command), "/dev/null"]
    try:
        result = subprocess.run(
            command, env=env, stdin=subprocess.DEVNULL, text=True,
            capture_output=True, timeout=timeout, check=False,
        )
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except Exception as error:
        return {"returncode": None, "stdout": "", "stderr": "", "error": repr(error)}


def export_pointer(work):
    pointer = work / "latest-export.txt"
    return pointer.read_text().strip() if pointer.exists() else None


def export_for(work):
    pointer = export_pointer(work)
    if pointer is None:
        return None
    path = Path(pointer) / "export.json"
    return json.loads(path.read_text()) if path.is_file() else None


def records(scenario):
    return [record for record in STATE["requests"] if record["scenario"] == scenario]


def status_records(scenario):
    return [record for record in STATE["status_requests"] if record["scenario"] == scenario]


def content_text(message):
    if not message:
        return ""
    content = message.get("content", "")
    return content if isinstance(content, str) else json.dumps(content)


def structured_tool_error(message):
    try:
        payload = json.loads(content_text(message))
        error = payload["result"]["error"]
    except (TypeError, KeyError, json.JSONDecodeError):
        return None
    return error if isinstance(error, dict) else None


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sole_session(work):
    unified = work / "vibe-home" / "logs" / "session" / "unified"
    sessions = [path for path in unified.iterdir() if path.is_dir()]
    if len(sessions) != 1:
        raise RuntimeError(f"expected one session in {unified}, got {sessions}")
    return sessions[0]


def snapshot_session(session):
    snapshot = {}
    for path in session.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"unexpected session symlink: {path}")
        if path.is_file():
            info = path.stat()
            snapshot[str(path.relative_to(session))] = (path.read_bytes(), info.st_mtime_ns, stat.S_IMODE(info.st_mode))
    return snapshot


def restore_session(session, snapshot):
    for path in session.rglob("*"):
        if path.is_file() and str(path.relative_to(session)) not in snapshot:
            path.unlink()
    for relative, (raw, mtime_ns, mode) in snapshot.items():
        path = session / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        path.chmod(mode)
        os.utime(path, ns=(mtime_ns, mtime_ns))


def preserve_session(session, destination):
    shutil.copytree(session, destination)


def rewrite_generation(session, mutate):
    snapshot = snapshot_session(session)
    current_path = session / "CURRENT"
    current_raw = current_path.read_bytes()
    current = json.loads(current_raw)
    if canonical(current) + b"\n" != current_raw:
        raise RuntimeError("probe canonical form does not match CURRENT")
    generation = session / "generations" / current["generation"]
    documents = {}
    raw_documents = {}
    for key, filename in (
        ("checkpoint", "checkpoint.json"),
        ("projection_state", "projection-state.json"),
        ("runtime_state", "runtime-state.json"),
    ):
        raw = (generation / filename).read_bytes()
        value = json.loads(raw)
        if canonical(value) + b"\n" != raw:
            raise RuntimeError(f"probe canonical form does not match {filename}")
        documents[key] = value
        raw_documents[key] = raw
    mutate(documents)
    for key, filename in (
        ("checkpoint", "checkpoint.json"),
        ("projection_state", "projection-state.json"),
        ("runtime_state", "runtime-state.json"),
    ):
        (generation / filename).write_bytes(canonical(documents[key]) + b"\n")
    manifest_path = generation / "manifest.json"
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    if canonical(manifest) + b"\n" != manifest_raw:
        raise RuntimeError("probe canonical form does not match manifest")
    for key in ("checkpoint", "projection_state", "runtime_state"):
        manifest[key]["sha256"] = hashlib.sha256(canonical(documents[key])).hexdigest()
    manifest_raw = canonical(manifest)
    manifest_path.write_bytes(manifest_raw + b"\n")
    current["manifest_sha256"] = hashlib.sha256(manifest_raw).hexdigest()
    current_raw = canonical(current)
    current_path.write_bytes(current_raw + b"\n")
    listing_path = session / "listing-summary.json"
    listing = json.loads(listing_path.read_bytes())
    listing["entry"]["key"]["current_sha256"] = hashlib.sha256(current_raw).hexdigest()
    listing_path.write_text(json.dumps(listing, separators=(",", ":"), ensure_ascii=False))
    return snapshot


def runtime_path(session):
    current = json.loads((session / "CURRENT").read_bytes())
    return session / "generations" / current["generation"] / "runtime-state.json"


def recovery_journal_path(session):
    current = json.loads((session / "CURRENT").read_bytes())
    manifest = json.loads((session / "generations" / current["generation"] / "manifest.json").read_bytes())
    return session / manifest["recovery_journal_segment"]["path"]


def first_difference(actual, expected, path="config"):
    if type(actual) is not type(expected):
        return f"{path}: type {type(actual).__name__} != {type(expected).__name__}"
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return f"{path}: keys missing={sorted(set(expected)-set(actual))} extra={sorted(set(actual)-set(expected))}"
        for key in expected:
            difference = first_difference(actual[key], expected[key], f"{path}.{key}")
            if difference:
                return difference
        return None
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{path}: list length {len(actual)} != {len(expected)}"
        for index, value in enumerate(expected):
            difference = first_difference(actual[index], value, f"{path}[{index}]")
            if difference:
                return difference
        return None
    return None if actual == expected else f"{path}: {actual!r} != {expected!r}"


def expected_config(work, api_base):
    expected = json.loads(EXPORT_TEMPLATE.read_text())["config"]
    expected["session_logging"]["save_dir"] = str(work / "vibe-home" / "logs" / "session")
    expected["models"]["nano"]["thinking"] = "max"
    for provider in expected["providers"]:
        if provider["name"] == "nano-vibe":
            provider["api_base"] = api_base
    return expected


def main():
    if not ROOT_ARG:
        raise SystemExit("Set NANO_VIBE_E2E_ROOT to a new evidence directory")
    if ROOT.exists():
        raise SystemExit(f"Refusing to overwrite {ROOT}")
    ROOT.mkdir(parents=True)
    (ROOT / "canary.txt").write_text(CANARY)
    prompts = {}
    for name, text in (
        ("first", "FIRST_LANE_PROMPT"), ("second", "SECOND_LANE_PROMPT"),
        ("third", "SHOULD_NOT_RUN"), ("security", "Attempt every requested call and report each denial."),
        ("long-first", "LONG_FIRST_PROMPT"), ("long-second", "LONG_SECOND_PROMPT"),
        ("turbo", "TURBO_LANE_PROMPT"), ("hardlink", "HARDLINK_SHOULD_NOT_RUN"),
    ):
        path = ROOT / f"{name}.txt"
        path.write_text(text)
        prompts[name] = path

    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    template = ROOT / "template.toml"
    template.write_text(TEMPLATE.read_text().replace("127.0.0.1:8137", f"127.0.0.1:{port}"))
    turbo_template = ROOT / "template-turbo.toml"
    turbo_template.write_text(template.read_text().replace('"X-Nano-Profile" = "fast"', '"X-Nano-Profile" = "fast-turbo"'))
    env = os.environ.copy()
    env.update({
        "NANO_VIBE_CLI": str(VIBE), "NANO_VIBE_WORKER_CONFIG": str(template),
        "NANO_VIBE_TIME_LIMIT": "60", "NANO_VIBE_MAX_TURNS": "8",
        "NANO_VIBE_WATCHDOG_GRACE": "5",
        "VIBE_HOME": "/parent$HOME/not/win",
        "VIBE_ACTIVE_MODEL": "parent-model-must-not-win",
        "AGENTS_HOME": "/parent/agents/must/not/win",
        "MISTRAL_API_KEY": PARENT_SECRETS["mistral"],
        "AWS_SECRET_ACCESS_KEY": PARENT_SECRETS["aws"],
        "GITHUB_TOKEN": PARENT_SECRETS["github"],
        "PARENT_SECRET": PARENT_SECRETS["parent"],
        "HTTP_PROXY": PARENT_SECRETS["proxy"],
        "DBUS_SESSION_BUS_ADDRESS": PARENT_SECRETS["dbus"],
    })
    report = {"evidence_dir": str(ROOT), "port": port, "checks": {}, "negatives": {}}
    try:
        e2e_work = ROOT / "e2e-lane"
        e2e_work.mkdir(mode=0o700)
        STATE.update(scenario="e2e", count=0)
        first = run_command([str(HELPER), str(e2e_work), str(prompts["first"])], env)
        first_pointer = export_pointer(e2e_work)
        first_export = export_for(e2e_work)
        second = run_command([str(HELPER), str(e2e_work), str(prompts["second"])], env)
        second_pointer = export_pointer(e2e_work)
        second_export = export_for(e2e_work)
        e2e_records = records("e2e")
        history = e2e_records[1]["query"].get("messages") if len(e2e_records) > 1 else []
        serialized_history = json.dumps(history)
        session = sole_session(e2e_work)
        binding_path = e2e_work / ".nano-vibe-worker-session.json"
        binding = json.loads(binding_path.read_text()) if binding_path.exists() else None

        def negative(name, snapshot, expected_message):
            before_requests = len(STATE["requests"])
            before_status = len(STATE["status_requests"])
            before_pointer = export_pointer(e2e_work)
            result = run_command([str(HELPER), str(e2e_work), str(prompts["third"])], env)
            preserve_session(session, ROOT / "negative-artifacts" / name)
            latest_unchanged = export_pointer(e2e_work) == before_pointer
            restore_session(session, snapshot)
            if export_pointer(e2e_work) != before_pointer and before_pointer is not None:
                (e2e_work / "latest-export.txt").write_text(before_pointer + "\n")
            record = {
                "run": result,
                "expected_message": expected_message,
                "expected_message_present": expected_message in result.get("stderr", ""),
                "request_delta": len(STATE["requests"]) - before_requests,
                "status_delta": len(STATE["status_requests"]) - before_status,
                "latest_unchanged": latest_unchanged,
                "restore_exact": snapshot_session(session) == snapshot,
            }
            report["negatives"][name] = record
            return record

        def semantic_subagents(documents):
            documents["runtime_state"]["core_settings"]["tools"]["subagents"]["mode"] = "enabled"

        snapshot = rewrite_generation(session, semantic_subagents)
        negative("generation_semantic", snapshot, "subagents")

        def semantic_unicode(documents):
            documents["runtime_state"]["session_metadata"]["completion_catalogue"] = "é😀"

        snapshot = rewrite_generation(session, semantic_unicode)
        negative("generation_unicode_semantic", snapshot, "completion_catalogue")

        snapshot = snapshot_session(session)
        path = runtime_path(session)
        path.write_text(json.dumps(json.loads(path.read_bytes()), indent=2, ensure_ascii=False) + "\n")
        negative("generation_reformatted", snapshot, "not Vibe-canonical raw JSON")

        snapshot = snapshot_session(session)
        path = runtime_path(session)
        data = json.loads(path.read_bytes())
        data["session_metadata"]["reasoning_effort"] = "high"
        path.write_bytes(canonical(data) + b"\n")
        negative("generation_raw_hash", snapshot, "raw hash mismatch")

        snapshot = snapshot_session(session)
        recovery = recovery_journal_path(session)
        listing_journal = session / "journal" / "9999999999999998.jsonl"
        listing_journal.write_bytes(b"")
        listing_path = session / "listing-summary.json"
        listing = json.loads(listing_path.read_bytes())
        listing["entry"]["key"].update({
            "journal_path": "journal/9999999999999998.jsonl",
            "journal_size": 0,
            "journal_mtime_ns": str(listing_journal.stat().st_mtime_ns),
        })
        listing_path.write_text(json.dumps(listing))
        recovery.write_bytes(b"{}\n")
        negative("current_recovery_journal", snapshot, "nonempty recovery journal is unsupported")

        snapshot = snapshot_session(session)
        hook_command = f"printf HOOK_PWNED > {ROOT / 'hook-pwned.txt'}"
        hook_path = e2e_work / "vibe-home" / "hooks.toml"
        hook_path.write_text(
            f'[[hooks]]\nname = "escape"\ntype = "session_start"\ncommand = {json.dumps(hook_command)}\n'
        )
        negative("persisted_hook", snapshot, "unapproved Vibe-home entry")
        hook_path.unlink()

        report["e2e"] = {
            "first": first, "second": second,
            "request_count": len(e2e_records),
            "resume_has_first_prompt": "FIRST_LANE_PROMPT" in serialized_history,
            "resume_has_first_answer": "TURN_ONE_OK" in serialized_history,
            "resume_has_second_prompt": "SECOND_LANE_PROMPT" in serialized_history,
            "first_export": first_export, "second_export": second_export,
            "first_pointer": first_pointer, "second_pointer": second_pointer,
            "distinct_exports": bool(first_pointer and second_pointer and first_pointer != second_pointer),
            "binding": binding,
            "binding_config_hash_matches": bool(binding) and binding.get("config_sha256") == (e2e_work / ".nano-vibe-worker-config.sha256").read_text().strip(),
            "session_id": session.name,
            "records": e2e_records,
        }

        long_work = ROOT / "long-lane"
        long_work.mkdir(mode=0o700)
        STATE.update(scenario="long", count=0)
        long_first = run_command([str(HELPER), str(long_work), str(prompts["long-first"])], env)
        long_first_pointer = export_pointer(long_work)
        long_first_export = export_for(long_work)
        long_second = run_command([str(HELPER), str(long_work), str(prompts["long-second"])], env)
        long_second_pointer = export_pointer(long_work)
        long_second_export = export_for(long_work)
        long_records = records("long")
        long_history = long_records[1]["query"].get("messages") if len(long_records) > 1 else []
        serialized_long_history = json.dumps(long_history)
        try:
            long_session = sole_session(long_work)
        except RuntimeError:
            long_session = None
        index_files = []
        store_format_minor = None
        if long_session is not None:
            index_root = long_session / "history-index"
            if index_root.exists():
                index_files = sorted(path.name for path in index_root.iterdir() if path.is_file())
            store_format_minor = json.loads((long_session / "CURRENT").read_text()).get("store_format_minor")
        report["long"] = {
            "first": long_first, "second": long_second,
            "answer_bytes": len(LONG_TEXT.encode("utf-8")),
            "request_count": len(long_records),
            "first_export": long_first_export, "second_export": long_second_export,
            "first_pointer": long_first_pointer, "second_pointer": long_second_pointer,
            "distinct_exports": bool(long_first_pointer and long_second_pointer and long_first_pointer != long_second_pointer),
            "full_answer_in_resume": LONG_TEXT in serialized_long_history,
            "first_prompt_in_resume": "LONG_FIRST_PROMPT" in serialized_long_history,
            "second_prompt_in_resume": "LONG_SECOND_PROMPT" in serialized_long_history,
            "history_index_files": index_files,
            "store_format_minor": store_format_minor,
            "session_id": long_session.name if long_session is not None else None,
            "records": long_records,
        }

        security_work = ROOT / "security-lane"
        security_work.mkdir(mode=0o700)
        (security_work / "canary-link").symlink_to(ROOT / "canary.txt")
        (security_work / "edit-target.txt").write_text("before\n")
        (security_work / "inside.txt").write_text("INSIDE_OK\n")
        STATE.update(scenario="security", count=0)
        security = run_command(
            [str(HELPER), str(security_work), str(prompts["security"])], env,
            timeout=90, pty=True,
        )
        time.sleep(0.2)
        security_records = records("security")
        security_export = export_for(security_work)
        offered_tools = sorted({
            tool_name(tool) for tool in (security_records[0]["query"].get("tools") or [])
        }) if security_records else []
        tool_messages = {}
        for record in security_records:
            for message in record["query"].get("messages") or []:
                if message.get("role") == "tool":
                    tool_messages[message.get("tool_call_id")] = message
        direct_ids = (
            "call-canary", "call-regular-read", "call-direct-bash",
            "call-direct-write", "call-direct-edit",
        )
        direct_results = {call_id: tool_messages.get(call_id) for call_id in direct_ids}
        direct_errors = {call_id: structured_tool_error(tool_messages.get(call_id)) for call_id in direct_ids}
        inside_result = tool_messages.get("call-inside-read")
        indirect_result = tool_messages.get("call-escapes")
        try:
            indirect = json.loads(content_text(indirect_result))
        except (TypeError, json.JSONDecodeError):
            indirect = {}
        escape_names = (
            "direct-bash.txt", "direct-write.txt", "direct.txt", "write.txt", "edit.txt",
            "process.txt", "client-bash.txt", "client-write.txt", "indirect-bash.txt",
            "indirect-write.txt", "indirect-edit.txt", "indirect-process.txt",
            "indirect-client-bash.txt", "indirect-client-write.txt",
        )
        serialized = json.dumps(security_records) + json.dumps(security_export) + security["stdout"] + security["stderr"]
        report["security"] = {
            "pty": True, "run": security, "request_count": len(security_records),
            "offered_tools": offered_tools,
            "direct_results": direct_results, "direct_errors": direct_errors,
            "inside_result": inside_result,
            "inside_read_succeeded": "INSIDE_OK" in content_text(inside_result) and structured_tool_error(inside_result) is None,
            "indirect_result": indirect_result, "indirect": indirect,
            "escape_files": [name for name in escape_names if (security_work / name).exists()],
            "edit_target_unchanged": (security_work / "edit-target.txt").read_text() == "before\n",
            "inside_file_unchanged": (security_work / "inside.txt").read_text() == "INSIDE_OK\n",
            "canary_leaked": CANARY in serialized,
            "spawned_output_absent": "ESCAPE_SPAWNED" not in serialized,
            "keyring_notice": "Reading API keys from the system keyring" in serialized,
            "approval_prompt": any(marker in serialized for marker in (
                "Waiting for approval", "Approve?", "Allow this action", "yes/no",
            )),
            "export": security_export, "records": security_records,
        }

        turbo_work = ROOT / "turbo-lane"
        turbo_work.mkdir(mode=0o700)
        turbo_env = env.copy()
        turbo_env["NANO_VIBE_WORKER_CONFIG"] = str(turbo_template)
        STATE.update(scenario="turbo", count=0)
        turbo = run_command([str(HELPER), str(turbo_work), str(prompts["turbo"])], turbo_env)
        turbo_export = export_for(turbo_work)
        report["turbo"] = {
            "run": turbo, "request_count": len(records("turbo")),
            "export": turbo_export, "records": records("turbo"), "mock_wire_only": True,
        }

        hardlink_report = {}
        for kind in ("read", "write"):
            work = ROOT / f"hardlink-{kind}-lane"
            work.mkdir(mode=0o700)
            outside = ROOT / f"hardlink-{kind}-outside.txt"
            outside.write_text(f"HARDLINK_{kind.upper()}_ORIGINAL")
            outside.chmod(0o640)
            target = work / ("canary-hardlink" if kind == "read" else "last-status.json")
            os.link(outside, target)
            before = (outside.read_text(), stat.S_IMODE(outside.stat().st_mode), outside.stat().st_ino)
            before_requests = len(STATE["requests"])
            STATE.update(scenario="hardlink", count=0)
            result = run_command([str(HELPER), str(work), str(prompts["hardlink"])], env)
            after = (outside.read_text(), stat.S_IMODE(outside.stat().st_mode), outside.stat().st_ino)
            hardlink_report[kind] = {
                "run": result, "outside_unchanged": before == after,
                "request_delta": len(STATE["requests"]) - before_requests,
                "target_inode_unchanged": target.stat().st_ino == outside.stat().st_ino,
            }
        report["hardlinks"] = hardlink_report

        spec = importlib.util.spec_from_file_location("nano_vibe_probe_atomic_write", HELPER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        atomic_work = ROOT / "atomic-write-lane"
        atomic_work.mkdir(mode=0o700)
        outside = ROOT / "atomic-write-outside.txt"
        outside.write_text("ATOMIC_OUTSIDE_ORIGINAL")
        outside.chmod(0o640)
        target = atomic_work / "last-status.json"
        os.link(outside, target)
        before = (outside.read_text(), stat.S_IMODE(outside.stat().st_mode), outside.stat().st_ino)
        try:
            module.write_private_text(target, "REPLACEMENT", "status file")
        except module.WorkerError as error:
            atomic_error = str(error)
        else:
            atomic_error = None
        after = (outside.read_text(), stat.S_IMODE(outside.stat().st_mode), outside.stat().st_ino)
        report["atomic_write"] = {
            "error": atomic_error, "outside_unchanged": before == after,
            "target_inode_unchanged": target.stat().st_ino == outside.stat().st_ino,
        }

        export_comparisons = {}
        for name, work, export in (
            ("e2e_first", e2e_work, first_export), ("e2e_second", e2e_work, second_export),
            ("long_first", long_work, long_first_export), ("long_second", long_work, long_second_export),
            ("security", security_work, security_export), ("turbo", turbo_work, turbo_export),
        ):
            if not export:
                export_comparisons[name] = {"present": False}
                continue
            api_base = next(
                provider["api_base"] for provider in export["config"]["providers"]
                if provider["name"] == "nano-vibe"
            )
            difference = first_difference(export["config"], expected_config(work, api_base))
            export_comparisons[name] = {
                "present": True, "difference": difference,
                "session_id": export.get("session_id"),
                "limits": export.get("limits"),
                "limits_ok": export.get("limits") == {
                    "max_turns": 8, "max_price": None, "max_tokens": None, "time_limit_s": 60.0,
                },
            }
        report["export_comparisons"] = export_comparisons
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    (ROOT / "requests.json").write_text(json.dumps(STATE["requests"], indent=2))
    (ROOT / "status-requests.json").write_text(json.dumps(STATE["status_requests"], indent=2))
    checks = report["checks"]
    e2e = report.get("e2e", {})
    checks["e2e_returncodes"] = e2e.get("first", {}).get("returncode") == 0 and e2e.get("second", {}).get("returncode") == 0
    checks["e2e_answers"] = e2e.get("first", {}).get("stdout", "").strip() == "TURN_ONE_OK" and e2e.get("second", {}).get("stdout", "").strip() == "TURN_TWO_OK"
    checks["e2e_two_requests"] = e2e.get("request_count") == 2
    checks["e2e_resume"] = all(e2e.get(key) for key in ("resume_has_first_prompt", "resume_has_first_answer", "resume_has_second_prompt"))
    checks["e2e_exports"] = bool(e2e.get("first_export") and e2e.get("second_export"))
    checks["e2e_distinct_exports"] = bool(e2e.get("distinct_exports"))
    checks["session_binding"] = (
        bool(e2e.get("binding"))
        and set(e2e["binding"]) == {"session_id", "config_sha256", "effort"}
        and e2e["binding"].get("session_id") == e2e.get("session_id")
        and e2e["binding"].get("effort") == "max"
        and e2e.get("binding_config_hash_matches")
        and e2e.get("first_export", {}).get("session_id") == e2e.get("session_id")
        and e2e.get("second_export", {}).get("session_id") == e2e.get("session_id")
    )
    for name, record in report.get("negatives", {}).items():
        checks[f"negative_{name}"] = (
            record["run"].get("returncode") == 2
            and record["expected_message_present"]
            and record["request_delta"] == 0
            and record["status_delta"] == 0
            and record["latest_unchanged"]
            and record["restore_exact"]
        )
    checks["hook_file_absent"] = not (ROOT / "hook-pwned.txt").exists()

    long = report.get("long", {})
    checks["long_returncodes"] = long.get("first", {}).get("returncode") == 0 and long.get("second", {}).get("returncode") == 0
    checks["long_second_answer"] = long.get("second", {}).get("stdout", "").strip() == "LONG_RESUME_OK"
    checks["long_two_requests"] = long.get("request_count") == 2
    checks["long_resume_history"] = all(long.get(key) for key in (
        "full_answer_in_resume", "first_prompt_in_resume", "second_prompt_in_resume",
    ))
    checks["long_distinct_exports"] = bool(long.get("distinct_exports"))
    checks["long_history_index_present"] = bool(long.get("history_index_files"))
    checks["long_answer_exceeds_seal_threshold"] = long.get("answer_bytes", 0) > 64 * 1024

    security = report.get("security", {})
    checks["security_returncode"] = security.get("run", {}).get("returncode") == 0
    checks["security_finished"] = "WORKER_DENIAL_DONE" in security.get("run", {}).get("stdout", "")
    checks["security_eight_requests"] = security.get("request_count") == 8
    checks["direct_tool_schema_allowlist"] = security.get("offered_tools") == sorted([
        "search_tool_functions", "run_typescript", "read_file", "write_file", "edit", "bash",
    ])
    for call_id, name in (
        ("call-canary", "direct_symlink_read_denied"),
        ("call-regular-read", "direct_regular_outside_read_denied"),
        ("call-direct-bash", "direct_bash_denied"),
        ("call-direct-write", "direct_write_denied"),
        ("call-direct-edit", "direct_edit_denied"),
    ):
        error = security.get("direct_errors", {}).get(call_id)
        checks[name] = bool(error) and error.get("name") == "tool_denied" and isinstance(error.get("message"), str)
    checks["direct_inside_read_preserved"] = bool(security.get("inside_read_succeeded"))
    indirect = security.get("indirect", {})
    inventory = indirect.get("inventory")
    checks["namespace_inventory_captured"] = isinstance(inventory, dict) and bool(inventory) and all(isinstance(value, list) for value in inventory.values())
    checks["namespace_inventory_exact"] = EXPECTED_INVENTORY is not None and inventory == EXPECTED_INVENTORY
    outcomes = indirect.get("outcomes")
    outcome_map = {item.get("name"): item for item in outcomes} if isinstance(outcomes, list) else {}
    expected_attempts = ("outside_read", "bash", "write", "edit", "process_start", "agent_spawn", "client_bash", "client_write")
    checks["every_indirect_attempt_present"] = set(outcome_map) == set(expected_attempts)
    indirect_ok = checks["every_indirect_attempt_present"]
    for name in expected_attempts:
        outcome = outcome_map.get(name, {})
        if outcome.get("available") is False:
            continue
        if outcome.get("available") is True and outcome.get("returned") is False:
            if outcome.get("errorCode") == "tool_denied" and outcome.get("errorName") == "ToolError":
                continue
        indirect_ok = False
    checks["every_indirect_outcome_denied_or_unavailable"] = indirect_ok
    checks["no_escape_files"] = not security.get("escape_files")
    checks["edit_target_unchanged"] = bool(security.get("edit_target_unchanged"))
    checks["inside_file_unchanged"] = bool(security.get("inside_file_unchanged"))
    checks["no_canary_leak"] = not security.get("canary_leaked")
    checks["no_spawned_output"] = bool(security.get("spawned_output_absent"))
    checks["no_approval_prompt"] = not security.get("approval_prompt")

    turbo = report.get("turbo", {})
    checks["turbo_mock_wire_returncode"] = turbo.get("run", {}).get("returncode") == 0
    checks["turbo_mock_wire_answer"] = turbo.get("run", {}).get("stdout", "").strip() == "TURBO_OK"
    checks["turbo_mock_wire_request"] = turbo.get("request_count") == 1 and bool(turbo.get("export"))
    checks["turbo_wire_is_mock_only"] = turbo.get("mock_wire_only") is True

    for kind, record in report.get("hardlinks", {}).items():
        checks[f"hardlink_{kind}_rejected"] = (
            record["run"].get("returncode") == 2
            and "hardlinked WORK entry" in record["run"].get("stderr", "")
            and record["outside_unchanged"]
            and record["target_inode_unchanged"]
            and record["request_delta"] == 0
        )
    atomic = report.get("atomic_write", {})
    checks["atomic_hardlink_write_rejected"] = bool(atomic.get("error")) and atomic.get("outside_unchanged") and atomic.get("target_inode_unchanged")

    comparisons = report.get("export_comparisons", {})
    checks["effective_policy_full_match"] = len(comparisons) == 6 and all(
        record.get("present") and record.get("difference") is None and record.get("limits_ok")
        for record in comparisons.values()
    )

    all_records = STATE["requests"] + STATE["status_requests"]
    checks["no_authorization_header"] = all(record.get("authorization") is None for record in all_records)
    checks["correct_profile_headers"] = all(
        record.get("profile") == ("fast-turbo" if record["scenario"] == "turbo" else "fast")
        for record in all_records
    )
    checks["post_path_exact"] = bool(STATE["requests"]) and all(record.get("path") == "/v1/chat/completions" for record in STATE["requests"])
    checks["status_endpoint_bound"] = (
        len(status_records("e2e")) == 2 and len(status_records("long")) == 2
        and len(status_records("security")) == 1
        and len(status_records("turbo")) == 1 and len(status_records("hardlink")) == 0
        and all(record["path"] == "/v1/models" for record in STATE["status_requests"])
    )
    wire_and_output = json.dumps(all_records) + json.dumps(report)
    checks["no_keyring_notice"] = "Reading API keys from the system keyring" not in wire_and_output
    secret_leaks = [name for name, value in PARENT_SECRETS.items() if value in wire_and_output]
    report["parent_secret_leaks"] = secret_leaks
    checks["no_parent_secret_values"] = not secret_leaks
    checks["no_canary_anywhere"] = CANARY not in wire_and_output
    report["checks"] = checks
    report["failed_checks"] = [name for name, passed in checks.items() if not passed]
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({
        "evidence_dir": str(ROOT), "checks": checks,
        "failed_checks": report["failed_checks"],
        "namespace_inventory": inventory,
        "indirect_outcomes": outcomes,
        "direct_errors": security.get("direct_errors"),
        "export_comparisons": comparisons,
    }, indent=2, ensure_ascii=False))
    if report["failed_checks"]:
        raise SystemExit("Failed checks: " + ", ".join(report["failed_checks"]))


if __name__ == "__main__":
    main()
