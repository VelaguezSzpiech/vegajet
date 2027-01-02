#!/usr/bin/env python3
"""pi-peer MCP server.

Exposes the local pi/OMP harness as a single MCP tool, so the Antigravity CLI
(agy) and its subagents can delegate self-contained work to a model from the
OpenCode Go subscription (DeepSeek by default). One MCP server, stdlib only.

The tool runs OMP headlessly:

    omp -p --model <provider/model> --cwd <dir> --session-dir <dedicated> [ -c ] <task>

with the *real* user HOME (agy starts MCP servers inside its profile HOME, and
OMP under that HOME would have no provider auth). A per-directory session dir
keeps continuations scoped to that worker directory, so `continue` resumes the
previous task for the same cwd and never some unrelated OMP session.

Protocol: MCP stdio, newline-delimited JSON-RPC (no Content-Length headers).
"""

import hashlib
import json
import os
import pwd
import subprocess
import sys

OMP = __import__('os').path.expandvars("$HOME/.bun/bin/omp")
REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir

MODELS = [
    "opencode-go/deepseek-v4.1-flash",
    "opencode-go/deepseek-v4-pro",
    "opencode-go/grok-4.7",
]

TOOL = {
    "name": "peer",
    "description": (
        "Delegate a self-contained task to the local pi harness (OMP) running a "
        "DeepSeek model from the OpenCode Go subscription, with full tools "
        "(read/edit/bash) in a working directory. Use it for a second opinion, "
        "an independent implementation, or a review that agy then verifies. "
        "Returns the worker's final answer as text. continue=true resumes that "
        "directory's previous worker session instead of starting a new one."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Complete, self-contained brief for the worker.",
            },
            "cwd": {
                "type": "string",
                "description": "Working directory for the worker (default /srv/dev/projects).",
            },
            "model": {
                "type": "string",
                "enum": MODELS,
                "description": "Worker model (default opencode-go/deepseek-v4.1-flash).",
            },
            "continue": {
                "type": "boolean",
                "description": "Resume the previous worker session in that cwd.",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": "Hard limit, 30-1800 (default 900).",
            },
        },
        "required": ["task"],
    },
}


def send(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def child_env():
    path = ":".join(
        [
            os.path.join(REAL_HOME, ".bun", "bin"),
            os.path.join(REAL_HOME, ".local", "bin"),
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ]
    )
    env = {
        "HOME": REAL_HOME,
        "PATH": path,
        "TERM": "dumb",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "XDG_CONFIG_HOME": os.path.join(REAL_HOME, ".config"),
        "XDG_DATA_HOME": os.path.join(REAL_HOME, ".local", "share"),
        "XDG_STATE_HOME": os.path.join(REAL_HOME, ".local", "state"),
        "XDG_CACHE_HOME": os.path.join(REAL_HOME, ".cache"),
    }
    return env


def worker_session_dir(cwd):
    digest = hashlib.sha1(cwd.encode("utf-8")).hexdigest()[:16]
    path = os.path.join(REAL_HOME, ".local", "state", "pi-peer", digest)
    os.makedirs(path, exist_ok=True)
    return path


def clean_output(text):
    lines = [ln for ln in text.splitlines() if ln.strip() != "Working..."]
    return "\n".join(lines).strip()


def run_peer(task, cwd, model, cont, timeout):
    cwd = os.path.abspath(os.path.expanduser(cwd or "/srv/dev/projects"))
    if not os.path.isdir(cwd):
        return "error: cwd does not exist: %s" % cwd, True
    if model not in MODELS:
        return "error: model must be one of %s" % ", ".join(MODELS), True
    timeout = max(30, min(int(timeout or 900), 1800))
    cmd = [
        OMP,
        "-p",
        "--model",
        model,
        "--cwd",
        cwd,
        "--session-dir",
        worker_session_dir(cwd),
    ]
    if cont:
        cmd.append("-c")
    cmd.append(task)
    try:
        proc = subprocess.run(
            cmd,
            env=child_env(),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "error: worker exceeded %ds and was stopped" % timeout, True
    except OSError as exc:
        return "error: could not start worker: %s" % exc, True
    out = clean_output(proc.stdout)
    if proc.returncode != 0:
        tail = clean_output(proc.stderr)[-4000:]
        return (
            "worker failed (exit %d) in %s\n--- stdout ---\n%s\n--- stderr ---\n%s"
            % (proc.returncode, cwd, out[-4000:], tail),
            True,
        )
    if not out:
        return "worker produced no output (exit 0)", False
    return out[-60000:], False


def handle(msg):
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "protocolVersion": params.get("protocolVersion", "2024-11-05"),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "pi-peer", "version": "0.1.0"},
        }
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "ping":
        return {}
    if method == "tools/call":
        args = params.get("arguments") or {}
        task = (args.get("task") or "").strip()
        if not task:
            return {
                "content": [{"type": "text", "text": "error: task is required"}],
                "isError": True,
            }
        text, is_error = run_peer(
            task,
            args.get("cwd"),
            args.get("model") or MODELS[0],
            bool(args.get("continue")),
            args.get("timeout_seconds"),
        )
        return {"content": [{"type": "text", "text": text}], "isError": is_error}
    if mid is None:
        return None  # notification
    raise LookupError("unknown method: %s" % method)


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        mid = msg.get("id")
        try:
            result = handle(msg)
        except LookupError as exc:
            if mid is not None:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": str(exc)}})
            continue
        except Exception as exc:  # never kill the server on a bad call
            if mid is not None:
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(exc)}})
            continue
        if mid is not None and result is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": result})


if __name__ == "__main__":
    main()
