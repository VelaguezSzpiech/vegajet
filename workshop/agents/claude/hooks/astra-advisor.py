#!/usr/bin/env python3
"""Astra advisor for Claude Code.

Modes
-----
  astra-advisor.py --hook
      Stop hook. Runs only when the current session has the advisor enabled
      (see --set astra). Reviews the last exchange with Codex gpt-6-astra at
      medium effort and blocks the stop with any concerns.

  astra-advisor.py --set astra|off|status [session-id]
      Enable/disable/report the advisor for one Claude Code session. Used by
      the /advisor command.

  astra-advisor.py --last [--transcript PATH] [focus ...]
      One-shot review of the newest transcript for this project. Used by /astra.

Everything fails open: errors and timeouts never break a session.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

MAX_TRANSCRIPT_BYTES = 2_000_000
MAX_TEXT = 6_000
CODEX_TIMEOUT_S = 150
MODEL = "gpt-6-astra"
EFFORT = "medium"

# Selectable reviewers: name -> (runner, model, effort label)
BACKENDS = {
    "astra": ("codex", "gpt-6-astra", "medium"),
    "fable": ("claude", "claude-fable-5-2", "default"),
}
DEFAULT_BACKEND = "astra"
CHILD_ENV = "ASTRA_ADVISOR_CHILD"

STATE_DIR = os.path.expanduser(os.path.join("~", ".claude", "astra-advisor"))

PROMPT = """You are Astra, a senior advisor reviewing the latest turn of another coding agent (Claude Code) working in {cwd}.

Do not redo the task and do not comment on style. Look only for high-value problems:
- correctness bugs or logic errors
- security or data-loss risks
- broken assumptions, missed requirements, or unsafe rollback
- architecture decisions that will obviously hurt later

Reply with exactly NONE if there is nothing important.
Otherwise reply with 1-4 short bullets, each starting with "CONCERN:", max 100 words total.
No preamble, no praise, no restating the task.
{focus}
<user_request>
{user_text}
</user_request>

<assistant_reply>
{assistant_text}
</assistant_reply>
"""


# --------------------------------------------------------------------------- #
# transcript / prompt helpers
# --------------------------------------------------------------------------- #
def read_hook_input() -> dict:
    try:
        raw = sys.stdin.read()
        return json.loads(raw) if raw.strip() else {}
    except Exception:
        return {}


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p)
    return ""


def transcript_exchange(path: str) -> tuple[str, str]:
    """Return (last user text, last assistant text) from a Claude transcript."""
    if not path or not os.path.isfile(path):
        return "", ""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - MAX_TRANSCRIPT_BYTES))
            data = fh.read().decode("utf-8", "replace")
    except Exception:
        return "", ""

    user_text = ""
    assistant_text = ""
    for line in data.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except Exception:
            continue
        if entry.get("isSidechain") or entry.get("isMeta"):
            continue
        message = entry.get("message") or {}
        role = message.get("role") or entry.get("type")
        text = text_of(message.get("content"))
        if not text:
            continue
        if role == "user":
            user_text = text
            assistant_text = ""
        elif role == "assistant":
            assistant_text = text
    return user_text.strip(), assistant_text.strip()


def project_transcript() -> str:
    """Newest transcript for the current working directory, if any."""
    cwd = os.getcwd()
    slug = cwd.replace(os.sep, "-")
    root = os.path.expanduser(os.path.join("~", ".claude", "projects"))
    candidates = glob.glob(os.path.join(root, slug, "*.jsonl"))
    if not candidates:
        candidates = glob.glob(os.path.join(root, glob.escape(slug) + "*", "*.jsonl"))
    if not candidates:
        return ""
    return max(candidates, key=lambda p: os.path.getmtime(p))


def find_codex() -> str:
    found = shutil.which("codex")
    if found:
        return found
    candidate = os.path.expanduser("~/.local/bin/codex")
    return candidate if os.path.isfile(candidate) else "codex"


def ask_astra(cwd: str, prompt: str) -> str:
    with tempfile.TemporaryDirectory(prefix="astra-advisor-") as tmp:
        out_path = os.path.join(tmp, "last.txt")
        cmd = [
            find_codex(),
            "exec",
            "--model",
            MODEL,
            "-c",
            f'model_reasoning_effort="{EFFORT}"',
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ephemeral",
            "--color",
            "never",
            "-C",
            cwd,
            "-o",
            out_path,
            "-",
        ]
        env = dict(os.environ)
        env.setdefault("NO_COLOR", "1")
        try:
            subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=CODEX_TIMEOUT_S,
                cwd=cwd,
                env=env,
            )
        except Exception as exc:
            log_error(f"codex call failed: {exc!r}")
            return ""
        try:
            with open(out_path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read().strip()
        except Exception:
            log_error("codex produced no output file")
            return ""


def find_claude() -> str:
    found = shutil.which("claude")
    if found:
        return found
    candidate = os.path.expanduser("~/.local/bin/claude")
    return candidate if os.path.isfile(candidate) else "claude"


def ask_claude(cwd: str, prompt: str, model: str) -> str:
    """Review via a non-interactive Claude Code call with no write/exec tools."""
    cmd = [
        find_claude(),
        "-p",
        "--model",
        model,
        "--output-format",
        "text",
        # Allowlist: only these built-in tools exist in the reviewer session.
        "--tools",
        "Read,Grep,Glob",
        "--allowedTools",
        "Read,Grep,Glob",
        # No MCP servers at all (no --mcp-config given).
        "--strict-mcp-config",
        # Ignore user/project settings (no hooks, no extra permissions) and
        # confine file tools to the working directory.
        "--restricted",
    ]
    env = dict(os.environ)
    env[CHILD_ENV] = "1"
    env.setdefault("NO_COLOR", "1")
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=CODEX_TIMEOUT_S,
            cwd=cwd,
            env=env,
        )
    except Exception as exc:
        log_error(f"claude call failed: {exc!r}")
        return ""
    if proc.returncode != 0:
        log_error(f"claude exit {proc.returncode}: {(proc.stderr or proc.stdout or '')[-1500:]}")
        return ""
    out = (proc.stdout or "").strip()
    if not out:
        log_error("claude returned empty output")
    return out


ERROR_LOG = os.path.join(STATE_DIR, "errors.log")


def log_error(msg: str) -> None:
    try:
        os.makedirs(STATE_DIR, mode=0o700, exist_ok=True)
        with open(ERROR_LOG, "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg.replace("\n", " | ") + "\n")
    except Exception:
        pass


def last_error() -> str:
    try:
        with open(ERROR_LOG, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().strip().splitlines()
        return lines[-1] if lines else ""
    except Exception:
        return ""


def ask_backend(backend: str, cwd: str, prompt: str) -> str:
    runner, model, _ = BACKENDS.get(backend, BACKENDS[DEFAULT_BACKEND])
    if runner == "claude":
        return ask_claude(cwd, prompt, model)
    return ask_astra(cwd, prompt)


def label(backend: str) -> str:
    _, model, effort = BACKENDS.get(backend, BACKENDS[DEFAULT_BACKEND])
    return f"{backend.capitalize()} advisor ({model}, {effort})"


def build_prompt(cwd: str, user_text: str, assistant_text: str, focus: str) -> str:
    focus_block = ""
    if focus.strip():
        focus_block = f"\nExtra focus from the user: {focus.strip()}\n"
    return PROMPT.format(
        cwd=cwd,
        focus=focus_block,
        user_text=(user_text or "(not available)")[:MAX_TEXT],
        assistant_text=assistant_text[:MAX_TEXT],
    )


def has_concern(reply: str) -> bool:
    upper = reply.upper().lstrip()
    return bool(reply) and not upper.startswith("NONE") and "CONCERN:" in upper


# --------------------------------------------------------------------------- #
# per-session enablement
# --------------------------------------------------------------------------- #
def marker_path(session_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", session_id)
    return os.path.join(STATE_DIR, safe + ".on")


def normalize_sid(raw: str) -> str:
    sid = (raw or "").strip()
    if not sid or "$" in sid or "{" in sid:
        return ""
    if not re.fullmatch(r"[A-Za-z0-9._-]{6,}", sid):
        return ""
    return sid


def resolve_sid(explicit: str) -> str:
    sid = normalize_sid(explicit)
    if sid:
        return sid
    transcript = project_transcript()
    if transcript:
        return os.path.splitext(os.path.basename(transcript))[0]
    return ""


def set_advisor(value: str, explicit_sid: str) -> int:
    value = (value or "").strip().lower()
    sid = resolve_sid(explicit_sid)
    if not sid:
        print("Advisor: could not determine this session; nothing changed.")
        return 0
    path = marker_path(sid)

    if value in ("on", "enable", "enabled", "start"):
        value = DEFAULT_BACKEND
    if value in BACKENDS:
        _, model, effort = BACKENDS[value]
        os.makedirs(STATE_DIR, mode=0o700, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "enabled": True,
                    "backend": value,
                    "model": model,
                    "effort": effort,
                    "enabled_at": int(time.time()),
                },
                fh,
            )
        print(f"Advisor enabled for this session: {value} ({model}, {effort} effort), every turn.")
        print("Disable with /advisor off.")
        return 0

    if value in ("off", "disable", "disabled", "stop", "none"):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        print("Advisor disabled for this session.")
        return 0

    if value in ("status", ""):
        if os.path.exists(path):
            print(f"Advisor is on for this session: {label(session_backend(sid))}.")
        else:
            print("Advisor is off for this session.")
        err = last_error()
        if err:
            print(f"Last advisor error: {err}")
            print(f"Full log: {ERROR_LOG}")
        return 0

    print("Usage: /advisor astra | /advisor fable | /advisor off | /advisor status")
    return 0


def session_backend(session_id: str) -> str:
    try:
        with open(marker_path(session_id), "r", encoding="utf-8") as fh:
            backend = json.load(fh).get("backend", DEFAULT_BACKEND)
    except Exception:
        return DEFAULT_BACKEND
    return backend if backend in BACKENDS else DEFAULT_BACKEND


def advisory_enabled(session_id: str) -> bool:
    sid = normalize_sid(session_id)
    return bool(sid) and os.path.exists(marker_path(sid))


# --------------------------------------------------------------------------- #
# modes
# --------------------------------------------------------------------------- #
def run_hook() -> int:
    hook = read_hook_input()

    # Never loop after our own block, and only run when opted in.
    if hook.get("stop_hook_active") or os.environ.get(CHILD_ENV):
        return 0
    if not advisory_enabled(hook.get("session_id", "")):
        return 0

    cwd = hook.get("cwd") or os.getcwd()
    user_text, assistant_text = transcript_exchange(hook.get("transcript_path", ""))
    assistant_text = assistant_text or (hook.get("last_assistant_message") or "").strip()
    if not assistant_text:
        return 0

    backend = session_backend(normalize_sid(hook.get("session_id", "")))
    reply = ask_backend(backend, cwd, build_prompt(cwd, user_text, assistant_text, ""))
    if not has_concern(reply):
        return 0

    reason = f"{label(backend)}:\n" + reply[:4_000]
    print(json.dumps({"decision": "block", "reason": reason}))
    return 0


def run_last(args: list[str]) -> int:
    cwd = os.getcwd()
    transcript = ""
    focus_parts: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--transcript" and i + 1 < len(args):
            transcript = args[i + 1]
            i += 2
            continue
        focus_parts.append(args[i])
        i += 1

    focus = " ".join(focus_parts).strip()
    transcript = transcript or project_transcript()
    if not transcript:
        print("Astra: no transcript found for this directory.")
        return 0

    user_text, assistant_text = transcript_exchange(transcript)
    if not assistant_text:
        print("Astra: the latest transcript has no assistant reply to review.")
        return 0

    reply = ask_astra(cwd, build_prompt(cwd, user_text, assistant_text, focus))
    if not reply:
        print("Astra: no answer (Codex call failed or timed out).")
        return 0
    if not has_concern(reply):
        print("Astra: no concerns.")
        return 0

    print(f"Astra advisor ({MODEL}, {EFFORT}):")
    print(reply)
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] == "--hook":
        return run_hook()
    if args and args[0] == "--last":
        return run_last(args[1:])
    if args and args[0] == "--set":
        value = args[1] if len(args) > 1 else ""
        sid = args[2] if len(args) > 2 else ""
        return set_advisor(value, sid)
    return run_last(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        sys.exit(0)
