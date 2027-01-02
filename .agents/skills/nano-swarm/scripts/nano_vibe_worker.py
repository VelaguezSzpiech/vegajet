#!/usr/bin/python3
"""Run one isolated Mistral 5 Nano worker through the real Vibe CLI.

Usage: nano-vibe-worker WORK_DIR PROMPT_FILE

The first call starts a session. Later calls with the same WORK_DIR resume its
latest helper-bound successful session with --continue. Each lane needs a
different WORK_DIR. A failed first run that created a session is not bound for
resume; use a fresh WORK_DIR before retrying. The launcher never starts a GPU
server and never reads .env* files.

Optional environment:
  NANO_VIBE_THINKING   low, high or max on a new session (default: max)
  NANO_VIBE_MAX_TURNS  positive integer (default: 4)
  NANO_VIBE_TIME_LIMIT positive seconds (default: 300)
  NANO_VIBE_WATCHDOG_GRACE positive seconds after that limit (default: 30)
  NANO_VIBE_WORKER_CONFIG  alternate worker TOML, e.g. a Fast Turbo copy
  NANO_VIBE_CLI        Vibe executable (default: ~/.local/bin/vibe)
"""
from __future__ import annotations

import fcntl
import hashlib
import http.client
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tomllib
from urllib.parse import urlsplit
import uuid

VIBE_SITE_PACKAGES = __import__('os').path.expandvars("$HOME/.local/share/uv/tools/mistral-vibe/lib/python3.14/site-packages")
if VIBE_SITE_PACKAGES not in sys.path:
    sys.path.insert(0, VIBE_SITE_PACKAGES)
try:
    import rfc8785
except ModuleNotFoundError:
    raise SystemExit("nano-vibe-worker: Mistral Vibe brings a package this needs; install Vibe with: uv tool install mistral-vibe")

SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = SKILL_ROOT / "references" / "worker-config.toml"
EFFECTIVE_EXPORT_TEMPLATE = SKILL_ROOT / "references" / "worker-effective-export.json"
DEFAULT_CLI = __import__('os').path.expandvars("$HOME/.local/bin/vibe")
PROFILES = {"fast", "fast-turbo"}
THINKING_LEVELS = ["low", "high", "max"]
CANONICAL_MODEL = "mistral-5-nano"
SUPPORTED_VIBE_VERSION = (3, 2, 10)
WATCHDOG_GRACE_SECONDS = 30.0
CONFIG_BINDING = ".nano-vibe-worker-config.sha256"
SESSION_BINDING = ".nano-vibe-worker-session.json"
MAX_JSON_BYTES = 64 << 20
CONCISE_FINGERPRINT = "96f2893034c59200"
CORE_SYSTEM_INSTRUCTIONS_SHA256 = "ddfc4a2bbb4981b4b53aafa7169989c9189d9925bdc36a7b05cff053a12b04ea"
COMPACTION_INSTRUCTIONS_SHA256 = "e623d28d69372ba7e4892f08f3ac3a3a90f511a05031d71a5827ae6870b75229"
SAFE_HOOK_BINDINGS = [{
    "id": "builtin:agents_md", "point": "post_tool_call", "order": 0,
    "selector": {"type": "always"},
}]


class WorkerError(Exception):
    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


def reject_env_path(path: Path) -> None:
    if any(part.startswith(".env") for part in path.parts):
        raise WorkerError(f"refusing to read an environment file: {path}")


def existing_file(path: Path, label: str) -> Path:
    reject_env_path(path)
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise WorkerError(f"{label} is not readable: {path}: {error}") from error
    reject_env_path(resolved)
    if not resolved.is_file():
        raise WorkerError(f"{label} is not a file: {resolved}")
    return resolved


def private_dir(path: Path, *, existing_must_be_private: bool = False) -> None:
    if path.is_symlink():
        raise WorkerError(f"refusing a symlinked worker directory: {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise WorkerError(f"not a private directory: {path}")
    mode = stat.S_IMODE(path.stat().st_mode)
    if existing_must_be_private and mode & 0o077:
        raise WorkerError(
            f"WORK must not be accessible by group/other (mode {mode:04o}); "
            f"run chmod 700 {path}"
        )
    if not existing_must_be_private:
        path.chmod(0o700)


def reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise WorkerError(f"refusing a symlinked {label}: {path}")


def regular_path(path: Path, label: str, *, directory: bool = False) -> None:
    try:
        info = path.lstat()
    except OSError as error:
        raise WorkerError(f"cannot inspect {label} {path}: {error}") from error
    mode = info.st_mode
    if stat.S_ISLNK(mode):
        raise WorkerError(f"refusing a symlinked {label}: {path}")
    if directory and not stat.S_ISDIR(mode):
        raise WorkerError(f"{label} is not a directory: {path}")
    if not directory and not stat.S_ISREG(mode):
        raise WorkerError(f"{label} is not a regular file: {path}")
    if not directory and info.st_nlink != 1:
        raise WorkerError(f"refusing a hardlinked {label}: {path}")


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"nonfinite JSON number is forbidden: {value}")


def read_json_file(path: Path, label: str, *, maximum: int = MAX_JSON_BYTES) -> object:
    reject_env_path(path)
    regular_path(path, label)
    try:
        if path.stat().st_size > maximum:
            raise WorkerError(f"{label} is too large: {path}")
        with path.open("rb") as handle:
            return json.load(handle, parse_constant=_reject_nonfinite_json)
    except (OSError, UnicodeError, ValueError, RecursionError) as error:
        raise WorkerError(f"invalid {label} {path}: {error}") from error


def read_toml_file(path: Path, label: str) -> dict:
    reject_env_path(path)
    regular_path(path, label)
    try:
        with path.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise WorkerError(f"invalid {label} {path}: {error}") from error
    if not isinstance(data, dict):
        raise WorkerError(f"{label} must be a TOML table: {path}")
    return data


def write_private_text(path: Path, text: str, label: str) -> None:
    """Replace a lane file atomically without truncating a shared inode."""
    if path.exists() or path.is_symlink():
        regular_path(path, label)
        if path.stat().st_nlink != 1:
            raise WorkerError(f"refusing a hardlinked {label}: {path}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(temporary, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists() or path.is_symlink():
            regular_path(path, label)
            if path.stat().st_nlink != 1:
                raise WorkerError(f"refusing a hardlinked {label}: {path}")
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except (OSError, WorkerError) as error:
        try:
            temporary.unlink()
        except OSError:
            pass
        if isinstance(error, WorkerError):
            raise
        raise WorkerError(f"cannot write {label} {path}: {error}") from error


def validate_work_file_links(work: Path, home: Path) -> None:
    """Reject hardlinks and special files without following worker symlinks."""
    for root, dirs, files in os.walk(work, followlinks=False):
        root_path = Path(root)
        for name in dirs + files:
            candidate = root_path / name
            reject_env_path(candidate)
            if candidate.is_symlink():
                if candidate.is_relative_to(home):
                    raise WorkerError(f"refusing a symlinked runtime entry: {candidate}")
                continue
            mode = candidate.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise WorkerError(f"refusing a non-regular WORK entry: {candidate}")
            if candidate.lstat().st_nlink != 1:
                raise WorkerError(f"refusing a hardlinked WORK entry: {candidate}")


def reject_project_config(work: Path) -> None:
    """Keep repository/user config and instruction layers out of the lane."""
    for directory in (work, *work.parents):
        for name in (".vibe", ".agents"):
            candidate = directory / name
            if candidate.exists() or candidate.is_symlink():
                raise WorkerError(
                    f"refusing WORK with a {name} config/instruction layer at {candidate}; "
                    "use an isolated directory such as /srv/dev-bulk/nano-vibe-workers/..."
                )
        ancestor_doc = directory / "AGENTS.md"
        if directory != work and (ancestor_doc.exists() or ancestor_doc.is_symlink()):
            raise WorkerError(f"refusing WORK below an outside AGENTS.md: {ancestor_doc}")


def expect_keys(data: object, expected: set[str], label: str) -> dict:
    if not isinstance(data, dict):
        raise WorkerError(f"{label} must be a table/object")
    actual = set(data)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise WorkerError(f"{label} has unsupported changes (missing={missing}, extra={extra})")
    return data


def expect_values(data: dict, expected: dict, label: str) -> None:
    for key, wanted in expected.items():
        value = data.get(key)
        if type(value) is not type(wanted) or value != wanted:
            raise WorkerError(f"{label}.{key} must be {wanted!r}")


def expect_exact(data: object, expected: object, label: str) -> None:
    """Recursively compare a pinned JSON shape, including every object key."""
    if isinstance(expected, dict):
        if not isinstance(data, dict):
            raise WorkerError(f"{label} must be an object")
        expect_keys(data, set(expected), label)
        for key, wanted in expected.items():
            expect_exact(data[key], wanted, f"{label}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(data, list) or len(data) != len(expected):
            raise WorkerError(f"{label} must be a {len(expected)}-item list")
        for index, wanted in enumerate(expected):
            expect_exact(data[index], wanted, f"{label}[{index}]")
        return
    if type(data) is not type(expected) or data != expected:
        raise WorkerError(f"{label} must be {expected!r}")


def expect_shape(
    data: object, required: set[str], optional: set[str], label: str
) -> dict:
    if not isinstance(data, dict):
        raise WorkerError(f"{label} must be an object")
    actual = set(data)
    missing = sorted(required - actual)
    extra = sorted(actual - required - optional)
    if missing or extra:
        raise WorkerError(f"{label} has unsupported changes (missing={missing}, extra={extra})")
    return data


def validate_loopback_url(value: object) -> tuple[str, int]:
    if not isinstance(value, str):
        raise WorkerError("providers.api_base must be a loopback HTTP URL")
    try:
        parsed = urlsplit(value)
        address = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except ValueError as error:
        raise WorkerError(f"invalid providers.api_base: {value!r}") from error
    if not (
        parsed.scheme == "http"
        and address.is_loopback
        and parsed.path == "/v1"
        and port is not None
        and 1 <= port <= 65535
        and not parsed.query
        and not parsed.fragment
        and parsed.username is None
        and parsed.password is None
    ):
        raise WorkerError(
            "providers.api_base must be http://<numeric-loopback>:<port>/v1 "
            "without credentials, query or fragment"
        )
    return parsed.hostname or "", port


def validate_worker_policy(data: dict) -> None:
    """Fix every worker-TOML safety value and table shape on every launch."""
    scalars = {
        "active_model": "nano",
        "default_agent": "default",
        "default_approval_policy": "ask",
        "enable_auto_approve": False,
        "bypass_tool_permissions": False,
        "enable_builtin_models": False,
        "enable_model_catalog": False,
        "enable_connectors": False,
        "enable_mcp": False,
        "enable_telemetry": False,
        "enable_update_checks": False,
        "enable_pr_monitoring": False,
        "enable_background_processes": False,
        "enable_subagents": False,
        "headless_keep_processes": False,
        "include_project_context": False,
        "enable_system_trust_store": False,
        "strict_config": True,
        "enable_notifications": False,
        "keep_awake": False,
        "enable_otel": False,
        "experimental_enable_tab_status": False,
        "experimental_enable_bash_descriptions": False,
        "experimental_shared_app_server": False,
        "experimental_target_runtime": False,
        "experimental_enable_sandbox": True,
        "outside_workdir": "deny",
        "voice_mode_enabled": False,
        "narrator_enabled": False,
        "api_timeout": 240.0,
        "api_retry_max_elapsed_time": 30.0,
        "api_stream_idle_timeout": 240.0,
        "agent_max_output_tokens": 16384,
        "output_limit_retries": 1,
    }
    top_level = set(scalars) | {
        "allowed_models", "enabled_tools", "providers", "models", "tools",
        "sandbox", "experiments", "session_logging", "utility_models",
        "transcribe_providers", "tts_providers",
    }
    expect_keys(data, top_level, "worker config")
    expect_values(data, scalars, "worker config")
    if data["allowed_models"] != [CANONICAL_MODEL]:
        raise WorkerError(f"worker config.allowed_models must contain only {CANONICAL_MODEL}")
    if data["enabled_tools"] != ["read_file"]:
        raise WorkerError("worker config.enabled_tools must contain only read_file")

    providers = data["providers"]
    if not isinstance(providers, list) or len(providers) != 3:
        raise WorkerError("worker config needs nano-vibe and two loopback-disabled providers")
    by_name = {}
    for index, raw_provider in enumerate(providers):
        provider = expect_keys(raw_provider, {
            "name", "api_base", "api_key_env_var", "backend",
            "extra_headers", "tool_result_images",
        }, f"provider[{index}]")
        name = provider["name"]
        if not isinstance(name, str) or name in by_name:
            raise WorkerError("worker config provider names must be unique strings")
        by_name[name] = provider
    if set(by_name) != {"nano-vibe", "mistral", "llamacpp"}:
        raise WorkerError("worker config providers must be nano-vibe, mistral and llamacpp")
    provider = by_name["nano-vibe"]
    expect_values(provider, {
        "api_key_env_var": "", "backend": "generic", "tool_result_images": False,
    }, "provider.nano-vibe")
    validate_loopback_url(provider["api_base"])
    headers = expect_keys(provider["extra_headers"], {"X-Nano-Profile"}, "provider.extra_headers")
    if not isinstance(headers["X-Nano-Profile"], str) or headers["X-Nano-Profile"] not in PROFILES:
        raise WorkerError("provider X-Nano-Profile must be fast or fast-turbo")
    for name in ("mistral", "llamacpp"):
        disabled = by_name[name]
        expect_values(disabled, {
            "api_base": "http://127.0.0.1:9/v1", "api_key_env_var": "",
            "backend": "generic", "extra_headers": {}, "tool_result_images": False,
        }, f"provider.{name}")

    models = data["models"]
    if not isinstance(models, list) or len(models) != 1:
        raise WorkerError(f"worker config needs exactly one {CANONICAL_MODEL} model")
    model = expect_keys(models[0], {
        "name", "provider", "alias", "temperature", "max_output_tokens",
        "max_context_length", "thinking", "thinking_levels", "supports_images",
    }, "model")
    expect_values(model, {
        "name": CANONICAL_MODEL, "provider": "nano-vibe", "alias": "nano",
        "temperature": 1.0, "max_output_tokens": 16384,
        "max_context_length": 1048576, "supports_images": False,
    }, "model")
    if model["thinking_levels"] != THINKING_LEVELS:
        raise WorkerError(f"model.thinking_levels must be {THINKING_LEVELS}")
    if not isinstance(model["thinking"], str) or model["thinking"] not in THINKING_LEVELS:
        raise WorkerError(f"model.thinking must be one of {THINKING_LEVELS}")

    utility = expect_keys(data["utility_models"], {
        "title", "smart_approve", "prompt_suggestion",
    }, "utility_models")
    expect_values(utility, {
        "title": "active", "smart_approve": "active", "prompt_suggestion": "active",
    }, "utility_models")
    for key in ("transcribe_providers", "tts_providers"):
        routes = data[key]
        if not isinstance(routes, list) or len(routes) != 1:
            raise WorkerError(f"worker config needs exactly one disabled {key} route")
        route = expect_keys(routes[0], {
            "name", "api_base", "api_key_env_var", "client",
        }, key)
        websocket = key == "transcribe_providers"
        expect_values(route, {
            "name": "mistral",
            "api_base": "ws://127.0.0.1:9" if websocket else "http://127.0.0.1:9",
            "api_key_env_var": "", "client": "mistral",
        }, key)

    tools = expect_keys(data["tools"], {
        "bash", "write_file", "edit", "web_search", "web_fetch", "read_file",
    }, "tools")
    for name in ("bash", "write_file", "edit", "web_search", "web_fetch"):
        tool = expect_keys(tools[name], {"permission"}, f"tools.{name}")
        expect_values(tool, {"permission": "never"}, f"tools.{name}")
    reader = expect_keys(tools["read_file"], {"outside_workdir"}, "tools.read_file")
    expect_values(reader, {"outside_workdir": "deny"}, "tools.read_file")

    sandbox = expect_keys(data["sandbox"], {
        "enabled", "auto_allow", "allow_unsandboxed", "filesystem", "network",
    }, "sandbox")
    expect_values(sandbox, {
        "enabled": True, "auto_allow": False, "allow_unsandboxed": False,
    }, "sandbox")
    filesystem = expect_keys(sandbox["filesystem"], {"default"}, "sandbox.filesystem")
    expect_values(filesystem, {"default": "read"}, "sandbox.filesystem")
    network = expect_keys(sandbox["network"], {"default", "allow_localhost"}, "sandbox.network")
    expect_values(network, {"default": "blocked", "allow_localhost": True}, "sandbox.network")

    experiments = expect_keys(data["experiments"], {"enable", "api_host", "client_key"}, "experiments")
    expect_values(experiments, {
        "enable": False, "api_host": "http://127.0.0.1:9/", "client_key": "",
    }, "experiments")
    logging = expect_keys(data["session_logging"], {"enabled", "generate_titles"}, "session_logging")
    expect_values(logging, {"enabled": True, "generate_titles": False}, "session_logging")


def provider_model(data: dict) -> tuple[str, str, str, str, list[str], str]:
    validate_worker_policy(data)
    provider = next(item for item in data["providers"] if item["name"] == "nano-vibe")
    model = data["models"][0]
    return (
        provider["extra_headers"]["X-Nano-Profile"], model["name"], model["alias"],
        model["thinking"], list(model["thinking_levels"]), provider["api_base"],
    )


def validate_empty_dir(path: Path, label: str) -> None:
    private_dir(path)
    for entry in path.iterdir():
        raise WorkerError(f"refusing unapproved {label} entry (including .env* and instructions): {entry}")


def validate_regular_tree(path: Path, label: str) -> None:
    regular_path(path, label, directory=True)
    for root, dirs, files in os.walk(path, followlinks=False):
        root_path = Path(root)
        for name in dirs + files:
            candidate = root_path / name
            reject_env_path(candidate)
            regular_path(candidate, label, directory=name in dirs)


def validate_empty_file(path: Path, label: str) -> None:
    regular_path(path, label)
    if path.stat().st_size != 0:
        raise WorkerError(f"{label} must be empty: {path}")


def validate_exact_toml(path: Path, expected: dict, label: str) -> None:
    data = read_toml_file(path, label)
    if data != expected:
        raise WorkerError(f"{label} must contain only the empty lane state: {path}")


def validate_managed_cache(path: Path) -> None:
    data = read_json_file(path, "managed config cache", maximum=1 << 20)
    if not isinstance(data, dict):
        raise WorkerError("managed config cache must be an object")
    for key, record in data.items():
        if not isinstance(key, str) or not isinstance(record, dict):
            raise WorkerError("managed config cache has an invalid record")
        if set(record) != {"stored_at_timestamp", "payload"}:
            raise WorkerError("managed config cache has unsupported fields")
        if type(record["stored_at_timestamp"]) is not int or record["payload"] != "":
            raise WorkerError("managed config cache must contain only empty policies")


def validate_session_meta(path: Path, work: Path, session_id: str) -> None:
    data = read_json_file(path, "session metadata", maximum=4 << 20)
    required = {
        "session_id", "parent_session_id", "start_time", "end_time", "git_commit",
        "git_branch", "environment", "origin_directory", "username", "child_sessions",
        "loops", "title", "title_source", "bumped_at", "pinned_at", "archived_at",
        "unseen_at", "seen_at", "experiments", "config", "runtime_path",
        "context_tokens", "context_tokens_position", "runtime", "first_prompt_preview",
        "import_provenance", "created_worktree", "project", "artifacts",
        "dismissed_artifacts", "worktrees", "owed_replies", "retried_turn_ids",
        "awaiting_answer_from", "spawned_by_session_id", "started_by_session_id",
        "earlier_session_ids", "cleared_into", "started_session_ids",
        "pending_context_notes", "repository_root", "checkout_root", "skill_pins",
        "context_usage", "token_usage",
    }
    data = expect_shape(data, required, set(), "session metadata")
    expect_values(data, {
        "session_id": session_id, "parent_session_id": None,
        "origin_directory": str(work), "child_sessions": [], "loops": [],
        "title": None, "title_source": "auto", "pinned_at": None, "archived_at": None,
        "seen_at": None, "experiments": None, "runtime": "local",
        "runtime_path": "session_api", "first_prompt_preview": None,
        "import_provenance": None, "created_worktree": None, "project": None,
        "artifacts": [], "dismissed_artifacts": [], "worktrees": [], "owed_replies": [],
        "retried_turn_ids": [], "awaiting_answer_from": None,
        "spawned_by_session_id": None, "started_by_session_id": None,
        "earlier_session_ids": [], "cleared_into": None, "started_session_ids": [],
        "pending_context_notes": [], "repository_root": None, "checkout_root": None,
        "skill_pins": [], "git_commit": None, "git_branch": None,
        "environment": {"working_directory": str(work)},
        "config": {"active_model": "nano", "model_name": CANONICAL_MODEL},
    }, "session metadata")
    if not isinstance(data["username"], str) or not data["username"]:
        raise WorkerError("session metadata username is invalid")
    if not isinstance(data["start_time"], str) or not data["start_time"]:
        raise WorkerError("session metadata start_time is invalid")
    for key in ("end_time", "bumped_at", "unseen_at"):
        if data[key] is not None and not isinstance(data[key], str):
            raise WorkerError(f"session metadata {key} is invalid")
    for key in ("context_tokens", "context_tokens_position"):
        if type(data[key]) is not int or data[key] < 0:
            raise WorkerError(f"session metadata {key} is invalid")
    for key in ("context_usage", "token_usage"):
        usage = expect_shape(data[key], {
            "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
        }, set(), f"session metadata {key}")
        validate_usage(usage, f"session metadata {key}")


def validate_listing_summary(
    path: Path, work: Path, session_id: str, current_body: bytes,
    expected_effort: str | None = None,
) -> None:
    data = read_json_file(path, "session listing summary", maximum=4 << 20)
    data = expect_shape(data, {"entry", "summary_version"}, set(), "session listing summary")
    expect_values(data, {"summary_version": 1}, "session listing summary")
    entry = expect_shape(data["entry"], {
        "identity", "import_provenance", "key", "metadata", "session", "session_id",
    }, set(), "session listing entry")
    expect_values(entry, {
        "session_id": session_id, "import_provenance": None,
    }, "session listing entry")
    validate_runtime_metadata(
        entry["metadata"], work, session_id, "session listing", expected_effort
    )
    validate_identity(entry["identity"], session_id, "session listing identity")
    validate_public_session(entry["session"], session_id, "session listing session")
    key = expect_shape(entry["key"], {
        "current_sha256", "journal_path", "journal_size", "journal_mtime_ns",
    }, set(), "session listing key")
    if key["current_sha256"] != hashlib.sha256(current_body).hexdigest():
        raise WorkerError("session listing CURRENT hash mismatch")
    relative = key["journal_path"]
    if not isinstance(relative, str) or not re.fullmatch(r"journal/[0-9]{16}\.jsonl", relative):
        raise WorkerError("session listing journal path is invalid")
    journal = path.parent / relative
    regular_path(journal, "session listing journal")
    if type(key["journal_size"]) is not int or key["journal_size"] != 0 or journal.stat().st_size != 0:
        raise WorkerError("session listing journal must be empty")
    if key["journal_mtime_ns"] != str(journal.stat().st_mtime_ns):
        raise WorkerError("session listing journal mtime mismatch")


CANONICAL_FALLBACK = object()
MAX_SAFE_JSON_INTEGER = 2**53 - 1
MIN_FIXED_NOTATION_FLOAT = 1e-4


def integral_floats_as_ints(value):
    if type(value) is float and value.is_integer():
        return int(value)
    if type(value) is dict:
        rewritten = None
        for key, nested in value.items():
            converted = integral_floats_as_ints(nested)
            if converted is not nested:
                if rewritten is None:
                    rewritten = dict(value)
                rewritten[key] = converted
        return value if rewritten is None else rewritten
    if type(value) is list:
        converted_items = None
        for index, item in enumerate(value):
            converted = integral_floats_as_ints(item)
            if converted is not item:
                if converted_items is None:
                    converted_items = list(value)
                converted_items[index] = converted
        return value if converted_items is None else converted_items
    return value


def standard_encoder_form(value):
    integral_floats = False
    pending = [value]
    while pending:
        item = pending.pop()
        item_type = type(item)
        if item_type is str or item_type is int or item is None or item_type is bool:
            continue
        if item_type is dict:
            for key, nested in item.items():
                if type(key) is not str or not key.isascii():
                    return CANONICAL_FALLBACK
                pending.append(nested)
            continue
        if item_type is list:
            pending.extend(item)
            continue
        if item_type is float:
            number = item
            if not math.isfinite(number):
                raise ValueError("nonfinite floats are not valid canonical JSON")
            if number.is_integer():
                if abs(number) > MAX_SAFE_JSON_INTEGER:
                    return CANONICAL_FALLBACK
                integral_floats = True
                continue
            if MIN_FIXED_NOTATION_FLOAT <= abs(number) < float("inf"):
                continue
        return CANONICAL_FALLBACK
    return integral_floats_as_ints(value) if integral_floats else value


def dump_with_exact_integers(value, sink) -> None:
    if type(value) is bool:
        rfc8785.dump(value, sink)
    elif type(value) is int:
        sink.write(str(int(value)).encode())
    elif type(value) is list:
        sink.write(b"[")
        for index, item in enumerate(value):
            if index:
                sink.write(b",")
            dump_with_exact_integers(item, sink)
        sink.write(b"]")
    elif type(value) is dict:
        sink.write(b"{")
        members = sorted(value.items(), key=lambda item: item[0].encode("utf-16be"))
        for index, (key, nested) in enumerate(members):
            if index:
                sink.write(b",")
            rfc8785.dump(key, sink)
            sink.write(b":")
            dump_with_exact_integers(nested, sink)
        sink.write(b"}")
    else:
        rfc8785.dump(value, sink)


def _canonical_json(value) -> bytes:
    standard = standard_encoder_form(value)
    if standard is not CANONICAL_FALLBACK:
        try:
            return json.dumps(
                standard, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        except UnicodeEncodeError:
            pass
    sink = io.BytesIO()
    dump_with_exact_integers(value, sink)
    return sink.getvalue()


def canonical_json(value) -> bytes:
    try:
        return _canonical_json(value)
    except (ValueError, OverflowError, RecursionError) as error:
        raise WorkerError(f"invalid canonical JSON value: {error}") from error


def read_canonical_document(path: Path, label: str, *, maximum: int = 16 << 20) -> tuple[object, bytes]:
    """Read Vibe's newline-terminated canonical JSON and return value/raw body."""
    regular_path(path, label)
    try:
        if path.stat().st_size > maximum:
            raise WorkerError(f"{label} is too large: {path}")
        data = path.read_bytes()
    except OSError as error:
        raise WorkerError(f"cannot read {label} {path}: {error}") from error
    if not data.endswith(b"\n"):
        raise WorkerError(f"{label} is not newline terminated: {path}")
    body = data[:-1]
    try:
        value = json.loads(body, parse_constant=_reject_nonfinite_json)
        canonical = canonical_json(value)
    except (UnicodeError, ValueError, OverflowError, RecursionError) as error:
        raise WorkerError(f"invalid {label} {path}: {error}") from error
    if body != canonical:
        raise WorkerError(f"{label} is not Vibe-canonical raw JSON: {path}")
    return value, body


def validate_hook_bindings(hooks: object, label: str) -> None:
    expect_exact(hooks, SAFE_HOOK_BINDINGS, f"{label} hook bindings")


def validate_identity(identity: object, session_id: str, label: str) -> None:
    expect_exact(identity, {
        "depth": 0, "kind": "root", "parent_session_id": None,
        "root_session_id": session_id, "session_id": session_id,
    }, label)


def validate_runtime_metadata(
    metadata: object, work: Path, session_id: str, label: str,
    expected_effort: str | None = None,
) -> None:
    required = {
        "cwd", "origin_cwd", "active_model", "agent_name", "approval_policy",
        "reasoning_effort", "completion_catalogue", "root_session_id",
        "parent_session_id", "subagent_spawn_key", "subagent_template_digest",
        "subagent_policy_ceiling_digest", "external_import", "hook_bindings",
    }
    optional = {"started_by_session_id", "refused_image_limit"}
    data = expect_shape(metadata, required, optional, f"{label} metadata")
    expect_values(data, {
        "cwd": str(work), "origin_cwd": None, "active_model": "nano",
        "agent_name": "ask", "approval_policy": "", "completion_catalogue": None,
        "parent_session_id": None, "root_session_id": session_id,
        "subagent_policy_ceiling_digest": None, "subagent_spawn_key": None,
        "subagent_template_digest": None, "external_import": None,
    }, f"{label} metadata")
    effort = data["reasoning_effort"]
    if not isinstance(effort, str) or effort not in THINKING_LEVELS:
        raise WorkerError(f"{label} metadata has an invalid reasoning effort")
    if expected_effort is not None and effort != expected_effort:
        raise WorkerError(f"{label} metadata reasoning effort must be {expected_effort!r}")
    validate_hook_bindings(data["hook_bindings"], label)
    for key in optional & set(data):
        expect_exact(data[key], None, f"{label} metadata.{key}")


def validate_core_settings(settings: object, sequence: int, label: str) -> None:
    if sequence == 0:
        expect_exact(settings, None, label)
        return
    data = expect_shape(settings, {"context", "prompts", "tools", "turn"}, set(), label)
    turn = expect_shape(data["turn"], {"max_iterations", "output_limit_recovery"}, set(), f"{label}.turn")
    maximum = turn["max_iterations"]
    if type(maximum) is not int or not 1 <= maximum <= 1000:
        raise WorkerError(f"{label}.turn.max_iterations is invalid")
    expect_exact(data, {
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
            "max_iterations": maximum,
            "output_limit_recovery": {"max_retries": 1, "mode": "retry"},
        },
    }, label)


def validate_runtime_state(
    path: Path, work: Path, session_id: str, sequence: int,
    expected_effort: str | None = None,
) -> None:
    data, _body = read_canonical_document(path, "generation runtime state", maximum=16 << 20)
    required = {
        "actions", "callbacks", "children", "command_receipts", "core_capabilities",
        "core_last_input_id", "core_plugins", "core_settings",
        "core_system_instructions", "core_task_id", "identity", "import_provenance",
        "lifecycle", "parent_command_receipts", "pending_transition", "plugin_lock",
        "processes", "provider_operations", "runtime_state_version", "session_id",
        "session_metadata", "snapshot_sequence", "storage_lifetime", "subagents",
        "submitted_process_notifications",
    }
    optional = {"compaction_instructions", "idle_starts", "child_stops"}
    data = expect_shape(data, required, optional, "generation runtime state")
    expect_values(data, {
        "session_id": session_id, "snapshot_sequence": sequence,
        "runtime_state_version": 3, "storage_lifetime": "persistent",
        "actions": [], "callbacks": [], "children": [], "processes": [],
        "provider_operations": [], "submitted_process_notifications": [],
        "parent_command_receipts": {}, "pending_transition": None,
        "import_provenance": None, "core_task_id": None, "core_capabilities": None,
        "subagents": None,
    }, "generation runtime state")
    validate_identity(data["identity"], session_id, "generation identity")
    validate_runtime_metadata(
        data["session_metadata"], work, session_id, "generation runtime", expected_effort
    )
    expect_exact(data["plugin_lock"], {
        "lock_version": 1, "plugins": [], "snapshot_digest": None,
    }, "generation plugin lock")
    expect_exact(data["lifecycle"], {"type": "active"}, "generation lifecycle")
    if data["core_plugins"] is not None:
        expect_exact(data["core_plugins"], [], "generation core plugins")
    last_input_id = data["core_last_input_id"]
    if type(last_input_id) is not int or not 0 <= last_input_id <= MAX_SAFE_JSON_INTEGER:
        raise WorkerError("generation core_last_input_id is invalid")
    system_instructions = data["core_system_instructions"]
    if system_instructions is not None:
        if not isinstance(system_instructions, str) or hashlib.sha256(
            system_instructions.encode("utf-8")
        ).hexdigest() != CORE_SYSTEM_INSTRUCTIONS_SHA256:
            raise WorkerError("generation core system instructions are not the pinned Vibe prompt")
    validate_core_settings(data["core_settings"], sequence, "generation core settings")
    if "compaction_instructions" in data:
        instructions = expect_shape(
            data["compaction_instructions"], {"core_settings"}, set(),
            "generation compaction instructions",
        )
        text = instructions["core_settings"]
        if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != COMPACTION_INSTRUCTIONS_SHA256:
            raise WorkerError("generation compaction instructions are not the pinned Vibe prompt")
    if "idle_starts" in data:
        expect_exact(data["idle_starts"], {
            "last_turn_automatic": False, "held_by_interrupt": False,
        }, "generation idle starts")
    if "child_stops" in data:
        expect_exact(data["child_stops"], [], "generation child stops")
    receipts = data["command_receipts"]
    if not isinstance(receipts, list):
        raise WorkerError("generation command receipts must be a list")
    receipt_keys = {
        "abandon_on_restart", "client_command_id", "method", "params",
        "params_sha256", "response", "state",
    }
    for receipt in receipts:
        item = expect_shape(receipt, receipt_keys, set(), "generation command receipt")
        expect_values(item, {
            "abandon_on_restart": True, "method": "turn/start", "params": None,
            "response": {}, "state": "succeeded",
        }, "generation command receipt")
        if not isinstance(item["client_command_id"], str) or not item["client_command_id"]:
            raise WorkerError("generation command receipt has an invalid client command ID")
        if not isinstance(item["params_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["params_sha256"]):
            raise WorkerError("generation command receipt has an invalid params hash")


def validate_content_blocks(content: object, label: str) -> None:
    if not isinstance(content, list):
        raise WorkerError(f"{label} must be a list")
    for block in content:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise WorkerError(f"{label} contains an invalid content block")
        kind = block["type"]
        if kind == "text":
            item = expect_shape(block, {"type", "text"}, {"_meta"}, label)
            if not isinstance(item["text"], str):
                raise WorkerError(f"{label} text must be a string")
        elif kind == "tool_call":
            item = expect_shape(block, {"arguments", "id", "name", "type"}, {"_meta"}, label)
            if not isinstance(item["id"], str) or not isinstance(item["name"], str):
                raise WorkerError(f"{label} tool call identity is invalid")
            arguments = expect_shape(item["arguments"], {"raw", "type", "value"}, set(), f"{label}.arguments")
            expect_values(arguments, {"type": "json"}, f"{label}.arguments")
            if not isinstance(arguments["raw"], str):
                raise WorkerError(f"{label}.arguments.raw must be a string")
        elif kind == "reasoning":
            item = expect_shape(block, {"content", "type"}, {"_meta"}, label)
            validate_content_blocks(item["content"], f"{label}.reasoning")
        elif kind == "redacted":
            item = expect_shape(block, {"data", "type"}, {"_meta"}, label)
            if not isinstance(item["data"], str):
                raise WorkerError(f"{label}.data must be a string")
        else:
            raise WorkerError(f"{label} contains an unapproved {kind!r} block")
        if "_meta" in block and not isinstance(block["_meta"], dict):
            raise WorkerError(f"{label}._meta must be an object")


def validate_history_message(message: object, label: str) -> None:
    data = expect_shape(message, {"content", "role"}, {"name", "outcome", "tool_call_id"}, label)
    role = data["role"]
    if role not in ("user", "assistant", "tool"):
        raise WorkerError(f"{label} has an unapproved role")
    required = {"content", "role"}
    if role == "tool":
        required |= {"name", "outcome", "tool_call_id"}
    expect_shape(data, required, set(), label)
    validate_content_blocks(data["content"], f"{label}.content")
    if role == "tool":
        if not all(isinstance(data[key], str) for key in ("name", "outcome", "tool_call_id")):
            raise WorkerError(f"{label} tool identity is invalid")


def validate_chunk(path: Path, session_id: str) -> None:
    data, body = read_canonical_document(path, "session chunk", maximum=16 << 20)
    if path.name != hashlib.sha256(body).hexdigest() + ".json":
        raise WorkerError(f"session chunk hash mismatch: {path}")
    if not isinstance(data, list):
        raise WorkerError(f"session chunk must be a list: {path}")
    capability_keys = {"agent_types", "hook_bindings", "knowledge_folders", "skills", "tool_groups"}
    message_keys = {
        "content", "createdAt", "generationStatus", "id", "inputEntryId",
        "relatedEntryId", "role", "sessionId", "source", "turnId", "type", "updatedAt",
    }
    effect_keys = {
        "createdAt", "detail", "generationStatus", "id", "inputEntryId",
        "relatedEntryId", "sessionId", "state", "title", "toolCallId", "turnId",
        "type", "updatedAt",
    }
    for entry in data:
        if not isinstance(entry, dict):
            raise WorkerError(f"session chunk entry must be an object: {path}")
        if capability_keys & set(entry):
            expect_exact(entry, {
                "agent_types": [], "hook_bindings": SAFE_HOOK_BINDINGS,
                "knowledge_folders": [], "skills": [], "tool_groups": [],
            }, "session capability chunk")
        elif entry.get("type") == "message":
            item = expect_shape(entry, message_keys, {"outcome"}, "session message chunk")
            if item["sessionId"] != session_id or item["role"] not in ("user", "assistant", "tool") or not isinstance(item["turnId"], str):
                raise WorkerError(f"session message chunk has invalid identity: {path}")
            validate_content_blocks(item["content"], "session message content")
        elif entry.get("type") == "effect":
            item = expect_shape(entry, effect_keys, set(), "session effect chunk")
            if item["sessionId"] != session_id or not isinstance(item["turnId"], str) or not isinstance(item["toolCallId"], str):
                raise WorkerError(f"session effect chunk has invalid identity: {path}")
            detail = expect_shape(item["detail"], {"display", "input", "kind", "toolName"}, set(), "session effect detail")
            expect_values(detail, {"kind": "tool"}, "session effect detail")
            if not isinstance(detail["toolName"], str) or not isinstance(detail["input"], dict) or not isinstance(detail["display"], dict):
                raise WorkerError(f"session effect detail is invalid: {path}")
            state = expect_shape(item["state"], {
                "approvalSource", "approvalType", "decision", "display", "output", "status",
            }, {"error"}, "session effect state")
            if not all(isinstance(state[key], str) for key in ("approvalSource", "approvalType", "decision", "status")):
                raise WorkerError(f"session effect state is invalid: {path}")
            if state["status"] == "failed":
                if "error" not in state or not isinstance(state["error"], dict):
                    raise WorkerError(f"failed session effect has no structured error: {path}")
            elif state["status"] == "completed":
                if "error" in state:
                    raise WorkerError(f"completed session effect unexpectedly has an error: {path}")
            else:
                raise WorkerError(f"session effect has an unapproved status: {path}")
        elif entry.get("type") == "reasoning":
            item = expect_shape(entry, {
                "createdAt", "generationStatus", "id", "sessionId", "text",
                "turnId", "type", "updatedAt",
            }, {"inputEntryId", "relatedEntryId", "summary", "outcome", "annotations"}, "session reasoning chunk")
            if item["sessionId"] != session_id or not isinstance(item["text"], str) or not isinstance(item["turnId"], str):
                raise WorkerError(f"session reasoning chunk has invalid identity: {path}")
            if "summary" in item and (not isinstance(item["summary"], list) or not all(isinstance(text, str) for text in item["summary"])):
                raise WorkerError(f"session reasoning summary is invalid: {path}")
        elif "message" in entry:
            item = expect_shape(entry, {"message", "source", "turn_id", "turn_index"}, set(), "session history chunk")
            if item["source"] != "history" or not isinstance(item["turn_id"], str) or type(item["turn_index"]) is not int or item["turn_index"] < 0:
                raise WorkerError(f"session history chunk is invalid: {path}")
            validate_history_message(item["message"], "session history message")
        else:
            raise WorkerError(f"unapproved session chunk entry: {path}")


def validate_usage(value: object, label: str, *, camel: bool = False) -> None:
    if value is None:
        return
    if camel:
        required = {"inputTokens", "outputTokens", "cachedInputTokens"}
        optional = {"totalTokens"}
    else:
        required = {"input_tokens", "output_tokens", "cached_input_tokens"}
        optional = {"total_tokens"}
    data = expect_shape(value, required, optional, label)
    for key in required | (set(data) & optional):
        if type(data[key]) is not int or data[key] < 0:
            raise WorkerError(f"{label}.{key} must be a nonnegative integer")


def validate_public_session(value: object, session_id: str, label: str) -> None:
    data = expect_shape(value, {
        "contextUsage", "createdAt", "id", "parentSessionId", "preview",
        "rootSessionId", "status", "title", "titleSource", "tokenUsage", "updatedAt",
    }, set(), label)
    expect_values(data, {
        "id": session_id, "rootSessionId": session_id, "parentSessionId": None,
        "status": {"type": "idle"}, "title": None, "titleSource": "auto",
    }, label)
    if not isinstance(data["preview"], str):
        raise WorkerError(f"{label}.preview must be a string")
    for key in ("createdAt", "updatedAt"):
        if type(data[key]) is not int or data[key] < 0:
            raise WorkerError(f"{label}.{key} must be a nonnegative integer")
    validate_usage(data["contextUsage"], f"{label}.contextUsage", camel=True)
    validate_usage(data["tokenUsage"], f"{label}.tokenUsage", camel=True)


def validate_checkpoint_document(value: object, sequence: int, label: str) -> None:
    required = {"checkpoint_version", "compaction_count", "context", "notifications", "turn"}
    optional = {
        "committed_token_usage", "last_finished_turn_id",
        "last_reported_context_tokens", "turn_token_usage",
    }
    data = expect_shape(value, required, optional, label)
    expect_values(data, {
        "checkpoint_version": 1, "context": {"messages": []}, "notifications": [],
    }, label)
    if type(data["compaction_count"]) is not int or data["compaction_count"] < 0:
        raise WorkerError(f"{label}.compaction_count is invalid")
    turn = expect_shape(data["turn"], {"type"}, {"outcome", "turn_id"}, f"{label}.turn")
    if sequence == 0:
        expect_exact(turn, {"type": "idle"}, f"{label}.turn")
    else:
        expect_shape(turn, {"outcome", "turn_id", "type"}, set(), f"{label}.turn")
        expect_values(turn, {"type": "terminal"}, f"{label}.turn")
        if not isinstance(turn["turn_id"], str) or not turn["turn_id"]:
            raise WorkerError(f"{label}.turn.turn_id is invalid")
        outcome = expect_shape(turn["outcome"], {"output", "type"}, set(), f"{label}.turn.outcome")
        expect_values(outcome, {"type": "completed"}, f"{label}.turn.outcome")
        validate_content_blocks(outcome["output"], f"{label}.turn.outcome.output")
    for key in ("committed_token_usage", "turn_token_usage"):
        if key in data:
            validate_usage(data[key], f"{label}.{key}")
    if "last_finished_turn_id" in data and not isinstance(data["last_finished_turn_id"], str):
        raise WorkerError(f"{label}.last_finished_turn_id is invalid")
    if "last_reported_context_tokens" in data and (
        type(data["last_reported_context_tokens"]) is not int or data["last_reported_context_tokens"] < 0
    ):
        raise WorkerError(f"{label}.last_reported_context_tokens is invalid")


def validate_projection_document(value: object, session_id: str, sequence: int, label: str) -> None:
    data = expect_shape(value, {
        "projection_state_version", "session_id", "snapshot", "snapshot_sequence", "watermark",
    }, {"session_api"}, label)
    expect_values(data, {
        "projection_state_version": 1, "session_id": session_id, "snapshot_sequence": sequence,
    }, label)
    if type(data["watermark"]) is not int or data["watermark"] < 0:
        raise WorkerError(f"{label}.watermark is invalid")
    snapshot = expect_shape(data["snapshot"], {
        "activeCallbacks", "format", "history", "latestTurn", "session", "turnQueue",
    }, set(), f"{label}.snapshot")
    expect_values(snapshot, {
        "activeCallbacks": [], "format": "harness.public-session-state/v1",
        "history": {"cursor": {"after": None, "before": None}, "entries": [], "range": "latest"},
        "turnQueue": {"items": [], "maxItems": 32, "paused": False},
    }, f"{label}.snapshot")
    validate_public_session(snapshot["session"], session_id, f"{label}.snapshot.session")
    latest = snapshot["latestTurn"]
    if latest is not None:
        turn = expect_shape(latest, {
            "completedAt", "id", "inputEntryId", "queueItemId", "sessionId",
            "startedAt", "status", "stopReason",
        }, set(), f"{label}.snapshot.latestTurn")
        expect_values(turn, {
            "sessionId": session_id, "queueItemId": None,
            "status": "completed", "stopReason": None,
        }, f"{label}.snapshot.latestTurn")
        if not isinstance(turn["id"], str) or not isinstance(turn["inputEntryId"], str):
            raise WorkerError(f"{label}.snapshot.latestTurn identity is invalid")
        for key in ("completedAt", "startedAt"):
            if type(turn[key]) is not int or turn[key] < 0:
                raise WorkerError(f"{label}.snapshot.latestTurn.{key} is invalid")
    if "session_api" not in data:
        return
    api = expect_shape(data["session_api"], {
        "history_positions", "metadata_version", "next_history_index",
        "sparse_history", "turn_outcomes",
    }, {"tool_calls"}, f"{label}.session_api")
    expect_values(api, {"history_positions": {}, "metadata_version": 1}, f"{label}.session_api")
    if type(api["next_history_index"]) is not int or api["next_history_index"] < 0:
        raise WorkerError(f"{label}.session_api.next_history_index is invalid")
    if "tool_calls" in api:
        calls = api["tool_calls"]
        if not isinstance(calls, dict):
            raise WorkerError(f"{label}.session_api.tool_calls must be an object")
        for effect_id, value in calls.items():
            if not isinstance(effect_id, str) or not re.fullmatch(
                r"effect-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                effect_id,
            ):
                raise WorkerError(f"{label}.session_api.tool_calls has an invalid effect ID")
            call = expect_shape(value, {"toolCallId"}, set(), f"{label}.session_api.tool_calls.{effect_id}")
            if not isinstance(call["toolCallId"], str) or not call["toolCallId"]:
                raise WorkerError(f"{label}.session_api.tool_calls.{effect_id} is invalid")
    sparse = expect_shape(api["sparse_history"], {
        "history_sha256", "next_index", "positions",
    }, set(), f"{label}.session_api.sparse_history")
    expect_values(sparse, {"positions": {}}, f"{label}.session_api.sparse_history")
    if not isinstance(sparse["history_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", sparse["history_sha256"]):
        raise WorkerError(f"{label}.session_api.sparse_history.history_sha256 is invalid")
    if type(sparse["next_index"]) is not int or sparse["next_index"] < 0:
        raise WorkerError(f"{label}.session_api.sparse_history.next_index is invalid")
    outcomes = api["turn_outcomes"]
    if not isinstance(outcomes, dict):
        raise WorkerError(f"{label}.session_api.turn_outcomes must be an object")
    for turn_id, value in outcomes.items():
        outcome_label = f"{label}.session_api.turn_outcomes.{turn_id}"
        outcome = expect_shape(value, {"completedAt", "startedAt", "termination"}, set(), outcome_label)
        termination = expect_shape(outcome["termination"], {"outcome", "output", "stopReason"}, set(), f"{outcome_label}.termination")
        expect_values(termination, {
            "outcome": "completed", "output": None, "stopReason": None,
        }, f"{outcome_label}.termination")
        for key in ("completedAt", "startedAt"):
            if type(outcome[key]) is not int or outcome[key] < 0:
                raise WorkerError(f"{outcome_label}.{key} is invalid")


def history_entry_skeleton(entry: object) -> list:
    if not isinstance(entry, dict):
        raise WorkerError("history chunk entry must be an object")

    def text(key: str) -> str | None:
        value = entry.get(key)
        return value if isinstance(value, str) else None

    created = entry.get("createdAt")
    if not isinstance(created, int):
        created = 0
    updated = entry.get("updatedAt")
    if not isinstance(updated, int):
        updated = created
    return [
        text("id"), text("type"), text("kind"), text("turnId"),
        created, updated, text("generationStatus"),
    ]


def validate_history_index(session_dir: Path, projection_chunks: set[str]) -> None:
    """Verify sealed-history skeletons against CURRENT projection chunks."""
    index_root = session_dir / "history-index"
    index_files: dict[str, Path] = {}
    if index_root.exists():
        regular_path(index_root, "history index directory", directory=True)
        for path in index_root.iterdir():
            regular_path(path, "history index file")
            match = re.fullmatch(r"([0-9a-f]{64})\.json", path.name)
            if match is None:
                raise WorkerError(f"unapproved history index file: {path}")
            index_files[match.group(1)] = path

    chunk_cache: dict[str, tuple[list, bytes]] = {}

    def load_chunk(digest: str) -> tuple[list, bytes]:
        if digest not in chunk_cache:
            path = session_dir / "chunks" / f"{digest}.json"
            data, body = read_canonical_document(
                path, "indexed history chunk", maximum=MAX_JSON_BYTES
            )
            if hashlib.sha256(body).hexdigest() != digest:
                raise WorkerError(f"indexed history chunk hash mismatch: {path}")
            if not isinstance(data, list):
                raise WorkerError(f"indexed history chunk must be a list: {path}")
            chunk_cache[digest] = (data, body)
        return chunk_cache[digest]

    for digest in sorted(projection_chunks):
        _data, body = load_chunk(digest)
        if len(body) - 1 >= 64 * 1024 and digest not in index_files:
            raise WorkerError(f"sealed projection chunk has no history index: {digest}")

    for digest, index_path in sorted(index_files.items()):
        if digest not in projection_chunks:
            raise WorkerError(
                f"orphan history index is not referenced by CURRENT projection: {index_path}"
            )
        entries, body = load_chunk(digest)
        if len(body) - 1 < 64 * 1024:
            raise WorkerError(f"history index references an unsealed chunk: {index_path}")
        regular_path(index_path, "history index file")
        try:
            if index_path.stat().st_size > MAX_JSON_BYTES:
                raise WorkerError(f"history index is too large: {index_path}")
            raw = index_path.read_bytes()
            if not raw.endswith(b"\n"):
                raise WorkerError(f"history index is not newline terminated: {index_path}")
            document = json.loads(raw, parse_constant=_reject_nonfinite_json)
        except WorkerError:
            raise
        except (OSError, UnicodeError, ValueError, RecursionError) as error:
            raise WorkerError(f"invalid history index {index_path}: {error}") from error
        document = expect_shape(
            document, {"history_index_version", "chunk", "entries"}, set(),
            "history index document",
        )
        expect_values(document, {
            "history_index_version": 1, "chunk": digest,
        }, "history index document")
        expected = [history_entry_skeleton(entry) for entry in entries]
        expect_exact(document["entries"], expected, f"history index {digest} entries")


def validate_generation(
    path: Path, session_dir: Path, work: Path, session_id: str,
    expected_effort: str | None = None,
) -> int:
    regular_path(path, "generation directory", directory=True)
    if not re.fullmatch(r"[0-9]{16}", path.name):
        raise WorkerError(f"invalid generation directory: {path}")
    sequence = int(path.name)
    expected_files = {"checkpoint.json", "manifest.json", "projection-state.json", "runtime-state.json"}
    entries = list(path.iterdir())
    for entry in entries:
        regular_path(entry, "generation state file")
    if {entry.name for entry in entries} != expected_files:
        raise WorkerError(f"generation state files do not match the pinned shape: {path}")
    manifest_path = path / "manifest.json"
    manifest, _manifest_body = read_canonical_document(manifest_path, "generation manifest", maximum=4 << 20)
    manifest = expect_shape(manifest, {
        "checkpoint", "created_at", "execution_state", "generation", "interop_export",
        "manifest_version", "projection_state", "recovery_journal_segment",
        "runtime_state", "session_id", "snapshot_sequence",
    }, set(), "generation manifest")
    expect_values(manifest, {
        "session_id": session_id, "generation": path.name,
        "snapshot_sequence": sequence, "execution_state": "quiescent",
        "interop_export": None, "manifest_version": 1,
    }, "generation manifest")
    if not isinstance(manifest["created_at"], str) or not manifest["created_at"]:
        raise WorkerError("generation manifest created_at is invalid")
    referenced_chunks: set[str] = set()
    projection_chunks: set[str] = set()
    for key, filename in (
        ("checkpoint", "checkpoint.json"),
        ("projection_state", "projection-state.json"),
        ("runtime_state", "runtime-state.json"),
    ):
        required = {"path", "sha256", "chunks"}
        if key == "checkpoint":
            required.add("checkpoint_version")
        reference = expect_shape(manifest[key], required, set(), f"generation manifest {key}")
        expect_values(reference, {"path": filename}, f"generation manifest {key}")
        if key == "checkpoint":
            expect_values(reference, {"checkpoint_version": 1}, "generation manifest checkpoint")
        if not isinstance(reference["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", reference["sha256"]):
            raise WorkerError(f"generation manifest has an invalid {key} hash: {manifest_path}")
        document_path = path / filename
        document, body = read_canonical_document(document_path, f"generation {key}", maximum=16 << 20)
        if hashlib.sha256(body).hexdigest() != reference["sha256"]:
            raise WorkerError(f"generation {key} raw hash mismatch: {document_path}")
        if key == "checkpoint":
            validate_checkpoint_document(document, sequence, "generation checkpoint")
        elif key == "projection_state":
            validate_projection_document(document, session_id, sequence, "generation projection state")
        chunks = reference["chunks"]
        if chunks is not None and not isinstance(chunks, list):
            raise WorkerError(f"generation {key} chunks must be a list or null: {manifest_path}")
        for chunk in chunks or []:
            if not isinstance(chunk, str) or not re.fullmatch(r"[0-9a-f]{64}", chunk):
                raise WorkerError(f"generation {key} references an invalid chunk: {manifest_path}")
            chunk_path = session_dir / "chunks" / f"{chunk}.json"
            regular_path(chunk_path, "referenced session chunk")
            referenced_chunks.add(chunk)
            if key == "projection_state":
                projection_chunks.add(chunk)
    validate_runtime_state(
        path / "runtime-state.json", work, session_id, sequence, expected_effort
    )
    recovery = expect_shape(
        manifest["recovery_journal_segment"], {"first_sequence", "path"}, set(),
        "generation recovery journal",
    )
    first = recovery["first_sequence"]
    if type(first) is not int or first != sequence + 1:
        raise WorkerError("generation recovery journal sequence is invalid")
    relative = f"journal/{first:016d}.jsonl"
    journal_path = session_dir / relative
    if recovery["path"] != relative:
        raise WorkerError(f"generation recovery journal mismatch: {manifest_path}")
    regular_path(journal_path, "generation recovery journal")
    if journal_path.stat().st_size != 0:
        raise WorkerError(
            f"nonempty recovery journal is unsupported; use a fresh WORK: {journal_path}"
        )
    for chunk in sorted(referenced_chunks):
        validate_chunk(session_dir / "chunks" / f"{chunk}.json", session_id)
    validate_history_index(session_dir, projection_chunks)
    return sequence


def validate_generations(
    session_dir: Path, work: Path, session_id: str,
    expected_effort: str | None = None,
) -> None:
    """Validate only CURRENT and its referenced generation/chunks/journal."""
    current_path = session_dir / "CURRENT"
    current, _current_body = read_canonical_document(current_path, "session CURRENT pointer", maximum=1 << 20)
    if not isinstance(current, dict):
        raise WorkerError(f"CURRENT must be an object: {current_path}")
    expect_keys(current, {
        "generation", "manifest_sha256", "session_id", "snapshot_sequence",
        "store_format", "store_format_minor",
    }, "CURRENT")
    expect_values(current, {
        "session_id": session_id,
        "store_format": "mistral.vibe.unified-session-store/v1",
        "store_format_minor": 10,
    }, "CURRENT")
    generation = current.get("generation")
    sequence = current.get("snapshot_sequence")
    if not isinstance(generation, str) or not re.fullmatch(r"[0-9]{16}", generation) or type(sequence) is not int or int(generation) != sequence:
        raise WorkerError(f"CURRENT has an invalid generation identity: {current_path}")
    root = session_dir / "generations"
    regular_path(root, "generations directory", directory=True)
    generation_path = root / generation
    manifest_path = generation_path / "manifest.json"
    _manifest, manifest_body = read_canonical_document(manifest_path, "CURRENT generation manifest", maximum=4 << 20)
    if current.get("manifest_sha256") != hashlib.sha256(manifest_body).hexdigest():
        raise WorkerError(f"CURRENT manifest raw hash mismatch: {current_path}")
    validated_sequence = validate_generation(
        generation_path, session_dir, work, session_id, expected_effort
    )
    if validated_sequence != sequence:
        raise WorkerError(f"CURRENT generation sequence mismatch: {current_path}")


def validate_session_dir(
    path: Path, work: Path, expected_effort: str | None = None
) -> None:
    regular_path(path, "session directory", directory=True)
    session_id = path.name
    try:
        parsed_id = uuid.UUID(session_id)
    except ValueError as error:
        raise WorkerError(f"invalid session directory name: {path}") from error
    if str(parsed_id) != session_id:
        raise WorkerError(f"non-canonical session directory name: {path}")
    allowed_files = {
        "CURRENT", "client-event-id-ceiling.json", "context-breakdown.json",
        "listing-summary.json", "meta.json", "scheduled-loops.json",
    }
    for entry in path.iterdir():
        if entry.name in ("chunks", "journal", "generations", "history-index"):
            regular_path(entry, "session data directory", directory=True)
            if entry.name in ("generations", "history-index"):
                continue
            suffix = ".json" if entry.name == "chunks" else ".jsonl"
            for item in entry.iterdir():
                regular_path(item, "session data file")
                if not item.name.endswith(suffix):
                    raise WorkerError(f"unapproved session data file: {item}")
            continue
        regular_path(entry, "session state file")
        if entry.name not in allowed_files:
            raise WorkerError(f"unapproved session state file: {entry}")
    meta = path / "meta.json"
    validate_session_meta(meta, work, session_id)
    current = path / "CURRENT"
    data, current_body = read_canonical_document(current, "session CURRENT pointer", maximum=1 << 20)
    if not isinstance(data, dict) or data.get("session_id") != session_id or data.get("store_format") != "mistral.vibe.unified-session-store/v1":
        raise WorkerError(f"invalid session CURRENT pointer: {current}")
    listing = path / "listing-summary.json"
    validate_listing_summary(listing, work, session_id, current_body, expected_effort)
    loops = path / "scheduled-loops.json"
    data = read_json_file(loops, "scheduled loops", maximum=1 << 20)
    if data != {"format": "vibe.scheduled-loops/v1", "loops": []}:
        raise WorkerError(f"scheduled loops must be empty: {loops}")
    ceiling = path / "client-event-id-ceiling.json"
    if ceiling.exists():
        value = expect_shape(read_json_file(ceiling, "client event ceiling"), {"ceiling"}, set(), "client event ceiling")
        if type(value["ceiling"]) is not int or value["ceiling"] < 0:
            raise WorkerError("client event ceiling is invalid")
    breakdown = path / "context-breakdown.json"
    if breakdown.exists():
        value = expect_shape(read_json_file(breakdown, "context breakdown"), {
            "system", "tools", "skills", "conversation",
        }, set(), "context breakdown")
        for key, item in value.items():
            if type(item) is not int or item < 0:
                raise WorkerError(f"context breakdown {key} is invalid")
    validate_generations(path, work, session_id, expected_effort)


def validate_vibe_home(
    home: Path, work: Path, expected_effort: str | None = None
) -> set[str]:
    """Allow only validated config, empty trust state and regular runtime logs."""
    private_dir(home)
    allowed_files = {
        "config.toml", "trusted_folders.toml", "local_projects.toml",
        ".trusted_folders.toml.lock", ".local_projects.toml.lock",
        "vibehistory", "managed_config_cache.json",
    }
    allowed_dirs = {"logs", "skills-registry-cache", "locks"}
    for entry in home.iterdir():
        reject_env_path(entry)
        if entry.name in allowed_dirs:
            regular_path(entry, "Vibe runtime directory", directory=True)
        elif entry.name in allowed_files:
            regular_path(entry, "Vibe runtime file")
        else:
            raise WorkerError(
                "refusing unapproved Vibe-home entry (only config, empty trust state, "
                f"locks, history and validated logs are allowed): {entry}"
            )
    trust = home / "trusted_folders.toml"
    if trust.exists():
        validate_exact_toml(trust, {"trusted": [], "untrusted": []}, "trusted folders")
    projects = home / "local_projects.toml"
    if projects.exists():
        validate_exact_toml(projects, {"version": 1, "projects": [], "links_imported": True}, "local projects")
    for name in (".trusted_folders.toml.lock", ".local_projects.toml.lock"):
        path = home / name
        if path.exists():
            validate_empty_file(path, "trust lock")
    history = home / "vibehistory"
    if history.exists():
        regular_path(history, "Vibe history")
        if history.stat().st_size > 16 << 20:
            raise WorkerError("Vibe history is too large")
    managed = home / "managed_config_cache.json"
    if managed.exists():
        validate_managed_cache(managed)

    registry = home / "skills-registry-cache"
    if registry.exists():
        for entry in registry.iterdir():
            if entry.name not in ("last-cleanup", "last-cleanup.lock"):
                raise WorkerError(f"unapproved skill-registry cache entry: {entry}")
            validate_empty_file(entry, "skill-registry cache file")
    locks = home / "locks"
    if locks.exists():
        validate_regular_tree(locks, "Vibe lock directory")
        for path in locks.rglob("*"):
            if path.is_file():
                if not path.name.endswith(".lock"):
                    raise WorkerError(f"unapproved Vibe lock file: {path}")
                validate_empty_file(path, "Vibe lock file")

    session_ids: set[str] = set()
    logs = home / "logs"
    if not logs.exists():
        return session_ids
    regular_path(logs, "Vibe log directory", directory=True)
    for entry in logs.iterdir():
        if entry.name in ("vibe.log", "vibe-rs.log"):
            regular_path(entry, "Vibe log file")
        elif entry.name == "session":
            regular_path(entry, "session log directory", directory=True)
        else:
            raise WorkerError(f"unapproved Vibe log entry: {entry}")
    session = logs / "session"
    if not session.exists():
        return session_ids
    for entry in session.iterdir():
        if entry.name not in ("active", "unified", "continue-pointers", "plugins"):
            raise WorkerError(f"unapproved session-log entry: {entry}")
        regular_path(entry, "session-log directory", directory=True)
    active = session / "active"
    if active.exists():
        for entry in active.iterdir():
            if entry.name != ".registry":
                raise WorkerError(f"unapproved active-session entry: {entry}")
            validate_empty_file(entry, "active-session registry")
    unified = session / "unified"
    session_dirs: list[str] = []
    if unified.exists():
        for entry in unified.iterdir():
            if entry.is_dir() and not entry.is_symlink():
                validate_session_dir(entry, work, expected_effort)
                session_dirs.append(entry.name)
            else:
                if not entry.name.endswith(".lock"):
                    raise WorkerError(f"unapproved unified-session entry: {entry}")
                validate_empty_file(entry, "unified-session lock")
    if len(session_dirs) > 1:
        raise WorkerError(f"multiple session directories are not allowed in one WORK: {unified}")
    session_ids.update(session_dirs)
    pointers = session / "continue-pointers"
    if pointers.exists():
        entries = list(pointers.iterdir())
        if len(entries) != 1:
            raise WorkerError(f"expected exactly one Vibe continue pointer, got {len(entries)}: {pointers}")
        entry = entries[0]
        regular_path(entry, "continue pointer")
        if not re.fullmatch(r"[0-9a-f]{64}", entry.name):
            raise WorkerError(f"invalid continue-pointer name: {entry}")
        try:
            session_id = entry.read_text(encoding="utf-8").strip()
            parsed_id = uuid.UUID(session_id)
        except (OSError, UnicodeError, ValueError) as error:
            raise WorkerError(f"invalid continue pointer: {entry}") from error
        if str(parsed_id) != session_id or session_id not in session_ids:
            raise WorkerError(f"continue pointer leaves the validated lane: {entry}")
    plugins = session / "plugins"
    if plugins.exists():
        for entry in plugins.iterdir():
            if entry.name != "data":
                raise WorkerError(f"unapproved session plugin entry: {entry}")
            regular_path(entry, "session plugin data", directory=True)
        data_root = plugins / "data"
        if data_root.exists():
            for session_dir in data_root.iterdir():
                regular_path(session_dir, "plugin session directory", directory=True)
                try:
                    uuid.UUID(session_dir.name)
                except ValueError as error:
                    raise WorkerError(f"invalid plugin session directory: {session_dir}") from error
                for entry in session_dir.iterdir():
                    if entry.name != ".install-keys.json" or read_json_file(entry, "plugin install keys", maximum=4096) != {}:
                        raise WorkerError(f"unapproved session plugin data: {entry}")
    return session_ids


def load_config(home: Path, work: Path) -> tuple[Path, dict, bool, set[str]]:
    validate_vibe_home(home, work)
    config = home / "config.toml"
    created = False
    if config.is_symlink():
        raise WorkerError(f"refusing a symlinked worker config: {config}")
    if not config.exists():
        created = True
        template = existing_file(
            Path(os.environ.get("NANO_VIBE_WORKER_CONFIG", str(DEFAULT_CONFIG))),
            "worker config template",
        )
        template_data = read_toml_file(template, "worker config template")
        validate_worker_policy(template_data)
        try:
            with template.open("rb") as source, config.open("xb") as destination:
                shutil.copyfileobj(source, destination)
            config.chmod(0o600)
        except OSError as error:
            raise WorkerError(f"cannot create worker config {config}: {error}") from error
    data = read_toml_file(config, "worker config")
    validate_worker_policy(data)
    session_ids = validate_vibe_home(home, work)
    return config, data, created, session_ids


def freeze_config(work: Path, config: Path, created: bool) -> str:
    regular_path(config, "worker config")
    if config.stat().st_size > 1 << 20:
        raise WorkerError("worker config is too large")
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    binding = work / CONFIG_BINDING
    if binding.exists() or binding.is_symlink():
        regular_path(binding, "lane config binding")
        try:
            recorded = binding.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise WorkerError(f"cannot read lane config binding: {binding}") from error
        if recorded != digest + "\n":
            raise WorkerError(
                "persisted worker config differs from the initial lane binding; "
                "use a fresh WORK to change URL, profile or effort"
            )
    else:
        if not created:
            raise WorkerError("this preexisting lane config has no binding; use a fresh WORK")
        write_private_text(binding, digest + "\n", "lane config binding")
    return digest


def validate_config_identity(path: Path, expected_digest: str) -> None:
    """Revalidate the exact post-run config bytes and their original identity."""
    regular_path(path, "worker config")
    try:
        if path.stat().st_size > 1 << 20:
            raise WorkerError("worker config is too large")
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except WorkerError:
        raise
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, ValueError) as error:
        raise WorkerError(f"invalid post-run worker config {path}: {error}") from error
    validate_worker_policy(data)
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise WorkerError("worker config changed during the Vibe run")
    regular_path(path, "worker config")


def canonical_session_id(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise WorkerError(f"{label} must be a canonical session UUID")
    try:
        parsed = uuid.UUID(value)
    except ValueError as error:
        raise WorkerError(f"{label} must be a canonical session UUID") from error
    if str(parsed) != value:
        raise WorkerError(f"{label} must be a canonical session UUID")
    return value


def load_session_binding(work: Path, config_digest: str) -> dict | None:
    path = work / SESSION_BINDING
    if not path.exists() and not path.is_symlink():
        return None
    data = read_json_file(path, "lane session binding", maximum=4096)
    expect_keys(data, {"session_id", "config_sha256", "effort"}, "lane session binding")
    expect_values(data, {"config_sha256": config_digest}, "lane session binding")
    session_id = canonical_session_id(data["session_id"], "lane session binding.session_id")
    effort = data["effort"]
    if not isinstance(effort, str) or effort not in THINKING_LEVELS:
        raise WorkerError("lane session binding has an invalid effort")
    return {"session_id": session_id, "config_sha256": config_digest, "effort": effort}


def record_session_binding(
    work: Path, config_digest: str, session_id: str, effort: str, resume: bool
) -> None:
    path = work / SESSION_BINDING
    if resume:
        binding = load_session_binding(work, config_digest)
        if binding is None or binding["session_id"] != session_id or binding["effort"] != effort:
            raise WorkerError("lane session binding changed during the Vibe run")
        return
    if path.exists() or path.is_symlink():
        raise WorkerError("a new lane unexpectedly gained a session binding during the Vibe run")
    text = json.dumps(
        {"session_id": session_id, "config_sha256": config_digest, "effort": effort},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ) + "\n"
    write_private_text(path, text, "lane session binding")
    binding = load_session_binding(work, config_digest)
    if binding is None or binding["session_id"] != session_id or binding["effort"] != effort:
        raise WorkerError("cannot confirm the new lane session binding")


def validate_private_directories(work: Path) -> None:
    private_dir(work, existing_must_be_private=True)
    validate_empty_dir(work / "home", "private HOME")
    validate_empty_dir(work / "agents-home", "AGENTS_HOME")
    private_dir(work / "tmp")
    validate_regular_tree(work / "tmp", "private TMPDIR")
    private_dir(work / "prompts")
    private_dir(work / "exports")


def clean_environment(work: Path, home: Path) -> dict[str, str]:
    """Use a whitelist and explicit safe values; never inherit parent secrets."""
    private_home = work / "home"
    private_tmp = work / "tmp"
    agents_home = work / "agents-home"
    validate_empty_dir(private_home, "private HOME")
    private_dir(private_tmp)
    validate_regular_tree(private_tmp, "private TMPDIR")
    validate_empty_dir(agents_home, "AGENTS_HOME")
    return {
        "PATH": __import__('os').path.expandvars("$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(private_home),
        "AGENTS_HOME": str(agents_home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TMPDIR": str(private_tmp),
        "NO_PROXY": "127.0.0.1,localhost",
        "no_proxy": "127.0.0.1,localhost",
        "VIBE_HOME": str(home),
        "VIBE_TEST_DISABLE_KEYRING": "1",
        "VIBE_DEFAULT_APPROVAL_POLICY": "ask",
        "VIBE_ENABLE_AUTO_APPROVE": "false",
        "VIBE_BYPASS_TOOL_PERMISSIONS": "false",
        "VIBE_OUTSIDE_WORKDIR": "deny",
        "VIBE_ENABLE_BACKGROUND_PROCESSES": "false",
        "VIBE_ENABLE_SUBAGENTS": "false",
        "VIBE_INCLUDE_PROJECT_CONTEXT": "false",
        "VIBE_ENABLE_SYSTEM_TRUST_STORE": "false",
        "VIBE_STRICT_CONFIG": "1",
        "VIBE_ENABLE_NOTIFICATIONS": "false",
        "VIBE_ENABLE_OTEL": "false",
        "VIBE_EXPERIMENTAL_SHARED_APP_SERVER": "0",
        "VIBE_EXPERIMENTAL_TARGET_RUNTIME": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def parse_vibe_version(text: str) -> tuple[int, int, int]:
    match = re.search(r"\b(?:vibe\s+)?(\d+)\.(\d+)\.(\d+)\b", text, re.I)
    if not match:
        raise WorkerError(f"cannot parse Vibe version from {text!r}")
    return tuple(int(part) for part in match.groups())


def check_cli_version(cli: Path, env: dict[str, str]) -> None:
    try:
        result = subprocess.run(
            [str(cli), "--version"], text=True, capture_output=True,
            timeout=15, env=env, stdin=subprocess.DEVNULL, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise WorkerError(f"cannot check Vibe version: {error}") from error
    output = result.stdout + result.stderr
    if result.returncode:
        raise WorkerError(f"Vibe --version failed: {output.strip()}")
    version = parse_vibe_version(output)
    if version != SUPPORTED_VIBE_VERSION:
        raise WorkerError(
            f"Vibe {'.'.join(map(str, SUPPORTED_VIBE_VERSION))} exactly is required; got {version}"
        )


def check_server(api_base: str, profile: str, canonical: str) -> None:
    """Query the exact configured endpoint and fail closed on variant servers."""
    host, port = validate_loopback_url(api_base)
    connection = http.client.HTTPConnection(host, port, timeout=5)
    try:
        connection.request("GET", "/v1/models", headers={
            "Accept": "application/json", "X-Nano-Profile": profile,
        })
        response = connection.getresponse()
        raw = response.read((1 << 20) + 1)
        if response.status != 200:
            raise WorkerError(f"Nano status HTTP {response.status}: {raw[:400]!r}", 3)
        if len(raw) > 1 << 20:
            raise WorkerError("Nano status response is too large", 3)
    except WorkerError:
        raise
    except (OSError, http.client.HTTPException) as error:
        launcher = "nano-vibe-fast-turbo" if profile == "fast-turbo" else "nano-vibe-fast"
        raise WorkerError(
            f"Nano server is not ready at {api_base}; start {launcher} and wait for readiness: {error}",
            3,
        ) from error
    finally:
        connection.close()
    try:
        payload = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise WorkerError(f"invalid Nano status JSON: {error}", 3) from error
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list) or len(payload["data"]) != 1 or not isinstance(payload["data"][0], dict):
        raise WorkerError("Nano status must be an object with exactly one model in data", 3)
    status = payload["data"][0]
    if status.get("id") != canonical or status.get("profile") != profile:
        raise WorkerError(
            f"server/model mismatch at {api_base}: config needs {profile}/{canonical}, "
            f"server has {status.get('profile')}/{status.get('id')}",
            3,
        )
    if status.get("independent") is not True or type(status.get("lanes")) is not int or status["lanes"] != 4:
        raise WorkerError("Nano status must advertise an independent four-lane Fast server", 3)
    if status.get("weights") != "original":
        raise WorkerError(f"Nano weights must be original, got {status.get('weights')!r}", 3)
    concise = status.get("concise")
    if not isinstance(concise, dict) or type(concise.get("default_scale")) not in (int, float) or concise["default_scale"] != 0:
        raise WorkerError("Nano Concise default_scale must be 0 for Vibe workers", 3)
    if concise.get("think_only") is not True or concise.get("fingerprint") != CONCISE_FINGERPRINT:
        raise WorkerError("Nano Concise adapter identity mismatch", 3)
    limits = status.get("context_limits")
    if not isinstance(limits, dict) or any(type(limits.get(str(n))) is not int for n in range(1, 5)):
        raise WorkerError("Nano Fast context_limits are missing or invalid", 3)
    if not (
        limits["1"] == limits["2"] == 1048576
        and limits["3"] == 524288
        and 262144 <= limits["4"] <= 524288
    ):
        raise WorkerError(f"Nano Fast context_limits are invalid: {limits}", 3)


def positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise WorkerError(f"{name} must be an integer") from error
    if not 1 <= value <= 1000:
        raise WorkerError(f"{name} must be between 1 and 1000")
    return value


def positive_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name, str(default))
    try:
        value = float(raw)
    except ValueError as error:
        raise WorkerError(f"{name} must be a number") from error
    if not 0 < value <= 86400:
        raise WorkerError(f"{name} must be in (0, 86400]")
    return value


def validate_export(
    path: Path, api_base: str, canonical: str, work: Path,
    max_turns: int, time_limit: float, expected_effort: str,
) -> str:
    """Validate the complete effective export and return its bound session ID."""
    top_keys = {
        "config", "cost_usd", "ended_at", "error", "exit_code", "journal_dir",
        "limits", "outcome", "schema_version", "session_id", "started_at",
        "steps", "stop_reason", "usage", "vibe_version",
    }
    try:
        data = expect_shape(
            read_json_file(path, "worker export"), top_keys, {"warnings"}, "worker export"
        )
        session_id = canonical_session_id(data["session_id"], "worker export.session_id")
        version = parse_vibe_version(str(data["vibe_version"]))
        if version != SUPPORTED_VIBE_VERSION:
            raise WorkerError(f"export Vibe version {version} is unsupported")
        expect_values(data, {
            "outcome": "finished", "stop_reason": None, "error": None,
            "journal_dir": "session", "schema_version": 1, "exit_code": 0,
            "vibe_version": ".".join(map(str, SUPPORTED_VIBE_VERSION)),
        }, "worker export")
        for key in ("started_at", "ended_at"):
            if not isinstance(data[key], str) or not data[key]:
                raise WorkerError(f"worker export {key} is invalid")
        usage = expect_shape(data["usage"], {
            "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
        }, set(), "worker export usage")
        validate_usage(usage, "worker export usage")
        if type(data["steps"]) is not int or data["steps"] < 0:
            raise WorkerError("worker export steps is invalid")
        cost = data["cost_usd"]
        if type(cost) not in (int, float) or not 0 <= cost < float("inf"):
            raise WorkerError("worker export cost_usd is invalid")
        expect_exact(data["limits"], {
            "max_turns": max_turns, "max_price": None,
            "max_tokens": None, "time_limit_s": time_limit,
        }, "worker export limits")
        if "warnings" in data:
            if not isinstance(data["warnings"], list):
                raise WorkerError("worker export warnings must be a list")
            for warning in data["warnings"]:
                if isinstance(warning, str):
                    continue
                item = expect_shape(warning, {"message", "source"}, set(), "worker export warning")
                if not isinstance(item["message"], str) or not isinstance(item["source"], str):
                    raise WorkerError("worker export warning is invalid")
        config = data["config"]
        if not isinstance(config, dict):
            raise WorkerError("worker export has no effective config object")
        models = config.get("models")
        if not isinstance(models, dict) or not isinstance(models.get("nano"), dict):
            raise WorkerError("effective config models.nano must be an object")
        thinking = models["nano"].get("thinking")
        if not isinstance(thinking, str) or thinking not in THINKING_LEVELS:
            raise WorkerError("effective model has an invalid thinking level")

        expected = expect_shape(
            read_json_file(EFFECTIVE_EXPORT_TEMPLATE, "effective export reference"),
            top_keys, {"warnings"}, "effective export reference",
        )
        expected_config = expected["config"]
        if not isinstance(expected_config, dict):
            raise WorkerError("effective export reference has no config object")
        expected_config["allowed_models"] = [canonical]
        expected_config["models"]["nano"]["name"] = canonical
        expected_config["models"]["nano"]["thinking"] = expected_effort
        expected_config["session_logging"]["save_dir"] = str(work / "vibe-home" / "logs" / "session")
        for provider in expected_config["providers"]:
            if provider["name"] == "nano-vibe":
                provider["api_base"] = api_base
        expect_exact(config, expected_config, "effective config")
        return session_id
    except WorkerError as error:
        raise WorkerError(f"effective export validation failed: {error}", 4) from error
    except (KeyError, TypeError, AttributeError) as error:
        raise WorkerError(f"effective export validation failed: malformed shape: {error}", 4) from error


def run_worker(work_arg: str, prompt_arg: str) -> int:
    raw_work = Path(work_arg)
    reject_env_path(raw_work)
    if raw_work.is_symlink():
        raise WorkerError(f"refusing a symlinked WORK directory: {raw_work}")
    work = raw_work.resolve()
    reject_env_path(work)
    reject_project_config(work)
    private_dir(work, existing_must_be_private=True)
    home = work / "vibe-home"
    validate_work_file_links(work, home)
    lock_path = work / ".nano-vibe-worker.lock"
    reject_symlink(lock_path, "lane lock")
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise WorkerError(f"this lane is already running: {work}") from error

        config_path, config, created, session_ids = load_config(home, work)
        config_digest = freeze_config(work, config_path, created)
        binding = load_session_binding(work, config_digest)
        if binding is None:
            if session_ids:
                raise WorkerError("this lane has an unbound Vibe session; use a fresh WORK")
            resume = False
            bound_session = None
            bound_effort = None
        else:
            bound_session = binding["session_id"]
            bound_effort = binding["effort"]
            if session_ids != {bound_session}:
                raise WorkerError("lane session binding does not match its sole validated Vibe session")
            resume = True
            validate_vibe_home(home, work, expected_effort=bound_effort)
        profile, canonical, alias, default_effort, levels, api_base = provider_model(config)
        env = clean_environment(work, home)
        cli = existing_file(Path(os.environ.get("NANO_VIBE_CLI", DEFAULT_CLI)), "Vibe CLI")
        if not os.access(cli, os.X_OK):
            raise WorkerError(f"Vibe CLI is not executable: {cli}")
        check_cli_version(cli, env)
        check_server(api_base, profile, canonical)

        prompt = existing_file(Path(prompt_arg), "prompt file")
        regular_path(prompt, "prompt file")
        prompt_text = prompt.read_text(encoding="utf-8")
        prompts = work / "prompts"
        private_dir(prompts)
        prompt_copy = prompts / f"{uuid.uuid4().hex}.txt"
        with prompt_copy.open("x", encoding="utf-8") as handle:
            handle.write(prompt_text)
        prompt_copy.chmod(0o600)

        # Resume keeps the helper-bound effort; ignore even an invalid override.
        effort = bound_effort if resume else os.environ.get("NANO_VIBE_THINKING", default_effort)
        if effort not in levels:
            raise WorkerError(f"NANO_VIBE_THINKING={effort!r}; choose one of {levels}")
        max_turns = positive_int("NANO_VIBE_MAX_TURNS", 4)
        time_limit = positive_seconds("NANO_VIBE_TIME_LIMIT", 300.0)
        watchdog_grace = positive_seconds("NANO_VIBE_WATCHDOG_GRACE", WATCHDOG_GRACE_SECONDS)

        exports = work / "exports"
        private_dir(exports)
        output = exports / uuid.uuid4().hex
        reject_symlink(output, "export directory")
        latest = work / "latest-export.txt"
        status_path = work / "last-status.json"
        reject_symlink(latest, "export pointer")
        reject_symlink(status_path, "status file")

        command = [str(cli), "--workdir", str(work)]
        if resume:
            command.append("--continue")
        else:
            command.extend(["--model", alias, "--thinking", effort])
        command.extend([
            "--approval-policy", "ask", "--max-turns", str(max_turns),
            "--time-limit", str(time_limit), "--output-dir", str(output),
            "--prompt-file", str(prompt_copy),
        ])
        print(
            f"nano-vibe-worker: {'resume' if resume else 'new session'}; "
            f"profile={profile}; export={output}", file=sys.stderr, flush=True,
        )

        child: subprocess.Popen | None = None
        previous_handlers: dict[int, object] = {}
        pending_signals: list[int] = []

        def send_to_child(signum: int) -> None:
            if child is not None and child.poll() is None:
                try:
                    os.killpg(child.pid, signum)
                except (ProcessLookupError, PermissionError):
                    pass

        def forward(signum, _frame):
            if child is None:
                pending_signals.append(signum)
            else:
                send_to_child(signum)

        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous_handlers[signum] = signal.signal(signum, forward)
        timed_out = False
        try:
            child = subprocess.Popen(
                command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            for signum in pending_signals:
                send_to_child(signum)
            try:
                child_returncode = child.wait(timeout=time_limit + watchdog_grace)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child_returncode = child.wait()
        finally:
            for signum, previous in previous_handlers.items():
                signal.signal(signum, previous)

        returncode = 128 - child_returncode if child_returncode < 0 else child_returncode
        if timed_out:
            returncode = 124
        export_ready = False
        export_error = None
        if child_returncode == 0 and not timed_out:
            reject_symlink(output, "export directory")
            export = output / "export.json"
            if not export.is_file() or export.is_symlink():
                returncode = 4
                export_error = "child succeeded without a regular export.json"
            else:
                try:
                    validate_config_identity(config_path, config_digest)
                    if freeze_config(work, config_path, False) != config_digest:
                        raise WorkerError("worker config binding changed during the Vibe run")
                    export_session = validate_export(
                        export, api_base, canonical, work, max_turns, time_limit, effort
                    )
                    post_session_ids = validate_vibe_home(
                        home, work, expected_effort=effort
                    )
                    if len(post_session_ids) != 1:
                        raise WorkerError("a successful Vibe run must leave exactly one validated session")
                    post_session = next(iter(post_session_ids))
                    if export_session != post_session:
                        raise WorkerError("worker export session_id does not match the validated Vibe session")
                    if resume and post_session != bound_session:
                        raise WorkerError("a resumed Vibe run changed the helper-bound session identity")
                    validate_work_file_links(work, home)
                    validate_private_directories(work)
                    record_session_binding(work, config_digest, post_session, effort, resume)
                except WorkerError as error:
                    returncode = error.code
                    export_error = str(error)
                else:
                    export_ready = True
                    write_private_text(latest, str(output) + "\n", "export pointer")
            if export_error:
                print(f"nano-vibe-worker: {export_error}", file=sys.stderr)
        status = {
            "returncode": returncode, "child_returncode": child_returncode,
            "timed_out": timed_out, "export_ready": export_ready,
            "export_error": export_error, "resume": resume,
            "profile": profile, "api_base": api_base, "output_dir": str(output),
        }
        write_private_text(status_path, json.dumps(status, indent=2) + "\n", "status file")
        return returncode
    finally:
        os.close(lock_fd)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["--help"], ["-h"]):
        print(__doc__.strip())
        return 0
    if len(args) != 2:
        print("usage: nano-vibe-worker WORK_DIR PROMPT_FILE", file=sys.stderr)
        return 2
    try:
        return run_worker(args[0], args[1])
    except WorkerError as error:
        print(f"nano-vibe-worker: {error}", file=sys.stderr)
        return error.code
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, ValueError) as error:
        print(f"nano-vibe-worker: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
