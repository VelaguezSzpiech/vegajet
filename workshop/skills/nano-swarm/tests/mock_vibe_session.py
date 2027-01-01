"""Create a minimal, canonical Vibe 3.2.10 generation-0 session for unit tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8") + b"\n"


def write_canonical(path: Path, value: object) -> bytes:
    raw = canonical(value)
    path.write_bytes(raw)
    return raw


def usage() -> dict:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cached_input_tokens": 0}


def write_session(home: Path, work: Path, session_id: str, effort: str = "max") -> None:
    session = home / "logs" / "session" / "unified" / session_id
    generation = session / "generations" / "0000000000000000"
    journal = session / "journal"
    generation.mkdir(parents=True, exist_ok=True)
    journal.mkdir(parents=True, exist_ok=True)

    metadata = {
        "cwd": str(work),
        "origin_cwd": None,
        "active_model": "nano",
        "agent_name": "ask",
        "approval_policy": "",
        "reasoning_effort": effort,
        "completion_catalogue": None,
        "root_session_id": session_id,
        "parent_session_id": None,
        "subagent_spawn_key": None,
        "subagent_template_digest": None,
        "subagent_policy_ceiling_digest": None,
        "external_import": None,
        "hook_bindings": [{
            "id": "builtin:agents_md",
            "point": "post_tool_call",
            "order": 0,
            "selector": {"type": "always"},
        }],
    }
    identity = {
        "kind": "root",
        "session_id": session_id,
        "root_session_id": session_id,
        "parent_session_id": None,
        "depth": 0,
    }
    checkpoint = {
        "checkpoint_version": 1,
        "compaction_count": 0,
        "context": {"messages": []},
        "notifications": [],
        "turn": {"type": "idle"},
    }
    projection = {
        "projection_state_version": 1,
        "session_id": session_id,
        "snapshot": {
            "activeCallbacks": [],
            "format": "harness.public-session-state/v1",
            "history": {"cursor": {"after": None, "before": None}, "entries": [], "range": "latest"},
            "latestTurn": None,
            "session": {
                "contextUsage": None,
                "createdAt": 0,
                "id": session_id,
                "parentSessionId": None,
                "preview": "",
                "rootSessionId": session_id,
                "status": {"type": "idle"},
                "title": None,
                "titleSource": "auto",
                "tokenUsage": None,
                "updatedAt": 0,
            },
            "turnQueue": {"items": [], "maxItems": 32, "paused": False},
        },
        "snapshot_sequence": 0,
        "watermark": 0,
    }
    runtime = {
        "actions": [],
        "callbacks": [],
        "children": [],
        "command_receipts": [],
        "core_capabilities": None,
        "core_last_input_id": 0,
        "core_plugins": None,
        "core_settings": None,
        "core_system_instructions": None,
        "core_task_id": None,
        "identity": identity,
        "import_provenance": None,
        "lifecycle": {"type": "active"},
        "parent_command_receipts": {},
        "pending_transition": None,
        "plugin_lock": {"lock_version": 1, "plugins": [], "snapshot_digest": None},
        "processes": [],
        "provider_operations": [],
        "runtime_state_version": 3,
        "session_id": session_id,
        "session_metadata": metadata,
        "snapshot_sequence": 0,
        "storage_lifetime": "persistent",
        "subagents": None,
        "submitted_process_notifications": [],
    }

    references = {}
    for key, filename, document, chunks in (
        ("checkpoint", "checkpoint.json", checkpoint, []),
        ("projection_state", "projection-state.json", projection, []),
        ("runtime_state", "runtime-state.json", runtime, None),
    ):
        raw = write_canonical(generation / filename, document)
        reference = {
            "path": filename,
            "sha256": hashlib.sha256(raw[:-1]).hexdigest(),
            "chunks": chunks,
        }
        if key == "checkpoint":
            reference["checkpoint_version"] = 1
        references[key] = reference

    manifest = {
        **references,
        "created_at": "2027-01-01T00:00:00.000Z",
        "execution_state": "quiescent",
        "generation": "0000000000000000",
        "interop_export": None,
        "manifest_version": 1,
        "recovery_journal_segment": {
            "first_sequence": 1,
            "path": "journal/0000000000000001.jsonl",
        },
        "session_id": session_id,
        "snapshot_sequence": 0,
    }
    manifest_raw = write_canonical(generation / "manifest.json", manifest)
    current = {
        "generation": "0000000000000000",
        "manifest_sha256": hashlib.sha256(manifest_raw[:-1]).hexdigest(),
        "session_id": session_id,
        "snapshot_sequence": 0,
        "store_format": "mistral.vibe.unified-session-store/v1",
        "store_format_minor": 10,
    }
    current_raw = write_canonical(session / "CURRENT", current)
    journal_path = journal / "0000000000000001.jsonl"
    journal_path.write_bytes(b"")

    listing = {
        "summary_version": 1,
        "entry": {
            "session_id": session_id,
            "key": {
                "current_sha256": hashlib.sha256(current_raw[:-1]).hexdigest(),
                "journal_path": "journal/0000000000000001.jsonl",
                "journal_size": 0,
                "journal_mtime_ns": str(journal_path.stat().st_mtime_ns),
            },
            "session": {
                "id": session_id,
                "rootSessionId": session_id,
                "parentSessionId": None,
                "title": None,
                "titleSource": "auto",
                "preview": "",
                "status": {"type": "idle"},
                "createdAt": 0,
                "updatedAt": 0,
                "tokenUsage": None,
                "contextUsage": None,
            },
            "metadata": metadata,
            "identity": identity,
            "import_provenance": None,
        },
    }
    write_canonical(session / "listing-summary.json", listing)

    meta = {
        "session_id": session_id,
        "parent_session_id": None,
        "start_time": "2027-01-01T00:00:00+00:00",
        "end_time": "2027-01-01T00:00:00+00:00",
        "git_commit": None,
        "git_branch": None,
        "environment": {"working_directory": str(work)},
        "origin_directory": str(work),
        "username": "worker",
        "child_sessions": [],
        "loops": [],
        "title": None,
        "title_source": "auto",
        "bumped_at": "2027-01-01T00:00:00+00:00",
        "pinned_at": None,
        "archived_at": None,
        "unseen_at": "2027-01-01T00:00:00+00:00",
        "seen_at": None,
        "experiments": None,
        "config": {"active_model": "nano", "model_name": "mistral-5-nano"},
        "runtime_path": "session_api",
        "context_tokens": 0,
        "context_tokens_position": 0,
        "runtime": "local",
        "first_prompt_preview": None,
        "import_provenance": None,
        "created_worktree": None,
        "project": None,
        "artifacts": [],
        "dismissed_artifacts": [],
        "worktrees": [],
        "owed_replies": [],
        "retried_turn_ids": [],
        "awaiting_answer_from": None,
        "spawned_by_session_id": None,
        "started_by_session_id": None,
        "earlier_session_ids": [],
        "cleared_into": None,
        "started_session_ids": [],
        "pending_context_notes": [],
        "repository_root": None,
        "checkout_root": None,
        "skill_pins": [],
        "context_usage": usage(),
        "token_usage": usage(),
    }
    (session / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (session / "scheduled-loops.json").write_text(
        json.dumps({"format": "vibe.scheduled-loops/v1", "loops": []}, indent=2) + "\n",
        encoding="utf-8",
    )
