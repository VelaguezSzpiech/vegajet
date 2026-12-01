#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Structured project state ledger and ticket capability filter for VegaJet."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# Tags that unconditionally exclude a ticket from Linux single-node gfx906 rig runs.
RIG_BLOCKING_TAGS: frozenset[str] = frozenset({"blocked:hw", "blocked:win"})

DEFAULT_LEDGER: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "rig_capabilities": ["gfx906", "linux", "pcie", "single_node"],
    "tickets": {
        "VJ-201": {
            "tags": ["unwired"],
            "reason": "GPU upload and serving wiring pending",
        },
        "VJ-216": {
            "tags": ["blocked:win"],
            "reason": "Requires Windows host run against a real node",
        },
        "VJ-301": {
            "tags": ["blocked:hw"],
            "reason": "Requires XGMI bridge hardware",
        },
        "VJ-304": {
            "tags": ["unwired"],
            "reason": "GPU sub4 kernels not yet wired into execution path",
        },
        "VJ-306": {
            "tags": ["unwired"],
            "reason": "GPU DMA/repack refill path not yet wired",
        },
        "VJ-307": {
            "tags": ["blocked:hw"],
            "reason": "Requires MI100 (gfx908) hardware",
        },
        "VJ-309": {
            "tags": ["unwired"],
            "reason": "RADV/gfx906 model-backed wiring pending",
        },
        "VJ-310": {
            "tags": ["blocked:hw"],
            "reason": "Requires Radeon VII on Windows hardware",
        },
        "VJ-311": {
            "tags": ["blocked:hw"],
            "reason": "Requires 2-box 10GbE rig",
        },
        "VJ-312": {
            "tags": ["blocked:hw"],
            "reason": "Requires gfx900 hardware",
        },
        "VJ-400": {
            "tags": ["unwired"],
            "reason": "GPU upload wiring pending",
        },
        "VJ-401": {
            "tags": ["blocked:hw"],
            "reason": "Requires 2-host RoCEv2 NICs",
        },
        "VJ-402": {
            "tags": ["blocked:hw", "unwired"],
            "reason": "Serve KV-ship flag unwired and requires 2-node GPU run",
        },
    },
    "refuted_hypotheses": [
        {
            "id": "HYP-001",
            "title": "64-multiple theory",
            "status": "refuted",
            "note": "Refuted; do not re-investigate 64-multiple alignment/padding as root cause.",
        }
    ],
}


def default_ledger() -> dict[str, Any]:
    """Return a deep copy of the built-in canonical state ledger."""
    return copy.deepcopy(DEFAULT_LEDGER)


def load_ledger(path: Path | None = None) -> dict[str, Any]:
    """Load state_ledger.json from path, or return the canonical default ledger."""
    if path is None or not path.exists():
        return default_ledger()
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "tickets" not in data:
        raise ValueError(f"Invalid state ledger format in {path}")
    return data


def save_ledger(ledger: dict[str, Any], path: Path) -> None:
    """Write the ledger dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2, sort_keys=True)
        fh.write("\n")


def normalize_ticket_list(raw_tickets: list[str]) -> list[str]:
    """Split comma/whitespace-separated ticket tokens and preserve order without duplicates."""
    result: list[str] = []
    seen: set[str] = set()
    for item in raw_tickets:
        for tok in item.replace(",", " ").split():
            ticket = tok.strip().upper()
            if ticket and ticket not in seen:
                seen.add(ticket)
                result.append(ticket)
    return result


def filter_runnable(
    tickets: list[str],
    ledger: dict[str, Any],
    *,
    exclude_unwired: bool = False,
) -> tuple[list[str], dict[str, list[str]]]:
    """Partition tickets into (runnable, excluded_map).

    Tickets tagged with any tag in RIG_BLOCKING_TAGS (`blocked:hw`, `blocked:win`)
    are always excluded. When `exclude_unwired=True`, tickets tagged `unwired`
    are also excluded.
    """
    excluded_tags = set(RIG_BLOCKING_TAGS)
    if exclude_unwired:
        excluded_tags.add("unwired")

    ledger_tickets: dict[str, Any] = ledger.get("tickets", {})
    runnable: list[str] = []
    excluded: dict[str, list[str]] = {}

    for ticket in normalize_ticket_list(tickets):
        entry = ledger_tickets.get(ticket)
        tags = entry.get("tags", []) if isinstance(entry, dict) else []
        matched = sorted(t for t in tags if t in excluded_tags)
        if matched:
            excluded[ticket] = matched
        else:
            runnable.append(ticket)
    return runnable, excluded


def tickets_by_tag(ledger: dict[str, Any]) -> dict[str, list[str]]:
    """Group ticket IDs by capability/status tag."""
    grouped: dict[str, list[str]] = {}
    for ticket_id, entry in sorted(ledger.get("tickets", {}).items()):
        for tag in entry.get("tags", []):
            grouped.setdefault(tag, []).append(ticket_id)
    return grouped


def set_ticket(
    ledger: dict[str, Any],
    ticket_id: str,
    tags: list[str],
    reason: str = "",
) -> None:
    """Add or update a ticket entry in the ledger."""
    norm_id = ticket_id.strip().upper()
    norm_tags = sorted({t.strip() for t in tags if t.strip()})
    ledger.setdefault("tickets", {})[norm_id] = {
        "tags": norm_tags,
        "reason": reason.strip(),
    }


def render_summary(ledger: dict[str, Any]) -> str:
    """Render a compact, compaction-proof markdown summary of the ledger."""
    grouped = tickets_by_tag(ledger)
    hw = grouped.get("blocked:hw", [])
    win = grouped.get("blocked:win", [])
    unwired = grouped.get("unwired", [])
    caps = ", ".join(ledger.get("rig_capabilities", []))
    refuted = ledger.get("refuted_hypotheses", [])

    lines = [
        "# VegaJet State Ledger Summary",
        "",
        f"- Rig capabilities: {caps or 'unspecified'}",
        f"- Tracked exclusions: {len(ledger.get('tickets', {}))} tickets "
        f"(blocked:hw={len(hw)}, blocked:win={len(win)}, unwired={len(unwired)})",
        f"- blocked:hw: {', '.join(hw) if hw else 'none'}",
        f"- blocked:win: {', '.join(win) if win else 'none'}",
        f"- unwired: {', '.join(unwired) if unwired else 'none'}",
        "",
        "## Refuted Hypotheses",
    ]
    if refuted:
        for hyp in refuted:
            lines.append(
                f"- {hyp.get('id', 'HYP')}: {hyp.get('title', '')} — {hyp.get('note', '')}"
            )
    else:
        lines.append("- none")
    return "\n".join(lines) + "\n"


def run_self_test() -> int:
    """Run built-in verification checks on the ledger and filtering logic."""
    ledger = default_ledger()
    expected_hw = {"VJ-301", "VJ-307", "VJ-312", "VJ-310", "VJ-401", "VJ-402", "VJ-311"}
    expected_win = {"VJ-216"}
    expected_unwired = {"VJ-201", "VJ-304", "VJ-306", "VJ-400", "VJ-402", "VJ-309"}

    grouped = tickets_by_tag(ledger)
    assert set(grouped.get("blocked:hw", [])) == expected_hw, f"hw mismatch: {grouped}"
    assert set(grouped.get("blocked:win", [])) == expected_win, f"win mismatch: {grouped}"
    assert set(grouped.get("unwired", [])) == expected_unwired, f"unwired mismatch: {grouped}"

    sample = ["VJ-105", "VJ-107", "VJ-216", "VJ-301", "VJ-307", "VJ-201", "VJ-402"]
    runnable, excluded = filter_runnable(sample, ledger)
    assert runnable == ["VJ-105", "VJ-107", "VJ-201"], f"unexpected runnable: {runnable}"
    assert set(excluded.keys()) == {"VJ-216", "VJ-301", "VJ-307", "VJ-402"}, (
        f"unexpected excluded: {excluded}"
    )

    runnable_wired, excluded_wired = filter_runnable(sample, ledger, exclude_unwired=True)
    assert runnable_wired == ["VJ-105", "VJ-107"], f"unexpected wired runnable: {runnable_wired}"
    assert "VJ-201" in excluded_wired, "VJ-201 should be excluded when exclude_unwired=True"

    summary = render_summary(ledger)
    assert "64-multiple theory" in summary, "refuted hypothesis missing from summary"
    assert "VJ-301" in summary and "VJ-216" in summary, "exclusions missing from summary"

    roundtrip = json.loads(json.dumps(ledger))
    assert roundtrip == ledger, "JSON round-trip mismatch"
    print("state_ledger.py self-test: PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage VegaJet state_ledger.json and filter rig-runnable tickets."
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Path to state_ledger.json (defaults to built-in canonical ledger if omitted/missing).",
    )
    parser.add_argument(
        "--write-ledger",
        type=Path,
        default=None,
        help="Write the active ledger to this JSON path.",
    )
    parser.add_argument(
        "--set-ticket",
        metavar="TICKET_ID",
        default=None,
        help="Add or update a ticket entry in the ledger (use with --tags and --write-ledger).",
    )
    parser.add_argument(
        "--tags",
        default="",
        help="Comma-separated capability/status tags for --set-ticket (e.g. blocked:hw,unwired).",
    )
    parser.add_argument(
        "--reason",
        default="",
        help="Human-readable reason for --set-ticket.",
    )
    parser.add_argument(
        "--filter-runnable",
        nargs="*",
        metavar="TICKET",
        default=None,
        help="Filter ticket IDs to rig-runnable tickets (excludes blocked:hw and blocked:win).",
    )
    parser.add_argument(
        "--exclude-unwired",
        action="store_true",
        help="Also exclude tickets tagged 'unwired' when running --filter-runnable.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a compact state summary.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON for --filter-runnable or --summary.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in verification assertions and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    ledger = load_ledger(args.ledger)

    if args.set_ticket:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        set_ticket(ledger, args.set_ticket, tags, args.reason)

    if args.write_ledger is not None:
        save_ledger(ledger, args.write_ledger)

    did_output = False
    if args.filter_runnable is not None:
        did_output = True
        candidates = (
            args.filter_runnable
            if len(args.filter_runnable) > 0
            else sorted(ledger.get("tickets", {}).keys())
        )
        runnable, excluded = filter_runnable(
            candidates, ledger, exclude_unwired=args.exclude_unwired
        )
        if args.json:
            print(json.dumps({"runnable": runnable, "excluded": excluded}, indent=2))
        else:
            for ticket in runnable:
                print(ticket)

    if args.summary:
        did_output = True
        if args.json:
            grouped = tickets_by_tag(ledger)
            payload = {
                "schema_version": ledger.get("schema_version", SCHEMA_VERSION),
                "rig_capabilities": ledger.get("rig_capabilities", []),
                "counts": {tag: len(ids) for tag, ids in sorted(grouped.items())},
                "by_tag": grouped,
                "refuted_hypotheses": ledger.get("refuted_hypotheses", []),
            }
            print(json.dumps(payload, indent=2))
        else:
            sys.stdout.write(render_summary(ledger))

    if not did_output and not args.write_ledger and not args.set_ticket:
        sys.stdout.write(render_summary(ledger))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
