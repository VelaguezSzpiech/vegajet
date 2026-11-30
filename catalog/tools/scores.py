#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Daily benchmark-score refresh for the VegaJet model catalog (VJ-214).

Reads a score feed (a JSON document produced by the vj-eval exporter or a
benchmark export step) and writes the values into the catalog. Accuracy rules
from ``docs/specs/MODEL_ADVISOR.md`` are enforced here, not in the renderer:

* a score never appears without ``source`` and ``date``;
* ``kind`` is ``public`` or ``measured``, and ``measured`` requires at least
  one ``community_vj_eval`` entry for that model;
* a cell the feed does not mention is left untouched, so an hourly discovery
  PR and a daily score PR never fight over the same fields.

Feed format (``vegajet-score-feed/1``)::

  {"schema": "vegajet-score-feed/1",
   "entries": [{"id": "qwen3-235b-a22b",
                "scores": {"coding": {"value": 71.2, "source": "livecodebench 2025-11",
                                      "date": "2026-11-29", "kind": "public"}},
                "community_vj_eval": []}]}

  python3 catalog/tools/scores.py --catalog catalog.json --feed scores.json \\
      --out catalog.json --json

Exit codes: 0 success, 2 an input failure (bad feed, unlabelled score).
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone

FEED_SCHEMA = "vegajet-score-feed/1"
CATALOG_SCHEMA = "vegajet-catalog/1"
GOALS = ("coding", "reasoning", "chat")
KINDS = ("public", "measured")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ScoreError(Exception):
    """An input failure that must stop the publishing job."""


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_document(path, what):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise ScoreError("cannot read %s %s: %s" % (what, path, exc.strerror or exc))
    except ValueError as exc:
        raise ScoreError("%s %s is not valid JSON: %s" % (what, path, exc))


def validate_cell(model_id, goal, cell):
    """Return the normalised score cell or raise ScoreError."""
    if not isinstance(cell, dict):
        raise ScoreError("%s.%s: score is not an object" % (model_id, goal))
    value = cell.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScoreError("%s.%s: value must be a number" % (model_id, goal))
    if not 0.0 <= float(value) <= 100.0:
        raise ScoreError("%s.%s: value %.3f is outside 0..100" % (model_id, goal, value))
    source = cell.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ScoreError("%s.%s: a score needs a source (benchmark name + version)"
                         % (model_id, goal))
    date = cell.get("date")
    if not isinstance(date, str) or not _DATE.match(date):
        raise ScoreError("%s.%s: a score needs an ISO date (YYYY-MM-DD)" % (model_id, goal))
    kind = cell.get("kind")
    if kind not in KINDS:
        raise ScoreError("%s.%s: kind must be one of %s" % (model_id, goal, ", ".join(KINDS)))
    out = {"value": float(value), "source": source.strip(), "date": date, "kind": kind}
    if "suite" in cell:
        out["suite"] = str(cell["suite"])
    return out


def apply_feed(catalog, feed, updated_at=None, strict=False):
    """Merge a validated feed into a catalog document.

    Returns (catalog, report) where report has updated/skipped/warnings.
    """
    if not isinstance(feed, dict) or feed.get("schema") != FEED_SCHEMA:
        raise ScoreError("feed does not declare schema %s" % FEED_SCHEMA)
    if not isinstance(catalog, dict) or catalog.get("schema") not in (None, CATALOG_SCHEMA):
        raise ScoreError("catalog does not declare schema %s" % CATALOG_SCHEMA)
    entries = feed.get("entries")
    if not isinstance(entries, list):
        raise ScoreError("feed has no \"entries\" array")
    models = {m.get("id"): m for m in catalog.get("models") or [] if isinstance(m, dict)}
    report: dict = {"updated": [], "skipped": [], "warnings": []}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise ScoreError("feed entry without a string id")
        model_id = entry["id"]
        target = models.get(model_id)
        if target is None:
            report["skipped"].append(model_id)
            if strict:
                raise ScoreError("feed entry '%s' is not in the catalog" % model_id)
            continue
        community = entry.get("community_vj_eval")
        if community is not None:
            if not isinstance(community, list):
                raise ScoreError("%s: community_vj_eval must be an array" % model_id)
            target["community_vj_eval"] = community
        have_measured = bool(target.get("community_vj_eval"))
        cells = entry.get("scores")
        if not isinstance(cells, dict):
            raise ScoreError("%s: scores must be an object" % model_id)
        scores = target.setdefault("scores", {})
        for goal, cell in cells.items():
            if goal not in GOALS:
                raise ScoreError("%s: unknown score goal '%s' (known: %s)"
                                 % (model_id, goal, ", ".join(GOALS)))
            normalised = validate_cell(model_id, goal, cell)
            if normalised["kind"] == "measured" and not have_measured:
                raise ScoreError("%s.%s: kind=measured needs a community_vj_eval entry"
                                 % (model_id, goal))
            scores[goal] = normalised
            report["updated"].append("%s.%s" % (model_id, goal))
    if report["updated"]:
        catalog["generated_at"] = updated_at or now_utc()
    if report["skipped"]:
        report["warnings"].append("not in the catalog: %s" % ", ".join(report["skipped"]))
    return catalog, report


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Daily benchmark score refresh for the VegaJet catalog (VJ-214).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--feed", required=True, help="score feed JSON")
    ap.add_argument("--out", help="write the refreshed catalog here (default: --catalog)")
    ap.add_argument("--strict", action="store_true",
                    help="fail when a feed id is not in the catalog")
    ap.add_argument("--dry-run", action="store_true", help="report without writing")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        catalog = load_document(args.catalog, "catalog")
        feed = load_document(args.feed, "score feed")
        catalog, report = apply_feed(catalog, feed, strict=args.strict)
        out = args.out or args.catalog
        if not args.dry_run:
            with open(out, "w", encoding="utf-8") as handle:
                json.dump(catalog, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
        report["catalog"] = out
        report["dry_run"] = bool(args.dry_run)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print("scores: %d cell(s) updated, %d model(s) skipped -> %s%s"
                  % (len(report["updated"]), len(report["skipped"]), out,
                     " (dry run)" if args.dry_run else ""))
            for warning in report["warnings"]:
                print("warning: %s" % warning, file=sys.stderr)
        return 0
    except ScoreError as exc:
        print("vegajet catalog-scores: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
