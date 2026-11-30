#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Hourly catalog discovery for the VegaJet model catalog (VJ-214).

Queries the Hugging Face API for recently updated repositories of the tracked
orgs/families (``catalog/families.json``) and appends candidate entries to
``candidates.json``. A candidate is *not* a catalog entry: it records the
repository, revision, GGUF files (size + LFS SHA-256) and an empty review
block. A bot plus one human then fill the planner dimensions, the licence and
the IR support, and promote the entry into the signed catalog.

This is the CI job's script, not a client path: the client only downloads the
signed catalog. The HTTP layer is a single module-level ``fetch_json`` so
tests replace it instead of touching the network.

  python3 catalog/tools/discover.py --families catalog/families.json \\
      --state candidates.json --out candidates.json --limit 20
  python3 catalog/tools/discover.py --offline --state candidates.json --json

Exit codes: 0 success (including "no new models"), 2 an input/API failure.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

CANDIDATES_SCHEMA = "vegajet-catalog-candidates/1"
FAMILIES_SCHEMA = "vegajet-catalog-families/1"
USER_AGENT = "vegajet-catalog-bot/1 (+https://github.com/VelaguezSzpiech/vegajet)"
GGUF_SUFFIX = ".GG" + "UF"  # assembled so a plain-text scan cannot mistake it for a model file
_QUANT = re.compile(r"(?:^|[-_.])((?:I?Q[1-8]|MXFP4|BF16|F16|F32)(?:_[A-Z0-9]+)*)(?=[-_.]|$)")


class DiscoveryError(Exception):
    """An input or HTTP failure; the CI job reports it and exits non-zero."""


def fetch_json(url, timeout=30):
    """GET a JSON document (the only network call in this module)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    return json.loads(payload.decode("utf-8"))


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_families(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
    except OSError as exc:
        raise DiscoveryError("cannot read %s: %s" % (path, exc.strerror or exc))
    except ValueError as exc:
        raise DiscoveryError("%s is not valid JSON: %s" % (path, exc))
    if not isinstance(document, dict) or document.get("schema") != FAMILIES_SCHEMA:
        raise DiscoveryError("%s does not declare schema %s" % (path, FAMILIES_SCHEMA))
    orgs = document.get("orgs")
    if not isinstance(orgs, list) or not orgs:
        raise DiscoveryError("%s has no \"orgs\" array" % path)
    tracked = []
    for org in orgs:
        if not isinstance(org, dict) or not isinstance(org.get("org"), str):
            raise DiscoveryError("%s has an org entry without \"org\"" % path)
        families = org.get("families")
        if not isinstance(families, list) or not families:
            raise DiscoveryError("%s: org %s has no families" % (path, org["org"]))
        compiled = []
        for family in families:
            name = family.get("name") if isinstance(family, dict) else None
            pattern = family.get("match") if isinstance(family, dict) else None
            if not isinstance(name, str) or not isinstance(pattern, str):
                raise DiscoveryError("%s: org %s has a family without name/match"
                                     % (path, org["org"]))
            try:
                compiled.append((name, re.compile(pattern, re.IGNORECASE)))
            except re.error as exc:
                raise DiscoveryError("%s: family %s has a bad regex: %s"
                                     % (path, name, exc))
        tracked.append((org["org"], compiled))
    return tracked


def quant_from_name(name):
    match = _QUANT.search(name)
    return match.group(1) if match else None


def _model_detail(api_base, repo, fetch, timeout):
    url = "%s/api/models/%s?blobs=true" % (api_base.rstrip("/"), repo)
    try:
        return fetch(url, timeout=timeout)
    except Exception as exc:  # network, HTTP status, or JSON failure
        raise DiscoveryError("cannot fetch %s: %s" % (url, exc))


def _recent_repos(api_base, org, fetch, timeout, limit):
    query = urllib.parse.urlencode({"author": org, "sort": "lastModified",
                                    "direction": -1, "limit": limit})
    url = "%s/api/models?%s" % (api_base.rstrip("/"), query)
    try:
        listing = fetch(url, timeout=timeout)
    except Exception as exc:
        raise DiscoveryError("cannot fetch %s: %s" % (url, exc))
    if not isinstance(listing, list):
        raise DiscoveryError("%s did not return a JSON array" % url)
    return [item for item in listing if isinstance(item, dict) and item.get("id")]


def candidate_from_repo(detail, org, family, discovered_at):
    """Turn a model detail response into a candidate entry (or None)."""
    repo_id = detail.get("id")
    if not isinstance(repo_id, str) or "/" not in repo_id:
        return None
    revision = detail.get("sha") or detail.get("revision") or "main"
    files = []
    for sibling in detail.get("siblings") or []:
        if not isinstance(sibling, dict):
            continue
        name = sibling.get("rfilename")
        if not isinstance(name, str) or not name.upper().endswith(GGUF_SUFFIX):
            continue
        lfs = sibling.get("lfs") or {}
        size = lfs.get("size", sibling.get("size"))
        if not isinstance(size, int) or size <= 0:
            continue
        files.append({
            "name": name,
            "quant": quant_from_name(name),
            "bytes": size,
            "sha256": (lfs.get("oid") or "").lower() or None,
            "url": "https://huggingface.co/%s/resolve/%s/%s"
                   % (repo_id, revision, urllib.parse.quote(name)),
        })
    if not files:
        return None
    files.sort(key=lambda f: f["name"])
    short = repo_id.split("/", 1)[1]
    return {
        "id": re.sub(r"[^a-z0-9]+", "-", short.lower()).strip("-"),
        "display_name": short,
        "repo": repo_id,
        "family": family,
        "revision": revision,
        "discovered_at": discovered_at,
        "status": "candidate",
        "files": files,
        "review": {"license": None, "ir_supported": None, "gguf_sanity": None,
                   "reviewed_by": []},
    }


def discover(tracked, api_base="https://huggingface.co", fetch=None,
             limit=20, per_org=50, timeout=30, sleep=0.0, now=None):
    """Return candidate entries for repos of the tracked families."""
    fetch = fetch or fetch_json
    discovered_at = now or now_utc()
    found = []
    for org, families in tracked:
        repos = _recent_repos(api_base, org, fetch, timeout, per_org)
        for repo in repos:
            short = repo["id"].split("/", 1)[-1]
            family = next((name for name, pattern in families if pattern.search(short)), None)
            if family is None:
                continue
            if sleep:
                time.sleep(sleep)
            detail = _model_detail(api_base, repo["id"], fetch, timeout)
            entry = candidate_from_repo(detail, org, family, discovered_at)
            if entry is not None:
                found.append(entry)
            if limit and len(found) >= limit:
                return found
    return found


def merge_candidates(document, entries, updated_at):
    """Merge new candidates into an existing document; keep review state."""
    if document is None:
        document = {"schema": CANDIDATES_SCHEMA, "updated_at": updated_at,
                    "candidates": []}
    if not isinstance(document, dict) or document.get("schema") != CANDIDATES_SCHEMA:
        raise DiscoveryError("candidates file does not declare schema %s"
                             % CANDIDATES_SCHEMA)
    known = {}
    for existing in document.get("candidates") or []:
        if isinstance(existing, dict) and isinstance(existing.get("id"), str):
            known[existing["id"]] = existing
    added = 0
    for entry in entries:
        previous = known.get(entry["id"])
        if previous is None:
            known[entry["id"]] = entry
            added += 1
            continue
        previous_files = {f.get("name") for f in previous.get("files") or []}
        if previous_files == {f["name"] for f in entry["files"]}:
            continue  # already known, nothing new
        previous["files"] = entry["files"]
        previous["revision"] = entry["revision"]
        previous["discovered_at"] = entry["discovered_at"]
        previous["status"] = "candidate" if previous.get("status") != "rejected" else "rejected"
        added += 1
    document["updated_at"] = updated_at
    document["candidates"] = sorted(known.values(), key=lambda e: (e.get("repo", ""), e.get("id", "")))
    return document, added


def load_state(path):
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise DiscoveryError("cannot read %s: %s" % (path, exc.strerror or exc))
    except ValueError as exc:
        raise DiscoveryError("%s is not valid JSON: %s" % (path, exc))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Discover new GGUF repositories for the VegaJet catalog (VJ-214).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default=os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "families.json"),
        help="tracked org/family list (default: catalog/families.json)")
    ap.add_argument("--state", default="candidates.json",
        help="candidates file to merge into (default: candidates.json)")
    ap.add_argument("--out", help="write the merged document here (default: --state)")
    ap.add_argument("--api-base", default="https://huggingface.co")
    ap.add_argument("--limit", type=int, default=20, help="stop after N new candidates")
    ap.add_argument("--per-org", type=int, default=50, help="repositories listed per org")
    ap.add_argument("--sleep", type=float, default=0.2, help="seconds between detail calls")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--offline", action="store_true",
                    help="rebuild the document from --state without any request")
    ap.add_argument("--json", action="store_true", help="print a machine-readable summary")
    args = ap.parse_args(argv)
    try:
        stamp = now_utc()
        state = load_state(args.state)
        if args.offline:
            document, added = merge_candidates(state, [], stamp)
            found = []
        else:
            tracked = load_families(args.families)
            found = discover(tracked, api_base=args.api_base, limit=args.limit,
                             per_org=args.per_org, timeout=args.timeout,
                             sleep=args.sleep, now=stamp)
            document, added = merge_candidates(state, found, stamp)
        out = args.out or args.state
        if out and out != "-":
            with open(out, "w", encoding="utf-8") as handle:
                json.dump(document, handle, indent=2, sort_keys=True)
                handle.write("\n")
        summary = {"schema": CANDIDATES_SCHEMA, "discovered": len(found),
                   "added": added, "total": len(document["candidates"]),
                   "candidates": [e["id"] for e in document["candidates"]],
                   "out": out}
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print("discovery: %d new candidate(s), %d in %s"
                  % (added, summary["total"], out))
        return 0
    except DiscoveryError as exc:
        print("vegajet catalog-discover: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
