#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""LastKV local qualification: capture concurrent API probes, then gate evidence.

This orchestrates explicitly started, loopback-only servers; it never starts a
GPU process or asserts that an experimental server supports LastKV. A captured
API probe is not a GPU qualification without independent allocator/VRAM and
adapted-reference/task evidence from the same run. See --help.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import statistics
import threading
import time
import urllib.parse
import urllib.request

SLOTS = 16
STAGES = (128000, 250000, 500000)
BASE_CONTEXT = 118000
GIB = 1 << 30
CAP = 302 * GIB // 10
SHA = re.compile(r"[0-9a-f]{64}\Z")


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump(path, obj):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def nonnegative_int(x):
    return type(x) is int and x >= 0


def finite_number(x):
    return type(x) in (int, float) and math.isfinite(x)


def sha(x):
    return isinstance(x, str) and SHA.fullmatch(x) is not None


def check_url(url):
    u = urllib.parse.urlsplit(url)
    require(u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1")
            and not u.username and not u.password and not u.query and not u.fragment
            and u.path in ("", "/") and u.port is not None,
            "use an explicitly started loopback HTTP server with a port")
    return url.rstrip("/")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def one_chat(url, model, fixture, max_tokens, barrier, origin):
    barrier.wait(timeout=30)
    start = time.monotonic() - origin
    first = last = None
    emitted = ""
    reasoning = ""
    usage = {}
    finish = None
    tools = []
    body = {"model": model, "messages": fixture["messages"], "temperature": 0,
            "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    if fixture.get("tools"):
        body["tools"] = fixture["tools"]
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                a = delta.get("content") or ""
                b = delta.get("reasoning_content") or ""
                t = delta.get("tool_calls") or []
                if a or b or t:
                    last = time.monotonic() - origin
                    first = last if first is None else first
                emitted += a
                reasoning += b
                tools.extend(t)
                finish = choice.get("finish_reason") or finish
    n = usage.get("completion_tokens")
    require(nonnegative_int(n) and nonnegative_int(usage.get("prompt_tokens")), "server did not report usage")
    expected = fixture["expected_substring"]
    # Retrieval smoke is deliberately a separate check from the full model-quality tests.
    recall = expected in emitted
    duration = last - first if first is not None and last is not None else 0
    return {"fixture_id": fixture["id"], "start_s": start, "first_s": first,
            "last_s": last, "end_s": time.monotonic() - origin,
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": n,
            "client_decode_tps": (n - 1) / duration if n > 1 and duration > 0 else 0,
            "recall_pass": recall, "finish_reason": finish,
            "output_sha256": hashlib.sha256(emitted.encode()).hexdigest()}


def capture(args):
    url = check_url(args.url)
    require(sha(args.artifact_sha256) and sha(args.fixture_sha256), "artifact and fixture SHA-256 required")
    raw = Path(args.fixture).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == args.fixture_sha256, "fixture SHA mismatch")
    fixtures = json.loads(raw)
    require(isinstance(fixtures, list) and len(fixtures) == SLOTS, "exactly 16 prompt fixtures required")
    ids = set()
    for f in fixtures:
        require(isinstance(f, dict) and isinstance(f.get("id"), str) and f["id"] not in ids,
                "unique fixture IDs required")
        ids.add(f["id"])
        require(isinstance(f.get("messages"), list) and f["messages"] and
                isinstance(f.get("expected_substring"), str) and bool(f["expected_substring"]),
                "each fixture needs messages and an expected retrieval substring")
    barrier = threading.Barrier(SLOTS)
    origin = time.monotonic()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=SLOTS) as pool:
        jobs = [pool.submit(one_chat, url, args.model, f, args.max_tokens, barrier, origin) for f in fixtures]
        for f, job in zip(fixtures, jobs):
            try:
                results.append(job.result())
            except Exception as e:
                # Store only exception class, not raw server response/prompt/path.
                results.append({"fixture_id": f["id"], "error_type": type(e).__name__})
    dump(args.out, {"schema": 1, "kind": "api_capture", "run_id": args.run_id,
                    "context": args.context, "slots": SLOTS, "max_tokens": args.max_tokens,
                    "artifact_sha256": args.artifact_sha256, "fixture_sha256": args.fixture_sha256,
                    "clients": results})
    return 0 if all("error_type" not in r for r in results) else 1


def evidence_pair(api, telemetry, stage, target_tps, require_reference):
    require(api.get("kind") == "api_capture" and api.get("schema") == 1, "unrecognized capture")
    require(telemetry.get("kind") == "operator_measured_mi50" and telemetry.get("schema") == 1,
            "actual local telemetry evidence required; simulations are not qualification")
    for field in ("run_id", "artifact_sha256", "context", "slots", "fixture_sha256"):
        require(api.get(field) == telemetry.get(field), f"capture/telemetry {field} mismatch")
    require(isinstance(api.get("run_id"), str) and api["run_id"] and sha(api.get("artifact_sha256"))
            and sha(api.get("fixture_sha256")), "missing run identity")
    require(api.get("context") == stage and api.get("slots") == SLOTS, "stage/slot mismatch")
    require(telemetry.get("tp") == 3 and telemetry.get("device") == "gfx906"
            and telemetry.get("active_slots_peak") == SLOTS, "actual TP3 gfx906 16-slot evidence required")
    require(isinstance(telemetry.get("evidence_ref"), str) and telemetry["evidence_ref"], "telemetry provenance missing")
    require(telemetry.get("telemetry_covers_entire_run") is True, "peak telemetry must cover whole run")
    require(telemetry.get("mutable_kv_host_bytes") == 0 and type(telemetry.get("mutable_kv_host_bytes")) is int,
            "mutable KV must remain on GPU; missing/positive spill does not pass")
    require(telemetry.get("routed_expert_host_bytes") == 0 and type(telemetry.get("routed_expert_host_bytes")) is int,
            "routed experts must remain on GPU; missing/positive spill does not pass")
    require(telemetry.get("parked_slots_peak") == 0 and type(telemetry.get("parked_slots_peak")) is int,
            "no parking allowed during swarm qualification")
    peaks = telemetry.get("rank_peak_bytes")
    require(isinstance(peaks, list) and len(peaks) == 3 and all(nonnegative_int(n) and 0 < n <= CAP for n in peaks),
            "all three observed rank peaks must be within 30.2 GiB")
    clients = api.get("clients")
    require(isinstance(clients, list) and len(clients) == SLOTS, "missing 16-client capture")
    require(len({x.get("fixture_id") for x in clients}) == SLOTS and all(x.get("fixture_id") for x in clients),
            "duplicate or missing client identity")
    max_tokens = api.get("max_tokens")
    require(nonnegative_int(max_tokens) and max_tokens >= 64, "capture must request ≥64 generated tokens")
    for c in clients:
        require("error_type" not in c, "one client failed")
        p, n = c.get("prompt_tokens"), c.get("completion_tokens")
        require(nonnegative_int(p) and nonnegative_int(n) and n >= 64 and n <= max_tokens and
                stage - max_tokens - 512 <= p and p + n <= stage, "observed context/decode length not exercised")
        require(c.get("recall_pass") is True and c.get("finish_reason") in ("stop", "length"), "retrieval or completion failed")
        s, f, l, e = (c.get(k) for k in ("start_s", "first_s", "last_s", "end_s"))
        require(all(finite_number(x) for x in (s, f, l, e)) and 0 <= s <= f < l <= e, "invalid client timing")
        approx = (n-1)/(l-f)
        require(finite_number(c.get("client_decode_tps")) and math.isclose(approx, c["client_decode_tps"], rel_tol=1e-6),
                "decode throughput inconsistent with capture")
        require(approx >= target_tps, f"one client missed {target_tps:g} tok/s target")
    require(max(c["start_s"] for c in clients) < min(c["end_s"] for c in clients), "requests did not overlap")
    require(max(c["first_s"] for c in clients) < min(c["last_s"] for c in clients),
            "all 16 clients must overlap in decode, not just HTTP request lifetime")
    quality = telemetry.get("quality") or {}
    require(quality.get("omp_behavior_pass") is True and quality.get("tool_json_pass") is True and
            quality.get("cache_rollback_pass") is True and isinstance(quality.get("evidence_ref"), str)
            and quality["evidence_ref"], "missing real OMP/tool/cache rollback quality evidence")
    if require_reference:
        require(quality.get("reference") == "lastkv_adapted_checkpoint" and
                nonnegative_int(quality.get("ref_tokens")) and quality["ref_tokens"] == 640 and
                nonnegative_int(quality.get("same_tokens")) and 630 <= quality["same_tokens"] <= 640 and
                finite_number(quality.get("mean_kl")) and 0 <= quality["mean_kl"] < .002,
                "adapted-checkpoint parity needs ≥630/640 tokens and mean KL <0.002")
    return {"context": stage, "rank_peak_gib": [n/GIB for n in peaks],
            "min_chat_tps": min(c["client_decode_tps"] for c in clients),
            "median_chat_tps": statistics.median(c["client_decode_tps"] for c in clients)}


def matched_250k(stock, candidate, stock_tel, candidate_tel):
    """Absolute gate results are not a claim against stock at the same context."""
    for k in ("fixture_sha256", "max_tokens", "context", "slots"):
        require(stock.get(k) == candidate.get(k), f"matched 250K control differs: {k}")
    require(set(c["fixture_id"] for c in stock["clients"]) == set(c["fixture_id"] for c in candidate["clients"]),
            "matched 250K control needs the same independent workloads")
    require(stock["run_id"] != candidate["run_id"] and stock["artifact_sha256"] != candidate["artifact_sha256"],
            "stock and adapted 250K controls must be distinct runs and artifacts")
    a = evidence_pair(stock, stock_tel, 250000, 0, False)
    b = evidence_pair(candidate, candidate_tel, 250000, 0, True)
    return {"stock": a, "candidate": b,
            "min_chat_tps_delta": b["min_chat_tps"] - a["min_chat_tps"],
            "rank_peak_gib_saved": [x-y for x, y in zip(a["rank_peak_gib"], b["rank_peak_gib"])]}


def gate(args):
    baseline_api = load(args.baseline_capture)
    baseline = evidence_pair(baseline_api, load(args.baseline_telemetry), BASE_CONTEXT, 0, False)
    required = STAGES[:STAGES.index(args.through)+1]
    require(len(args.candidate) == len(required), "supply each candidate stage in order, not just the largest")
    candidate = []
    artifact = None
    run_ids = {baseline_api["run_id"]}
    control = None
    comparison = None
    if args.stock_250k:
        require(args.through >= 250000, "250K control needs a 250K candidate")
        control = tuple(map(load, args.stock_250k))
        require(control[0].get("artifact_sha256") == baseline_api["artifact_sha256"] and control[0].get("run_id") not in run_ids,
                "250K control must use the same stock artifact as 118K and a fresh run ID")
        run_ids.add(control[0]["run_id"])
    for stage, paths in zip(required, args.candidate):
        api, tel = map(load, paths)
        require(api.get("run_id") not in run_ids, "duplicate qualification run ID")
        run_ids.add(api.get("run_id"))
        artifact = api.get("artifact_sha256") if artifact is None else artifact
        require(api.get("artifact_sha256") == artifact, "candidate build/weights identity changed between stages")
        candidate.append(evidence_pair(api, tel, stage, args.target_tps, True))
        if stage == 250000 and control:
            comparison = matched_250k(control[0], api, control[1], tel)
    print(json.dumps({"status": "evidence_gate_pass", "through": args.through, "baseline": baseline,
                      "candidate": candidate, "matched_stock_250k": comparison, "scope": "operator-provided local telemetry and quality evidence; not an independent hardware attestation or performance forecast"}, indent=2))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="command", required=True)
    c = sp.add_parser("capture", help="explicit local HTTP load test; run only after authorized server/lease setup")
    for s in ("url", "model", "fixture", "fixture-sha256", "artifact-sha256", "run-id", "out"):
        c.add_argument("--"+s, required=True)
    c.add_argument("--context", type=int, choices=(BASE_CONTEXT,)+STAGES, required=True)
    c.add_argument("--max-tokens", type=int, default=128)
    g = sp.add_parser("gate", help="validate stage captures against independent operator telemetry and quality evidence")
    g.add_argument("--baseline-capture", required=True)
    g.add_argument("--baseline-telemetry", required=True)
    g.add_argument("--candidate", nargs=2, action="append", metavar=("CAPTURE", "TELEMETRY"), required=True)
    g.add_argument("--stock-250k", nargs=2, metavar=("CAPTURE", "TELEMETRY"),
                   help="matched stock control for comparative claims; omit if only testing absolute qualification")
    g.add_argument("--through", type=int, choices=STAGES, required=True)
    g.add_argument("--target-tps", type=float, default=60)
    args = p.parse_args()
    try:
        require(not hasattr(args, "target_tps") or finite_number(args.target_tps) and args.target_tps > 0, "invalid target speed")
        require(not hasattr(args, "max_tokens") or 64 <= args.max_tokens < args.context, "invalid max tokens")
        return capture(args) if args.command == "capture" else gate(args)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"NOT QUALIFIED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
