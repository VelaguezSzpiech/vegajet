#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Validate one raw R03 archive or compare two or three. Never start a job."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect as c
from canary import read_peaks, sha
from compare import RANKS, require
import transcript


def decode(raw):
    def unique(rows):
        data = {}
        for key, value in rows:
            require(key not in data, "duplicate JSON key")
            data[key] = value
        return data
    def finite(_):
        raise ValueError("nonfinite evidence")
    def number(token):
        x = float(token)
        require(math.isfinite(x), "nonfinite evidence")
        return x
    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=number)


def admission(out, r):
    state = decode((out / "prequeue.json").read_bytes())
    require(state["mode"] == "managed" and state["grants_ownership"] is False and
            state["result"] == "preflight_passed" and state["jobs"] == [] and
            state["blocked_by"] == [] and c.same(state["requested"], [0,1,2]) and
            c.same(state["queue_clear_cards"], [0,1,2]), "incomplete TP3 admission")
    before = (out / "ready.frame").read_text()
    require(re.fullmatch(r"[1-9]\d* [1-9]\d* [1-9]\d* 0 [1-9]\d*\n", before),
            "malformed preflight frame")
    m, j, raw, _, ts = map(int, before.split())
    first, last = r["hardware_interval_ns"]
    require(m <= 56 and j < 78 and raw <= 116 and ts < r.get("client_started_ns",first) <= first,
            "unsafe admission or prequeue time")
    ready = decode((out / "ready.json").read_bytes())
    h, model = ready["health"], ready["models"]["data"][0]
    require(h["status"] == "ok" and h["model"] == model["id"] == "hy4.1-flash" and
            h["waiting"] == 0 and model["context_length"] == model["max_model_len"] == r["context"],
            "wrong ready profile")
    f = h["temperature"]
    require(len(f) == 5 and all(type(i) is int for i in f) and 0 < f[0] < 72 and
            0 < f[1] < 81 and 0 < f[2] < 126 and f[3] in (0,1) and
            first <= f[4] <= last, "invalid READY temperature")
    prev = first / 1e9
    for row in r["attempts"]:
        f = row["temperature"]
        end = row["start"] + row["wall"]
        require(len(f) == 5 and all(type(i) is int for i in f) and 0 < f[0] <= 65 and
                0 < f[1] <= 74 and 0 < f[2] <= 118 and f[3] == 0 and
                0 <= row["start"] - f[4]/1e9 <= .8 and
                prev <= row["start"] < end <= last/1e9, "unsafe or overlapping request")
        prev = end


def native_output(log,traces):
    """Reconstruct the native response and the independent best_bits summary."""
    require(not any(k in log for k in ("HY41Q07","HY41DECODE","HY41ROUND")),
            "unexpected diagnostic observer")
    prefixes=("HY41V2 BEGIN ","HY41V2 END ","MEASURED COPY entry ","case ask-","BITS entry ")
    lines=iter(line for line in log.splitlines() if line.startswith(prefixes))
    for key,t in traces.items():
        ids=[r["id"] for r in t["rows"]]
        n=t["begin"]["prompt"]
        require(next(lines,"").startswith(f"HY41V2 BEGIN case={key} ") and
                next(lines,"").startswith(f"HY41V2 END case={key} "),"unbound terminal case")
        if len(ids)>1:
            require(re.fullmatch(rf"MEASURED COPY entry 0 \S+ case {re.escape(key)}: .*",
                                 next(lines,"")),"unbound terminal counters")
        expected=f"case {key}: {n} tokens in, out: "+" ".join(map(str,ids))
        require(next(lines,"")==expected,"native token summary drift")
        # A 2048-token prompt takes its first logit from the tiled reader.
        # Only pass() rows feed keep_bits. Beyond 2048 the first committed
        # logit is recomputed by the verifier, so it contributes three words.
        rows=t["rows"][int(n==2048):]
        h=0xcbf29ce484222325
        for row in rows:
            for rank in RANKS:
                bits,token=row[rank]
                for b in struct.pack("<II",int(bits,16),token):
                    h=((h^b)*0x100000001b3)&((1<<64)-1)
        expected=f"BITS entry 0 case {key}: {len(rows)*3} best logits, hash {h:016x}"
        require(next(lines,"")==expected,"native rank digest drift")
    require(next(lines,None) is None,"trailing native output")


def check_run(out, receipt, *, synthetic=False):
    # The receipt SHA comes from the independently retained experiment ledger.
    # No server, launcher or collector code is loaded from the archived run.
    root = c.package.ROOT.parents[1]
    require(out.name.startswith(".synthetic-r03-") is synthetic, "synthetic evidence boundary")
    if synthetic:
        root=Path(os.environ.get("TMPDIR",str(root))).resolve(strict=True)
        require(root.is_relative_to(Path("/srv/dev-bulk")) and root!=Path("/srv/dev-bulk"),
                "synthetic scratch outside DEV_BULK")
    require(out.is_absolute() and out.parent == root and out.resolve() == out
            and out.stat().st_uid == os.getuid() and out.stat().st_mode & 0o077 == 0
            and all(p.is_file() and not p.is_symlink() and p.stat().st_uid == os.getuid()
                    and p.stat().st_nlink==1 and not p.stat().st_mode & 0o022
                    for p in out.iterdir()), "private run required")
    report = out / "live.json"
    raw = report.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == receipt, "unrecognized campaign receipt")
    r = decode(raw)
    require(r.get("synthetic_fixture", False) is synthetic and
            (synthetic or re.fullmatch("[a-z0-9][a-z0-9_-]{1,63}",out.name)), "synthetic evidence boundary")
    require(re.fullmatch("[a-f0-9]{32}",r["job"]), "noncanonical job")
    mode, ctx, phase = r["mode"], r["context"], r["phase"]
    cases = c.controls(phase, ctx)
    status = "COLLECTED" if len(cases) > 1 else "OBSERVATION_ONLY"
    require(r["stage"] == "protocol" and r["variant"] == "r03" and r["stock"] is True and
            r["reset"] is True and r["trace"] == 2 and r["status"] == status and
            r["drained"] is True and type(r["server_rc"]) is int and r["server_rc"] == 0
            and "collection_interval_ns" in r and "error" not in r and "shutdown_errors" not in r
            and type(r["expected_turns"]) is type(r["native_count"]) is int
            and r["expected_turns"] == r["native_count"] == len(cases)
            and r["require_pairs"] is (len(cases) > 1), "incomplete R03 run")
    require(mode in c.PINS, "unknown R03 arm")
    require(synthetic or r["pack"] == c.PINS[mode], "retired R03 acquisition profile")
    c.base_only(r, r["pack"], mode)
    pack = c.archive_pack(mode, r["pack"])
    identity = c.auth_pack(pack, mode, r["pack"])
    require(c.same(identity, r["identity"]) and r["launch"]["host"] == identity["host"],
            "package identity changed")
    hashes = {p.name: sha(p) for p in out.iterdir() if p != report}
    require(c.same(hashes, r["evidence_sha256"]) and hashes["server.log"] == r["server_sha256"],
            "run files changed")
    log = (out / "server.log").read_bytes().decode()
    for line in log.splitlines():
        if line.startswith(("HY41 live ", "HY41 hardware ", "HY41 final ")):
            require(type(decode(line.split(" ", 2)[2])) is dict, "malformed embedded receipt")
    for p in out.glob("*.json"):
        decode(p.read_bytes())
    plan = decode((out / "plan.json").read_bytes())
    require(plan.get("synthetic_fixture", False) is synthetic, "synthetic plan mismatch")
    if r["pack"] == c.PINS[mode] and r.get("source_sha256") == c.live.SOURCE_SHA:
        require(plan.get("weight_kind") == r.get("weight_kind") == "stock", "R03 plan mismatch weight_kind")
    for key in ("r03_boot", "variant", "mode", "phase", "identity", "scope",
                "expected_turns", "require_pairs"):
        require(key in plan and key in r and c.same(plan[key],r[key]),
                "R03 plan mismatch "+key)
    receipts = {"ready.frame", "prequeue.json", "ready.json", "plan.json"} | {
        f"{prefix}-{i:03}.json" for prefix in ("turn", "wire") for i in range(len(cases))}
    require(receipts == r["receipt_sha256"].keys(), "missing or extraneous receipt")
    expected = {**r["receipt_sha256"], "server.log": r["server_sha256"], "job.json": hashes["job.json"]}
    require(c.same(hashes, expected) and c.same(read_peaks(log), r["peaks"]) and r["peaks"][1] < 81,
            "unbound evidence or changed safety receipt")
    seconds, port = int(r["command"][2]), int(r["command"][6])
    require(0 < port <= 65535 and 180 <= seconds <= 21600 and
            r["command"] == [str(c.live.PROJECT / "card.sh"), "live", str(seconds), "30", "--",
                             str(c.live.PACK / "serve.sh"), str(port), str(ctx), "--stock",
                             "--reset-far-padding", "--trace-committed", "2"],
            "unexpected certification command")
    a = SimpleNamespace(stage="protocol",pin=r["pack"], phase=phase, mode=mode, ctx=ctx, seconds=seconds, out=out, sources=c.sources(),
                        trace=2, reset=True, overlay=False, prefix_ram=False)
    holder = SimpleNamespace(a=a, report=copy.deepcopy(r), port=port, frozen_files=r["receipt_sha256"],
                             _source_sha=c.live.SOURCE_SHA)
    if "channels" in r["launch"]:
        holder.started_ns = plan["client_started_ns"]
        holder.started_epoch_ns = plan["client_started_epoch_ns"]
    # snapshot checks launch order, job ownership, modes, command, port,
    # clean termination, matching arm, one verified host and pack lifecycle.
    transcript.snapshot(holder, log, pack, c.live.HERE)
    c.live.attest.telemetry(holder.report, log)
    c.base_only(holder.report, r["pack"], mode)
    require(c.same(holder.report, r), "hardware or receipt summary changed")
    admission(out, r)
    expected_inputs = c.live.attest.manifest(holder, c.live.PROJECT, pack, c.live.HERE)
    relocated = {}
    for key, value in expected_inputs.items():
        path = Path(key)
        if path.is_relative_to(pack):
            key = str(c.live.PACK / path.relative_to(pack))
        relocated[key] = value
    require(c.same(relocated, r["input_hashes"]), "source or launcher revision changed")
    arm = (pack / "build/engines/hy41/arm.txt").read_text().strip()
    traces, counters, files = c.check_turns(log, out, mode, ctx, phase, r["attempts"], r["pairs"], arm)
    native_output(log,traces)
    require(files <= r["receipt_sha256"].keys() and r["event_sha256"] ==
            {k: transcript.digest_trace(t) for k, t in traces.items()} and r["proposal_sha256"] ==
            {k: t["sha256"] for k, t in counters.items()}, "trace or proposal commitment mismatch")
    require(re.fullmatch("[a-f0-9]{64}", r["r03_boot"]) and
            c.digest({k: r[k] for k in ("variant", "mode", "phase", "identity", "r03_boot", "expected_turns",
                                      "require_pairs", "attempts", "pairs")}) == r["r03_sha256"],
            "R03 run outcome changed")
    require(all(v["commits_match"] and v["wire_match"] and v["diagnostic_match"] for v in r["pairs"]),
            "within-process drift")
    require(sha(report) == receipt and all(sha(out/name) == pin for name, pin in hashes.items()) and
            c.same(c.auth_pack(pack, mode, r["pack"]), identity),
            "run changed during replay")
    return r, traces


def combine(runs):
    modes = [r["mode"] for r, _ in runs]
    require(modes in (["control", "cut"], ["cut", "control"],
                      ["control", "cut", "control"], ["cut", "control", "cut"]),
            "supply separate alternating arms")
    require(len({r["job"] for r, _ in runs}) == len(runs), "reused lease")
    first = runs[0][0]
    previous = 0
    for r, _ in runs:
        require(r.get("synthetic_fixture", False) is first.get("synthetic_fixture", False)
                and r["r03_boot"] == first["r03_boot"], "different provenance or boot")
        start, end = r["hardware_interval_ns"]
        require(type(start) is type(end) is int and previous < r["client_started_ns"] <= start < end <= r["final_ns"],
                "measurements out of chronological order")
        previous = r["final_ns"]
    require(all(r["phase"] == first["phase"] and r["context"] == first["context"] for r, _ in runs),
            "different workloads")
    cells, exact = [], True
    for requests in zip(*(r["attempts"] for r, _ in runs), strict=True):
        comparisons = []
        for i in range(len(runs)):
            for j in range(i+1, len(runs)):
                left, right = requests[i], requests[j]
                x, y = runs[i][1][left["native_case"]], runs[j][1][right["native_case"]]
                verdict = c.pair(left, right, x, y)
                verdict.update(i=i, j=j)
                comparisons.append(verdict)
                exact &= verdict["commits_match"] and verdict["diagnostic_match"] and verdict["wire_match"]
        cells.append(dict(label=requests[0]["label"], prompt=requests[0]["prompt"],
                          input=requests[0]["sha256"], comparisons=comparisons,
                          cut=[s["terminal"]["shortened"] for s in requests],
                          reader_ms=[s["terminal"]["reader_ms"] for s in requests],
                          prompt_ms=[s["terminal"]["prompt_ms"] for s in requests],
                          queue_ms=[s["timings"]["queue_ms"] for s in requests],
                          first_token_ms=[s["timings"]["first_token_ms"] for s in requests],
                          wall_s=[s["wall"] for s in requests]))
    require(cells and any(any(row["cut"]) for row in cells), "no eligible terminal cut")
    return dict(status="EXACT_DIAGNOSTIC" if exact else "HOLD_DRIFT",
                synthetic_fixture=first.get("synthetic_fixture", False),
                r03_boot=first["r03_boot"], intervals=[r["hardware_interval_ns"] for r, _ in runs],
                scope="TP3 raw terminal cut, detailed tracing, no speed or release certification",
                phase=first["phase"], context=first["context"], arms=modes,
                jobs=[r["job"] for r, _ in runs], cells=cells)


def single(run):
    """One drained diagnostic is eligible for comparison, never a parity claim."""
    r,traces=run
    cells=[]
    for a in r["attempts"]:
        t=traces[a["native_case"]]
        terminal=a["terminal"]
        cells.append(dict(label=a["label"],prompt=a["prompt"],input=a["sha256"],
                          cut=terminal["shortened"],omitted=terminal["omitted"],kept=terminal["kept"],
                          reader_ms=terminal["reader_ms"],prompt_ms=terminal["prompt_ms"],
                          first_token_ms=a["timings"]["first_token_ms"],wall_s=a["wall"],
                          commits=len(t["rows"]),tiles=len(t["tiles"]),selections=len(t["selections"])))
    return dict(status="OBSERVATION_ONLY",synthetic_fixture=r.get("synthetic_fixture",False),
                scope="One raw diagnostic. Cross-arm parity and performance are untested.",
                arm=r["mode"],job=r["job"],pack=r["pack"],phase=r["phase"],context=r["context"],
                cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("OUT", "LIVE_SHA256"))
    args = parser.parse_args()
    require(1<=len(args.run)<=3, "one to three runs required")
    runs=[check_run(Path(out),pin) for out,pin in args.run]
    result=single(runs[0]) if len(runs)==1 else combine(runs)
    result["live_sha256"] = [pin for _, pin in args.run]
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "EXACT_DIAGNOSTIC" else 1


if __name__ == "__main__":
    sys.exit(main())
