#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Collect one real R03 arm using the approved, sealed card.sh live path only."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
HY = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HY / "campaign")]
import live
from canary import write, sha
from cases import boundary, Case, module
from compare import compare, require
import proposals
from transcript import canonical, digest_trace, same
import package_r03 as package
from r03_trace import parse

STOPS = {120000, 120025}  # Start and end sentinels in the pinned tokenizer.
LEGACY = {
    "control": "627b54d3c0b538248fbe8d553323d24fe437a0f9d1927f0f38f43a251168a0fa",
    "cut": "e0676b848d03f16f6c8be720961ed7e3a19fdd15add2bffae69b72a71e81ae73",
}
CHANNELS = {
    "control": "e83e04d88ed1127213ed2b299f4e2b45277482e4d8f6faf762276568cd56eabf",
    "cut": "2f2e8982ff33f6b08732e9e9d339ffaf784be454770aeccfa23c1eac7945fdad",
}
PINS = {
    "control": "df002d0dc3941ea39abc3a6227d24026afe67d0fd94845ea63b1ddfab524cb47",
    "cut": "f9389bfd477bf32a3b698406f8c9ebb847d7d0ab3a80d9fab7ed81ddbe35617e",
}
HISTORICAL_SPLIT = {
    "control": "8f91e82a4fcee3bfea5318be28c36d4dfe5acb66311aa3ae26f9f2b01fbe832f",
    "cut": "32c71c57e81bf757d0a7c813f4a54062941dd3924803546fbbb6acc0f57ee0b1",
}
HISTORICAL_TIMED = {
    "control": "ba30a6d145bf6b1392a704b7502d52beb19ef066542af5da0263f632a369c9a1",
    "cut": "d31d4c97003d331de617a5ff50e9134b587eafe69289d3071b65dd204b2fc0fa",
}
BASE_ONLY = dict(base="e036f983a73e4b892e2aea9791804e903fc99fa47e5bef047869091ccce9a137",
                 per_rank=197, d02=False)


def base_only(report, pin, mode):
    require("selector" not in report, "R03 base-only selector")
    expected = {PINS[mode]:package.PAIRED_GUARD, HISTORICAL_SPLIT[mode]:package.SPLIT_GUARD}
    if pin in expected:
        require(report.get("guard_sha256") == expected[pin] and
                same(report.get("loaded_modules"), BASE_ONLY), "R03 base-only registration")


def archive_pack(mode, pin):
    require(mode in PINS and pin in (PINS[mode],HISTORICAL_SPLIT[mode],HISTORICAL_TIMED[mode],
                                     CHANNELS[mode],LEGACY[mode]), "unreviewed R03 pack")
    if pin == LEGACY[mode]:
        return package.ROOT / (mode + "-3-sealed")
    revision = {PINS[mode]:"channels5-a", HISTORICAL_SPLIT[mode]:"channels3-a",
                HISTORICAL_TIMED[mode]:"channels2-a", CHANNELS[mode]:"channels1-a"}[pin]
    return package.ROOT.parent / "boot1511" / revision / mode


PHASES = {
    "first": (2049,),  # One observation. No intra-process comparison claimed.
    "canary": (2633, 2633),
    "history": (2633, 3497, 2633, 3497),
    "edges": (2048, 2049, 2052, 2112, 2113, 2176, 2177, 2049),
    "fallback": (2633, 2633, 2633),  # Force the middle request through ordinary drafted prefill.
    "8k": (8191, 8192, 8193, 8192),
    "64k": (65536, 65536),
    "stripe": (190463, 190464, 190465, 190464),
    "258k": (258048,),
    "980k": (980144,),
    "reserve": (), "last": (),
}


def controls(phase, ctx):
    require(ctx in (262144, 524288, 1048576) and phase in PHASES, "unsupported R03 phase")
    lengths = {"last": (ctx-1,), "reserve": (ctx-4096,)}.get(phase, PHASES[phase])
    budget = 1 if phase == "last" else 12
    require(all(n + budget <= ctx for n in lengths), "insufficient native context")
    return [Case("r03-" + phase, f"{i:02}-{n}", boundary(n),
                 phase == "fallback" and i == 1, "off", budget) for i, n in enumerate(lengths)]


def auth_pack(pack, mode, pin):
    reference = archive_pack(mode, pin)
    require(pin == sha(pack / "live.sha256") and (pack == reference or pin == PINS[mode]),
            "unreviewed or retired R03 pack")
    require(pack.resolve() == pack and pack.stat().st_uid == os.getuid() and
            pack.stat().st_mode & 0o077 == 0, "private R03 package required")
    paths = {}
    for row in (pack / "live.sha256").read_text().splitlines():
        digest, name = row.split("  ", 1)
        p = pack / name
        require(name not in paths and not Path(name).is_absolute() and ".." not in Path(name).parts
                and Path(name).as_posix() == name and p.is_file() and p.resolve() == p
                and sha(p) == digest, "R03 package mismatch " + name)
        paths[name] = digest
    files = set()
    for p in pack.rglob("*"):
        # seal.py preserves the source tree's group mode on copy. Require
        # the private enclosing package and disallow links out of it.
        require(not p.is_symlink() and (p.is_dir() or (p.is_file() and p.stat().st_nlink == 1)) and
                p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o002,
                "unsafe R03 asset or permissions")
        name = p.relative_to(pack).as_posix()
        if p.is_file() and not re.fullmatch(r"shutdown\.[a-f0-9]{32}",name):
            files.add(name)
    require(files == paths.keys() | {"live.sha256"}, "unsealed R03 dependency")
    require(not any(k.startswith("build/engines/hy41/mod/d02/") for k in paths), "R03 prohibits D02 modules")
    build = pack / "build/engines/hy41"
    result = package.identify(build, mode)
    if pin == PINS[mode]:
        require(result["runtime"] == package.PAIRED_RUNTIME[mode] and
                result["guard"] == package.PAIRED_GUARD == live.attest.PAIRED_GUARD,
                "wrong paired watcher profile")
    elif pin == HISTORICAL_SPLIT[mode]:
        require(result["runtime"] == package.SPLIT_RUNTIME[mode] and
                result["guard"] == package.SPLIT_GUARD, "wrong split startup guard profile")
    elif pin == HISTORICAL_TIMED[mode]:
        require(result["runtime"] == package.TIMED_RUNTIME[mode] and
                result["guard"] == package.TIMED_GUARD, "wrong startup guard profile")
    elif pin == CHANNELS[mode]:
        require(result["runtime"] == package.PULSE_RUNTIME[mode] and
                result["guard"] == live.attest.PULSE_GUARD, "wrong guard profile")
    require((pack / "COMMIT").read_text() == result["host"] + "\n", "host receipt disagrees")
    return result


def sources():
    return [HERE / name for name in ("collect.py", "r03_trace.py", "package_r03.py", "reader_cut.hpp",
                                     "reader_cut.patch", "assemble.sh", "raw5.sha256")] + list(package.HELPERS)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


@lru_cache(maxsize=1)
def tokenizer():
    # Both R03 modes retain this exact parser and tokenizer from raw5.
    root = package.REFERENCE
    require(sha(root / "runtime.sha256") == package.RUNTIME, "unrecognized parser manifest")
    entries = package.verify(root)
    require(entries["hy41_text.py"] == package.BASE["hy41_text.py"], "unexpected parser")
    text = module(root / "hy41_text.py")
    return text.Parser, text.Tokenizer(str(root / "tokenizer.json"))


def expected_text(ids, finish):
    parser, tok = tokenizer()
    native = parser(tok, False)
    chunks = [piece for token in ids for kind,piece in native.feed(token) if kind == "content"]
    chunks.extend(piece for kind,piece in native.end(finish) if kind == "content")
    require(not native.calls, "tool call in raw completion")
    return "".join(chunks)


def wire(case, trace, reply, counter, arm):
    """Check all ranks, hidden EOS, declared request and visible response."""
    ident = case.identity()
    n = len(case.prompt)
    b, e = trace["begin"], trace["end"]
    require(b["input"] == ident["input"] and b["prompt"] == n and b["budget"] == case.budget
            and b["drafts"] == int(case.drafts) and b["cache"] == case.cache == "off",
            "wrong native prompt, length or draft policy")
    require(reply["object"] == "text_completion" and reply["model"] == "hy4.1-flash" and
            re.fullmatch(r"cmpl-[a-f0-9]{32}", reply["id"]) and type(reply["created"]) is int,
            "noncanonical completion")
    choice, = reply["choices"]
    ids = reply["token_ids"]
    finish = choice["finish_reason"]
    require(type(choice["index"]) is int and choice["index"] == 0 and type(choice["text"]) is str
            and type(ids) is list and all(type(v) is int and v not in STOPS for v in ids)
            and finish == e["reason"], "unexpected wire token, stop or choice")
    committed = [row["id"] for row in trace["rows"]]
    eos = committed[-1] if finish == "stop" else None
    require((finish == "length" and committed == ids and len(ids) == case.budget)
            or (eos in STOPS and committed == ids + [eos]), "unexplained token or native EOS")
    require(set(choice) == {"index", "finish_reason", "text"} and
            choice["text"] == expected_text(ids, finish), "completion content detached from IDs")
    usage = dict(prompt_tokens=n, completion_tokens=len(ids), total_tokens=n+len(ids),
                 prompt_tokens_details=dict(cached_tokens=0))
    require(same(usage, reply["usage"]), "incorrect usage or hidden cache reuse")
    tm = reply["timings"]
    require(tm["prefix_source"] == "miss" and type(tm["reused_tokens"]) is int
            and tm["reused_tokens"] == 0 and "tool_retries" not in tm and
            type(tm["prompt_ms"]) is int and tm["prompt_ms"] > 0 and all(
                type(tm[k]) in (int, float) and math.isfinite(tm[k]) and tm[k] >= 0
                for k in ("queue_ms", "decode_ms", "first_token_ms")), "invalid HTTP timings")
    if case.drafts:
        require(e["offered"] > 0, "missing draft work on the fallback request")
    proposals.validate(trace, tm, counter, arm)
    return dict(**ident, ids=ids, eos=eos, usage=usage, finish=finish, timings=tm,
                response_id=reply["id"], text_sha256=hashlib.sha256(choice["text"].encode()).hexdigest())


def pair(a, b, x, y):
    require(a["sha256"] == b["sha256"], "cannot pair different token inputs")
    result = compare(x, y)
    require(set(x["tiles"]) == set(y["tiles"]) and set(x["selections"]) == set(y["selections"]),
            "unpaired diagnostic state")
    result.update(control=a["label"], label=b["label"], n=a["prompt"], commits_required=True,
                  wire_match=all(same(a[k], b[k]) for k in ("ids", "eos", "finish", "usage", "text_sha256")))
    return result


def repeated(attempts, traces):
    pairs, first = [], {}
    for right in attempts:
        group = (right["sha256"], right["budget"])
        if group in first:
            left = first[group]
            pairs.append(pair(left, right, traces[left["native_case"]], traces[right["native_case"]]))
        else:
            first[group] = right
    return pairs


def check_turns(log, out, mode, ctx, phase, attempts, pairs, arm):
    traces, receipts = parse(log, mode, ctx)
    counters = proposals.parse(log)
    cases = controls(phase, ctx)
    names = [s["native_case"] for s in attempts]
    require(names and list(traces) == names and len(names) == len(cases), "native order or turn count")
    require(list(counters) == [name for name in names if traces[name]["end"]["count"] > 1],
            "missing or extra proposal receipts")
    files = {f"{p}-{i:03}.json" for i in range(len(names)) for p in ("turn", "wire")}
    require({p.name for p in out.iterdir() if p.name.startswith(("turn-", "wire-"))} == files,
            "unexpected turn receipts")
    for i, (case, name, attempt) in enumerate(zip(cases, names, attempts, strict=True)):
        response = json.loads((out / f"wire-{i:03}.json").read_bytes())
        row = wire(case, traces[name], response, counters.get(name), arm)
        row.update(native_case=name, terminal=receipts[name], temperature=attempt["temperature"],
                   start=attempt["start"], wall=attempt["wall"])
        require(same(row, attempt) and same(row, json.loads((out / f"turn-{i:03}.json").read_bytes())),
                "response or turn changed")
    require(len({s["response_id"] for s in attempts}) == len(names), "duplicate HTTP request")
    require(same(repeated(attempts, traces), pairs), "paired outcome changed")
    count = sum(x["shortened"] for x in receipts.values())
    require((count > 0) == (mode == "cut"), "wrong R03 activation")
    return traces, counters, files


class Campaign:
    def __init__(self, client, identity, arm):
        self.c, self.a, self.arm = client, client.a, arm
        self.c.final_check = self.final_check
        self.cases = controls(self.a.phase, self.a.ctx)
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        require(re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", boot),
                "missing boot evidence for monotonic timing")
        self.c.report.update(variant="r03", mode=self.a.mode, phase=self.a.phase, identity=identity,
                             r03_boot=digest(boot),
                             expected_turns=len(self.cases), require_pairs=len(self.cases) > 1,
                             scope="raw far-reader diagnostic, no performance certification")
        self.credit = None

    def frozen(self):
        return digest({k: self.c.report[k] for k in ("variant", "mode", "phase", "identity",
                       "r03_boot", "expected_turns", "require_pairs", "attempts", "pairs")})

    def turn(self, case):
        c, a = self.c, self.a
        frame = c.cool()
        require(c.end - time.monotonic() > len(case.prompt)/110 + case.budget/30 + 4,
                "insufficient guarded lease time")
        i = len(c.report["attempts"])
        start = time.monotonic()
        result = c.request("/v1/completions", case.request())
        wall = time.monotonic() - start
        file = f"wire-{i:03}.json"
        write(a.out/file, result)
        c.bind(file)
        # Native end is flushed before the HTTP reply. The ordered proposal
        # counters are bound by Client.remember() before issuing another turn.
        traces, receipts = parse(c.log.read_bytes().decode(), a.mode, a.ctx)
        names = list(traces)
        require(len(names) == i+1 and names[:-1] == list(c.frozen_events), "unexpected generation")
        key = names[-1]
        c.remember(key, traces[key])
        row = wire(case, traces[key], result, c.frozen_copy.get(key), self.arm)
        row.update(native_case=key, terminal=receipts[key], temperature=frame, start=start, wall=wall)
        file = f"turn-{i:03}.json"
        write(a.out/file, row)
        c.bind(file)
        c.trace_count += 1
        c.report["attempts"].append(row)
        c.report["pairs"] = repeated(c.report["attempts"], traces)
        print(case.label, "cut", receipts[key]["shortened"], "reader ms", receipts[key]["reader_ms"],
              "commits", len(traces[key]["rows"]), flush=True)

    def run(self):
        for case in self.cases:
            self.turn(case)
        self.credit = self.frozen()
        self.final_check(self.c.log.read_bytes().decode())

    def final_check(self, log):
        c, a = self.c, self.a
        r = c.report
        require(self.credit and self.credit == self.frozen(), "incomplete or changed R03 report")
        traces, counters, files = check_turns(log, a.out, a.mode, a.ctx, a.phase,
                                             r["attempts"], r["pairs"], self.arm)
        require(len(traces) == c.trace_count and list(traces) == list(c.frozen_events)
                and all(digest_trace(t) == c.frozen_events[k] for k, t in traces.items())
                and same(counters, c.frozen_copy), "late native or proposal changes")
        require(all(name in c.frozen_files and not (a.out / name).is_symlink()
                    and sha(a.out/name) == c.frozen_files[name] for name in files), "receipt substitution")
        r.update(event_sha256=c.frozen_events, proposal_sha256={k: v["sha256"] for k, v in counters.items()},
                 r03_sha256=self.credit)
        return len(traces)


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--live", required=True, action="store_true")
    p.add_argument("--mode", choices=PINS, required=True)
    p.add_argument("--phase", choices=PHASES, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ctx", type=int, choices=(262144, 524288, 1048576), required=True)
    p.add_argument("--seconds", type=int, required=True)
    p.add_argument("--reset", required=True, action="store_true")
    p.add_argument("--trace", required=True, choices=(2,), type=int)
    p.set_defaults(stage="protocol", variant="r03", prefix_ram=False, overlay=False)
    a = p.parse_args(argv)
    a.sources = sources()
    require(a.pin == PINS[a.mode], "incorrect R03 seal")
    cases = controls(a.phase, a.ctx)
    require(max(180, 90 + sum(4 + len(c.prompt)/110 + c.budget/30 for c in cases)) <= a.seconds <= 21600,
            "invalid lease limit for this diagnostic")
    return a


def main():
    os.umask(0o077)
    a = options()
    identity = auth_pack(live.PACK, a.mode, a.pin)
    arm = (live.BUILD / "arm.txt").read_text().strip()
    c = live.initialize(a)
    campaign = Campaign(c, identity, arm)
    with c.opened():
        campaign.run()
    return 0 if c.report["status"] in ("COLLECTED", "OBSERVATION_ONLY") else 1


if __name__ == "__main__":
    sys.exit(main())
