# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the TP3 terminal prefill and the one-row verifier, including a real absent head."""
import hashlib
import math
import re
import struct

from compare import parse_line, read_trace, require, RANKS, TILE_KEYS


_MARKERS = ("HY41V2", "HY41R03", "PROMPT case ", "MEASURED SWITCH", "MEASURED PROMPT")
_MS = r"([0-9]+\.[0-9])"
_COUNTS = {
    # (context, true rows > 64) -> retained and omitted launches on each rank.
    # From the authenticated release planner, both pacing modes.
    (262144, False): (1747, 35), (262144, True): (1795, 35),
    (524288, False): (1787, 36), (524288, True): (1835, 36),
    (1048576, False): (1787, 36), (1048576, True): (1835, 36),
}


def descriptors(n, ctx):
    require(ctx in (262144, 524288, 1048576) and 2048 < n < ctx, "cut outside verified domain")
    return _COUNTS[ctx, (n-1) % 128 >= 64]


def _events(log):
    for line in log.splitlines(keepends=True):
        if any(s in line for s in _MARKERS):
            require(line.startswith(_MARKERS) and line.endswith("\n") and "\r" not in line,
                    "malformed or partial native R03 line")
            yield line


def _case(events, first, mode, ctx):
    # Explicitly require every position of the diagnostic event stream.
    kind, b = parse_line(first)
    name = b["case"]
    require(kind == "BEGIN" and re.fullmatch("ask-[0-9a-f]{12}", name), "unexpected R03 request")
    require(b["prompt"] >= 2048 and b["context"] == ctx and ctx in (262144, 524288, 1048576)
            and b["kv"] == (8 if ctx == 262144 else 5) and b["detail"] == b["reset"] == 1
            and b["cache"] == "off" and b["source"] == "miss" and b["reused"] == 0,
            "wrong profile, cache or native context")
    n = b["prompt"]
    far = n > 2048
    cut = mode == "cut" and far and not b["drafts"]
    covered = [first]
    commits = [first]
    add_tiles, add_sel = {}, {}

    def take():
        line = next(events, None)
        require(line is not None, "unfinished R03 native request")
        covered.append(line)
        return line

    def event(expected, **fixed):
        line = take()
        actual, row = parse_line(line)
        require(actual == expected and row["case"] == name and
                all(row[k] == v for k, v in fixed.items()), "bad coordinate or order for " + expected)
        # read_trace expects a READER logit if reader diagnostics exist. On a
        # shortened plan there is no such logit. Validate those TILE/SELECT
        # events in state() and keep all the actual bytes, without inventing
        # a READER or substituting a committed logit.
        if not (cut and fixed.get("phase") == "reader"):
            commits.append(line)
        return row

    def state(phase):
        for rank in range(3):
            loc = dict(rank=rank, phase=phase, at=n-1)
            for layer in range(42):
                row = event("TILE", **loc, layer=layer)
                if phase == "reader" and cut:
                    add_tiles[phase, layer, rank] = {k: row[k] for k in TILE_KEYS}
            if far:
                ids = []
                for off in range(0, 512, 32):
                    ids.extend(event("SELECT", **loc, layer=41, offset=off)["ids"])
                own = (n-1)//4
                require(len(ids) == len(set(ids)) == 512 and max(ids) == ids[-1] == own,
                        "incomplete, duplicated or noncausal selection")
                if phase == "reader" and cut:
                    add_sel[phase, rank] = ids
                    require(ids == add_sel[phase, 0], "reader ranks disagree")

    def times(pattern, expected, label):
        m = re.fullmatch(pattern, take())
        require(m and len(m.groups()) == expected, "missing " + label)
        values = list(map(float, m.groups()))
        require(all(math.isfinite(x) and x >= 0 for x in values), "invalid " + label)
        return values

    kept = omitted = 0
    if cut:
        kept, omitted = descriptors(n, ctx)
        require(take() == f"HY41R03 CUT case={name} prompt={n} rank_launches={kept} "
                f"omitted={omitted} group_down=0 hidden_up=0\n", "missing or wrong terminal cut")
    else:
        head = event("READER", at=n)
    if not far:
        first_row = event("ROW", at=n)
    state("reader")
    if far and not cut:
        require(take() == f"PROMPT case {name}: the prefill itself would go on with {head['id']}\n",
                "unbound discarded reader result")
    switch, ms, waited, back = times(
        rf"PROMPT case {name}: {n} tokens, way 31, {(n+127)//128} batches: switch {_MS} ms, "
        rf"reading {_MS} ms \(waited for rows {_MS}\), switch back {_MS} ms\n", 4, "prefill")
    triplet = " ".join([_MS] * 3)
    clocks = times(rf"MEASURED SWITCH case {name}, clock of each card: to the order of the file "
                   rf"{triplet} ms, back {triplet} ms\n", 6, "TP3 switch")
    require(min(switch, ms, back, *clocks) > 0 and waited <= ms, "implausible switch or reader")
    if far:
        first_row = event("ROW", at=n)
        state("verify")
    score = first_row if cut else head
    best = max(struct.unpack(">f", bytes.fromhex(score[k][0]))[0] for k in RANKS)
    total, = times(rf"MEASURED PROMPT entry 0 case {name}: {n} tokens through the prefill, "
                   rf"both switches included, {_MS} ms, first token {first_row['id']}, value "
                   + re.escape(format(best, ".4f")) + "\n", 1, "prompt result")
    require(total + .25 >= switch + ms + back, "short prompt interval")
    while True:
        line = take()
        kind, fields = parse_line(line)
        require(kind in ("ROW", "END") and fields["case"] == name, "unexpected trailing event")
        commits.append(line)
        if kind == "END":
            break
    record = read_trace(commits)[name]
    record["tiles"].update(add_tiles)
    record["selections"].update(add_sel)
    require((record["reader"] is None) == cut and len(record["tiles"]) == (252 if far else 126)
            and len(record["selections"]) == (6 if far else 0), "unverified prompt state")
    meta = dict(shortened=cut, kept=kept, omitted=omitted, switch_ms=switch, reader_ms=ms,
                waited_ms=waited, back_ms=back, device_switch_ms=clocks, prompt_ms=total,
                sha256=hashlib.sha256("".join(covered).encode()).hexdigest())
    return name, record, meta


def parse(log, mode, ctx):
    require(mode in ("control", "cut"), "unknown R03 arm")
    traces, receipts = {}, {}
    events = _events(log)
    for first in events:
        name, trace, meta = _case(events, first, mode, ctx)
        require(name not in traces, "duplicate R03 request")
        traces[name], receipts[name] = trace, meta
    require(traces, "no completed R03 request")
    return traces, receipts
