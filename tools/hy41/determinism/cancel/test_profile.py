#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the staged C++ cancellation receipts to fixed raw7 host rules."""
from pathlib import Path
import sys
import strict
from cancel_profile import validate


def read(text):
    traces = strict.read_trace(text.splitlines(True), prefill=True, cancelled=True)
    for record in traces.values():
        validate(record)
    return traces


def rejects(text):
    try:
        read(text)
    except ValueError:
        return
    raise AssertionError("impossible raw7 receipt accepted")


def main(native, recompute, historical):
    tape = Path(native).read_text()
    assert set(read(tape)) == {"ask-read","ask-groups"}
    for at in (0,4,8,124):
        read(tape.replace("phase=groups at=8",f"phase=groups at={at}"))
    for at in (1,7,125,126,127):
        rejects(tape.replace("phase=groups at=8",f"phase=groups at={at}"))
    rejects(tape.replace("phase=reader at=128","phase=reader at=64"))
    rejects(tape.replace("prompt=127 ","prompt=512 "))
    rejects(tape.replace("prompt=2633 ","prompt=511 "))
    control = Path(recompute).read_text()
    wire = [x for x in control.splitlines() if not x.startswith("HY41V2 ")]
    assert wire == ["READ recompute 2633 2633 0","END recompute cancelled 0 0 0 0"]
    record, = read(control).values()
    assert record["cancel"] == dict(phase="recompute",at=2632)
    assert record["rows"] == [] and record["reader"]["id"] == 80576
    marker = next(x for x in control.splitlines(True) if x.startswith("HY41V2 PREFILL_CANCEL"))
    rank = next(x for x in control.splitlines(True) if x.startswith("HY41V2 READER"))
    rejects(control.replace(marker,marker*2))
    rejects(control.replace(marker,""))
    rejects(control.replace("at=2632","at=2631"))
    rejects(control.replace("at=2632","at=2633"))
    rejects(control.replace(marker,rank.replace("READER","ROW")+marker))
    rejects(control.replace(rank,""))
    # Control built from a retained detailed reader+target diagnostic.
    lines = [x for x in Path(historical).read_text().splitlines(True) if x.startswith("HY41V2 ")]
    case = lines[0].split("case=")[1].split()[0]
    first = [x for x in lines if f"case={case} " in x]
    prefix = "".join(x for x in first[:-1] if not x.startswith("HY41V2 ROW "))
    one = next(x for x in first if x.startswith("HY41V2 ROW "))
    end = first[-1].replace("count=12 reason=length","count=1 reason=cancelled")
    pre = (prefix+one+end).replace("drafts=0","drafts=1")
    assert read(pre)[case]["end"]["count"] == 1
    rejects(pre.replace("offered=0","offered=1"))
    print("PASS native recompute, live @k4 and reader boundaries, 15 profile/marker negatives")


if __name__ == "__main__":
    main(*sys.argv[1:])
