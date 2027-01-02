#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Authenticate the native restore-cancel tests. No generated model evidence."""
from pathlib import Path
import re
import sys
from compare import read_trace, require


def rejected(text, allow):
    try:
        read_trace(text.splitlines(True), prefill=allow)
    except ValueError:
        return
    raise AssertionError("unmarked or invalid cancellation accepted")


def main(log):
    text = log.read_text()
    events = read_trace(text.splitlines(True), prefill=True)
    require(len(events)==6 and text.endswith("PASS 6 native checkpoint cancellation sites and clean replay\n"),
            "missing test")
    negatives=0
    for context in (262144,1048576):
        for stage in range(3):
            key = f"ask-restore{context}{stage}"
            source = "session-ram" if stage==2 else "miss"
            n=512 if stage==2 else 0
            case=events[key]
            b=case["begin"]
            require(b["cache"]=="multi" and b["prompt"]==640 and b["context"]==context
                    and b["source"]==source and b["reused"]==n and b["kv"]==(8 if context==262144 else 5)
                    and b["drafts"]==0 and b["detail"]==b["reset"]==1, "wrong restore profile")
            require(case["cancel"]==dict(phase="restore",at=n) and not case["rows"] and
                    case["end"]==dict(count=0,reason="cancelled",offered=0,taken=0), "unbound abort")
            frame = "".join(x for x in text.splitlines(True) if x.startswith("HY41V2 ") and f"case={key} " in x)
            loaded,=re.findall(rf"^GSESSION LOAD case={key} cut={n} source={source} bytes=(\d+) us=\d+$",text,re.M)
            retry,=re.findall(rf"^GSESSION LOAD case=ask-retry{key[4:]} cut=512 source=session-ram bytes=(\d+) us=\d+$",text,re.M)
            require(int(retry)>0 and (int(loaded)==0 if stage==0 else
                    0<int(loaded)<int(retry) if stage==1 else loaded==retry), "partial upload mislabeled")
            rejected(frame,False)
            negatives+=1
            for old,new in (("cache=multi","cache=ram"),("reset=1","reset=0"),
                            ("reason=cancelled","reason=stop"),("count=0","count=1"),
                            (f"at={n}",f"at={n+1}"),("offered=0","offered=1"),
                            (f"source={source}","source=live"),("phase=restore","phase=unknown"),
                            (f"reused={n}","reused=513")):
                require(old in frame, "missing mutation anchor")
                rejected(frame.replace(old,new,1),True)
                negatives+=1
    print(f"PASS G5 Q8/Q5 native restore cancellation before, during and after upload, {negatives} negatives")


if __name__=="__main__":
    main(Path(sys.argv[1]))
