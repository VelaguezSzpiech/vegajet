#!/usr/bin/env python3
"""Cross-arm text check for the bottleneck-table arms.

Each arm writes results/fix0-<label>-p{1,2}.json (fix0_depth_requests.py). The same prompt fixture,
temperature 0 and the same model must give the same text in every arm unless the arm changes
numerics; a differing arm is flagged. Prints one line per arm pair.
"""
import glob
import json
import sys


def text(path):
    d = json.load(open(path))
    out = []
    for k in ("r1", "r2"):
        msg = ((d.get(k) or {}).get("choices") or [{}])[0].get("message") or {}
        out.append((msg.get("content") or "") + "\x00" + (msg.get("reasoning_content") or ""))
    return out


def main(prefix):
    arms = {}
    for p in sorted(glob.glob(f"results/fix0-{prefix}*.json")):
        label = p[len("results/fix0-"):-len(".json")]
        try:
            arms[label] = text(p)
        except Exception as exc:                       # noqa: BLE001 - report, never fail the batch
            print(f"{label}: UNREADABLE ({exc})")
    if not arms:
        print("no arm files matched")
        return
    ref_label = sorted(arms)[0]
    ref = arms[ref_label]
    print(f"reference {ref_label}")
    for label, got in sorted(arms.items()):
        same = [a == b for a, b in zip(got, ref)]
        print(f"  {label:34s} identical: {same}  lens={[len(t) for t in got]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "t3-")
