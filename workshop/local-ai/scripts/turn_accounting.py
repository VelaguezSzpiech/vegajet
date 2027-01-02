#!/usr/bin/env python3
"""Show per-turn prompt/cache token accounting for a harness arm.

A prefix-reuse check passes when cache_n grows turn over turn while prompt_n
collapses to a few dozen tokens (only the new suffix is evaluated).

Usage: python3 scripts/turn_accounting.py <arm-base-without-turnN>
"""
import json
import os
import sys


def main(base: str) -> int:
    n = 1
    found = False
    while os.path.exists(f"{base}.turn{n}.json"):
        found = True
        d = json.loads(open(f"{base}.turn{n}.json", encoding="utf-8").read())
        t = d["response"].get("timings") or {}
        print(
            f"turn{n}: prompt_n={t.get('prompt_n')} cache_n={t.get('cache_n')} "
            f"predicted_n={t.get('predicted_n')} "
            f"pp={t.get('prompt_per_second')} tg={t.get('predicted_per_second')}"
        )
        n += 1
    if not found:
        print(f"no turn files for {base}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
