#!/usr/bin/env python3
"""Is a change worth building? For any model.
  python3 judge.py KIND NOW_US COUNT '{"launches":1,"bytes":N,"weights":N,"format":"Q5_K","rows":1}' ['{work before}']
KIND: python3 -m engine.outcomes in ds41-iq1m/gate/math_engine. NOW_US: measured time of one launch. COUNT: launches per step.
Work is per launch and card, after the change; plan.py shows bytes per matrix."""
import json
import sys
sys.path.insert(0, '/srv/dev/projects/ds41-iq1m/gate/math_engine')
from engine import general  # noqa: E402
a = sys.argv[1:]
if len(a) not in (4, 5):
    sys.exit(__doc__)
try:
    now, n, after = float(a[1]), int(a[2]), json.loads(a[3])
    us, why = general.judge(a[0], now, after, json.loads(a[4]) if len(a) == 5 else None)
    best, known = general.law(after)
except (ValueError, TypeError) as e:
    sys.exit(f'judge: {e}')
print(f'best possible {best:.1f} us per launch{"" if known else " (ESTIMATE, format never timed)"}, now {now:.1f}: at most {n*max(0, now-best):.0f} us per step')
print(f'to book without an own measurement: {n*us:.0f} us per step. {why}')
