#!/usr/bin/env python3
"""run_check.py LANE LOG SLUG[,SLUG]: did the change really run? Called by card.sh after a run with rc=0. Exit 1 = the timing is no result.
Written after flow_aux_tp3_p1200: the second queue was refused by the driver and all three arms ran without it."""
import json, re, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
FELL_BACK = re.compile(r'(?i)create_queue failed|fell back to|falling back|fallback taken|switch .{0,40}(ignored|has no effect)')


def verdict(text, wanted):
    lines = [l for l in text.splitlines() if '"waiting"' not in l and not l.startswith(('gpuq', 'iron gate', '{'))]
    bad = [f'the program went back to the old path: {l.strip()[:160]}' for l in lines if FELL_BACK.search(l)][:2]
    return bad + [f'{s}: nothing in the log matches its "active" text {a!r}' for s, a in wanted if a and not any(re.search(a, l) for l in lines)]


if __name__ == '__main__':
    lane, log, slugs = sys.argv[1:4]
    want = []
    for s in slugs.split(','):
        x = subprocess.run(['git', '-C', str(R/lane/'src'), 'show', f'HEAD:proofs/{s}/proof.json'], capture_output=True, text=True)
        want.append((s, json.loads(x.stdout).get('active') if x.returncode == 0 else None))
    b = verdict(Path(log).read_text(errors='replace'), want)
    print('\n'.join('RUN CHECK: '+x for x in b) or 'RUN CHECK: the change was active')
    sys.exit(bool(b))
