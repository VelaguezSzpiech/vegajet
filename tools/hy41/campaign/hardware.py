#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Collect guarded canary evidence separately from timing claims."""
import csv
import hashlib
import json
from pathlib import Path
import sys

def summary(folder):
    for p in sorted(folder.glob('*/result.json')):
        r=json.loads(p.read_text())
        if not {'section','job','samples','verdict','command'} <= set(r):
            continue
        run=p.parent.name
        rc=folder/(run+'.rc')
        server=p.parent/'server.log'
        if not rc.exists():continue
        sha=hashlib.sha256(server.read_bytes()).hexdigest() if server.is_file() else None
        verified=bool(sha and sha==r.get('server_sha256'))
        if not int(rc.read_text()) and not verified:
            raise ValueError(f'{run} missing log identity')
        yield dict(run=run,job=r['job'],section=r['section'],rc=int(rc.read_text()),
                   reset=r['reset'],trace=r['trace_level'],
                   prompts=' '.join(str(s.get('prompt',s.get('label'))) for s in r['samples']),
                   tokens=sum(len(s['ids']) for s in r['samples']),
                   pairs=len(r.get('pairs',[])),exact_pairs=sum(x['diagnostic_match'] for x in r.get('pairs',[])),
                   peaks=r.get('peaks_hbm_junction_vrmem1_raw'),server_log_valid=verified,
                   verdict=r['verdict'],error=r.get('error',''))

if __name__=='__main__':
    rows=list(summary(Path(sys.argv[1])))
    if rows:
        w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
