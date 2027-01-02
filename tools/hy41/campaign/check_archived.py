#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Parser compatibility on archived, pre-HY41V2 counters. No acceptance or timing score."""
import re
import sys
from pathlib import Path
from live import proposals as p, require, sha

def check(file,context,arm):
    raw=file.read_text()
    require('HY41V2' not in raw,'expected legacy-only log')
    prompts={key:int(n) for key,n in re.findall(
        r'^MEASURED PROMPT entry 0 case ([^ :]+): (\d+) tokens ',raw,re.M)}
    positions=rounds=0
    cases=set()
    # Pre-V2 logs have no native END. Use their actual case key to start a
    # local parser group. Never write a synthetic log or emit a success receipt.
    groups=[]
    for line in raw.splitlines():
        if line.startswith('ROWS entry'):
            m=p.ROWS.fullmatch(line)
            require(m and m[2] not in cases,'missing or duplicated case')
            cases.add(m[2])
            groups.append(f'HY41V2 END case={m[2]} legacy-parser-test')
        if line.startswith(('ROWS entry','MEASURED SPEC entry','MEASURED DRAFT ',
                            'MEASURED COPY','MEASURED SKIP')):
            groups.append(line)
    controls=p.parse('\n'.join(groups))
    require(cases==set(controls) and cases,'missing proposal group')
    for key,c in controls.items():
        n,r,o,t=c['rows']
        # The old summaries have no sealed per-request generation budget
        # and no complete per-round sequence of IDs. Bound positions only
        # by the observed prompt, total commits and the actual context.
        start=prompts[key]
        require(n+1<=context-start,'past context')
        p.validate(dict(begin=dict(prompt=start,budget=context-start,drafts=1),
                        end=dict(count=n+1,offered=o,taken=t)),
                   dict(rounds=r,drafts_offered=o,drafts_taken=t),c,arm)
        positions+=len(c.get('positions',()))
        rounds+=r
    print(file.name,sha(file),len(cases),'groups',rounds,'rounds',positions,'long steps',
          len(prompts)-len(cases),'prompt(s) without proposal group')

if __name__=='__main__':
    r,h=map(Path,sys.argv[1:])
    for name in ('262144-stock','1048576-overlay'):
        check(r/(name+'.server'),int(name.split('-')[0]),(h/'arm.txt').read_text().strip())
    print('PASS pre-V2 parsing and counter consistency only. No raw credit, timing or replay parity.')
