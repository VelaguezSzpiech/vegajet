#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Separate bracket-weighted descriptive workloads from the frozen per-leg medians."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path('/srv/dev-bulk/builds/hy41/cert-1229-1229/tools')
PINS={'screen':('13a139397507e4e559bc80db82f075e3ddcdae30193c6ac343a804d72eda443f',
               'b66d124d97bf01fc9569aa3f3ba42bf1c1148bf2870f39179f9a9aa75ae17be6'),
      'holdout':('1bc6150fffd1cd0920ac0186ea611b0f0154e160791ebd814359e25ea2becc77',
                 '3161b9ad0eaf26c3392aa60daaa18cfab91500df2e039605d079d14e8a09814b')}


def require(ok):
    if not ok:
        raise ValueError('inconsistent workload receipts')


def cohort(folder,name):
    raw,receipt=((folder/key).read_bytes() for key in ('blocks.jsonl','summary.json'))
    require(tuple(hashlib.sha256(b).hexdigest() for b in (raw,receipt))==PINS[name])
    data=json.loads(receipt)
    rows=[json.loads(line) for line in raw.splitlines()]
    require(len(rows)==72 and data['blocks']==8 and data['cohort']==name and
            data['blocks_sha256']==PINS[name][0])
    out=[]
    for comparison in data['comparisons']:
        fields=('clients','control','candidate')
        group=[r for r in rows if all(r[k]==comparison[k] for k in fields)]
        require(sorted(r['block'] for r in group)==list(range(8)))
        legs=[[leg for leg in r['legs'] if leg['arm']==r['candidate']] for r in group]
        require(Counter(map(len,legs))=={1:4,2:4})
        result={k:comparison[k] for k in fields}
        for key,old in (('reused','median_reused_ids'),('ids','median_total_ids')):
            values=[[leg[key] for leg in group] for group in legs]
            require(all(len(set(row))==1 for row in values))
            flat=statistics.median(v for row in values for v in row)
            require(comparison[old]==flat)
            result[key]=dict(per_leg=flat,per_bracket=statistics.median(row[0] for row in values))
        out.append(result)
    require(len(out)==9)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for option in ('screen','holdout','out'):
        p.add_argument('--'+option,required=True,type=Path)
    a=p.parse_args()
    require(all(p.resolve().is_relative_to(ROOT.resolve()) for p in (a.screen,a.holdout,a.out)))
    example=[[3]]*4+[[11,11]]*4
    require(statistics.median(v for row in example for v in row)==11 and
            statistics.median(row[0] for row in example)==7)
    result={name:cohort(getattr(a,name),name) for name in PINS}
    result.update(status='PASS',scope='Descriptive work per serialized CPU bracket only',
                  changed_primary_ratio=False,counts=dict(blocks=8,candidate_legs=12),source=PINS,
                  hardware=False,promotion=False)
    with a.out.open('x') as out:
        json.dump(result,out,indent=2,sort_keys=True)
    print(result['status'],len(result['screen'])+len(result['holdout']),'descriptive comparisons')
