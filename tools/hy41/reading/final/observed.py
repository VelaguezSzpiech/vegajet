#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test the direct reader-as-target proposal on the original raw TP3 traces."""
from pathlib import Path
import hashlib
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'determinism'))
from compare import read_trace, require, RANKS

# Pin the saved run receipts. They transitively bind the native traces.
RUNS = {
    'r2633a':'0ea64103c5c4140313d0e2402423a46b642d698fe27d765d221aacfd1b4a11b3',
    'r2633b':'2b258f281a8d27fd367be2af8f53fe0f1e57b9678de97c5bc3d8c105ed39367b',
    'r3497a':'7913d55972af3b73a198eb7be16541d090329c7ab63ca435488aba85630afeb8',
    'r3497b':'b3b907e5e88955d08daaa1a07e09f7cfc3e0bb0dfea6ca7eac966f96c4ac3d97',
    'n8stock':'f4f6cdf6e6a5e1d151d77c4038d3560c0ae852a50f705755488e6bd8059f7c98',
}

def historical(root, name):
    path=root/name
    receipt=(path/('live.json' if name=='n8stock' else 'result.json')).read_bytes()
    require(hashlib.sha256(receipt).hexdigest()==RUNS[name],'historical run changed')
    log=(path/'server.log').read_bytes()
    r=json.loads(receipt)
    require(hashlib.sha256(log).hexdigest()==r['server_sha256'],'historical trace changed')
    require('--stock' in r['command'] and r.get('server_exit',r.get('server_rc'))==0,'stock run failed')
    traces=read_trace(log.decode().splitlines(True))
    require(len(traces)==(1 if name=='n8stock' else 2),'incorrect turn count')
    return r,traces

def evaluate(root):
    data=[]
    for name in RUNS:
        meta,traces=historical(root,name)
        for tag,t in traces.items():
            b=t['begin']
            first=t['rows'][0]
            reader=t['reader']
            require(not b['drafts'] and not b['reused'] and b['cache']=='off' and b['prompt']>2048 and
                    reader and b['prompt']==reader['at']==first['at'] and len(t['rows'])==12,
                    'unusable reader observation')
            data.append(dict(name=name,job=meta['job'],case=tag,context=b['context'],kv=b['kv'],
                             n=b['prompt'],reset=b['reset'],input=b['input'],reader=reader,first=first,
                             token_equal=reader['id']==first['id'],
                             bit_equal=[reader[k][0]==first[k][0] for k in RANKS],
                             rank_ids_equal=[reader[k][1]==first[k][1] for k in RANKS]))
    def stats(x):
        return dict(cases=len(x),tokens_equal=sum(r['token_equal'] for r in x),
                    values=len(x)*3,values_equal=sum(sum(r['bit_equal']) for r in x),
                    rank_ids_equal=sum(sum(r['rank_ids_equal']) for r in x))
    clean=stats([r for r in data if r['reset']])
    require(clean['values_equal']<clean['values'],'historical reader mismatch was not reproduced')
    return dict(conclusion='EXACT_REJECT',scope='substitute reader logits at first far token',
                retained_verifier_candidate_tested_on_device=False,
                all=stats(data),reset_on=clean,source_receipts=RUNS,observations=data)

if __name__=='__main__':
    print(json.dumps(evaluate(Path(sys.argv[1])),indent=2,sort_keys=True))
