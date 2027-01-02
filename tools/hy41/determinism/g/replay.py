#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Feed G's actual GEN parser from anonymous stdin. Never write prompts to disk."""
import argparse
import copy
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cases import module, fingerprint


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(project):
    g = project/'spg/src'
    client = module(g/'tests/hy41_sprint/session_client.py')
    prototype = module(g/'tools/hy41_live/hy41_text.py')
    policy = module(g/'tools/hy41_live/hy41_sessions.py')
    unified = module(HERE.parents[1]/'hy41_text.py')
    current = unified.Chat()
    deployed = prototype.Chat()
    current_tok = unified.Tokenizer(str(g/'tools/hy41_live/tokenizer.json'))
    deployed_tok = prototype.Tokenizer()
    stop = ','.join(str(deployed_tok.special[t]) for t in
                    ('<｜hy_end:opensource｜>','<｜hy_start:opensource｜>'))
    original = Path.cwd()
    try:
        # G's renderer loads the system message from its own AGENTS.md.
        os.chdir(g)
        paths = []
        for tag in ('A','B'):
            path, = (project/'sprint-1227b/sessions').glob(f'*-{tag}.jsonl')
            paths.append(path)
        a,b = map(client.turns,paths)
    finally:
        os.chdir(original)
    edit = copy.deepcopy(a[2])
    edit[-1]['content'] = 'edited: ' + edit[-1]['content']
    data = [('A0',a[0],1342,0),('B0',b[0],1405,1),('A1',a[1],2633,0),
            ('B1',b[1],2696,1),('A2',a[2],3497,0),('rewind',a[0],1342,0),
            ('edit',edit,3499,0),('branch',a[2],3497,2),('isolated',a[2],3497,3)]
    frames, hashes = [], {}
    for i,(tag,m,n,scope) in enumerate(data):
        old = deployed.render(m,client.TOOLS,'high')
        new = current.render(m,client.TOOLS,'high')
        ids = tuple(deployed_tok.encode(old))
        require(old==new and len(ids)==n and ids==tuple(current_tok.encode(new)),
                'G fixture or renderer drift at '+tag)
        hashes[tag] = fingerprint(ids)[0]
        body = ' '.join(map(str,ids))
        for mode in ('off','forced','warm'):
            directive = ' off'
            if mode != 'off':
                # Ephemeral test-only namespaces, no service capabilities.
                user = scope if mode=='warm' else i+16
                q = dict(messages=m,cache_session=f'{user:064x}')
                shared = mode=='warm' and tag!='isolated'
                if shared:
                    q['cache_group'] = f'{9:064x}'
                directive = policy.policy(q,ids,deployed_tok,deployed,client.TOOLS,'high')
                require(directive==policy.policy(q,ids,current_tok,current,client.TOOLS,'high'),
                        'G policy mismatch at '+tag)
                limit = int(directive.split(':')[-2])
                require(limit//128==8 if shared else limit==0,'unexpected sharing bound')
            frames.append(f'GEN {mode}-{tag} 8 0 {stop} {n} {body}{directive}\n')
    digest = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    require(digest=='ba82192ef8d065fc26c9f323ca1ee8cc5245d329df16fb8e9c7bfbfff5dcc7e7',
            'pinned G token IDs differ')
    return ''.join(frames).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('replay',type=Path)
    args = parser.parse_args()
    binary = args.replay.resolve()
    data = encode(args.project.resolve())
    result = subprocess.run([binary],input=data,stdout=subprocess.PIPE,timeout=240)
    require(result.returncode==0,'session replay failed')
    text = result.stdout.decode('ascii')
    rows = list(csv.DictReader(StringIO(text)))
    require(len(rows)==54,'incomplete G replay')
    for ctx in (262144,1048576):
        group = [r for r in rows if int(r['context'])==ctx]
        def turns(reverse,isolated):
            return [r for r in group if (int(r['reverse']),int(r['isolated_first']))==
                    (reverse,isolated)]
        control = turns(0,0)
        require(len(control)==len(turns(1,1))==len(turns(0,1))==9,'missing permutation')
        require(sum(int(r['rows']) for r in control[:7])==9984,'wrong historical reuse')
        def canonical(turns):
            return {r['tag']:(r['prompt'],r['rows'],r['verified_bytes']) for r in turns}
        require(canonical(control)==canonical(turns(0,1)), 'serial branch order changed reuse')
        require([int(r['rows']) for r in control[7:]]==[1024,0],'branch scope drift')
    print(text,end='')
    print('PASS CPU G replay, synthetic pages. Verified {} bytes. No device or model logits.'.format(
          sum(int(r['verified_bytes']) for r in rows)),file=sys.stderr)


if __name__ == '__main__':
    main()
