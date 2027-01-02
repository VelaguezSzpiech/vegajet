#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline cross-checks for completed HY41 short stock diagnostic jobs."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cases import boundary, fingerprint
from compare import compare, read_trace, require, RANKS

SPARSE = frozenset([0,*range(1,42,4)])
PHASES = ('reader','verify')
FIELDS = ('packed','window','raw','key','screen')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def legacy_hash(rows):
    # The legacy native code uses all three ranks' float/word pair, in card
    # order, in each committed step. This reconstructs the far-reader cases
    # only. A 128-token prompt also hashes unlogged teacher-forced rows.
    h = 0xcbf29ce484222325
    for row in rows:
        for rank in RANKS:
            bits,word = row[rank]
            for byte in struct.pack('<II',int(bits,16),word):
                h = ((h ^ byte) * 0x100000001b3) & ((1<<64)-1)
    return f'{h:016x}'


def key(field,layer):
    if field in ('packed','window'):
        return 'data' if (field=='packed') == (layer in SPARSE) else None
    return field if layer in SPARSE else None


def layer_delta(a,pa,b,pb):
    by_field = {}
    for field in FIELDS:
        layers = {}
        for layer in range(42):
            k = key(field,layer)
            if not k:
                continue
            ranks = [c for c in range(3) if a['tiles'][pa,layer,c][k]!=b['tiles'][pb,layer,c][k]]
            if ranks:
                layers[layer] = ranks
        by_field[field] = layers
    live = [l for f,d in by_field.items() if f!='packed' for l in d]
    picks_a,picks_b = a['selections'][pa,0],b['selections'][pb,0]
    return dict(first_nonpadding_layer=min(live,default=None),layers=by_field,
                changed_selection_indices=[i for i in range(512) if picks_a[i]!=picks_b[i]])


def replica_disagreement(case):
    return {phase:[l for l in range(42) if any(case['tiles'][phase,l,c]!=case['tiles'][phase,l,0]
                   for c in (1,2))] for phase in PHASES if (phase,0,0) in case['tiles']}


def mismatch(a,b):
    v = compare(a,b,raw_off=True)
    require(a['begin']['detail'] and v['common_tiles']==252, 'requires level 2 diagnostics')
    rows = list(zip(a['rows'],b['rows'],strict=True))
    v.update(changed_rank_bits=[sum(x[k][0]!=y[k][0] for x,y in rows) for k in RANKS],
             changed_rank_words=[sum(x[k][1]!=y[k][1] for x,y in rows) for k in RANKS],
             changed_commit_positions=[x['at'] for x,y in rows if x!=y],
             changed_reader_ranks=[c for c,k in enumerate(RANKS) if a['reader'][k]!=b['reader'][k]],
             phases={p:layer_delta(a,p,b,p) for p in PHASES})
    return v


def load(path):
    report = json.loads((path/'result.json').read_text())
    manifest = json.loads((path/'manifest.json').read_text())
    for k in ('section','job','command','home','reset','trace_level','started','timeout','sha256'):
        require(manifest[k]==report[k],'changed manifest '+k)
    cmd = report['command']
    require(cmd[1:3]==['serve','hy41'] and '--stock' in cmd and
            cmd[cmd.index('--ctx')+1]=='262144' and ('--reset-far-padding' in cmd)==report['reset']
            and cmd[cmd.index('--trace-committed')+1]=='2' and report['trace_level']==2,
            'requires paired stock Q8 detail diagnostics')
    rc = int((path.parent/(path.name+'.rc')).read_text())
    require(rc==report['exit'] and rc in (0,1) and report['server_exit']==0 and
            report['verdict']==('HOLD_DRIFT' if rc else 'OBSERVED_MATCH') and
            not report.get('error') and not report.get('signals'), 'incomplete or aborted job')
    data = (path/'server.log').read_bytes()
    require(digest(data)==report['server_sha256'],'log hash mismatch')
    text = data.decode('utf-8')
    traces = read_trace(text.splitlines(True))
    require(re.findall(r'^engine ended with ([-0-9]+)$',text,re.M)==['0'],'native failure')
    peaks, = re.findall(r'^peak HBM, junction, VrMem1 raw (\[[0-9, ]+\])$',text,re.M)
    require(json.loads(peaks)==report['peaks_hbm_junction_vrmem1_raw'] and len(json.loads(peaks))==3
            and all(0<x<limit for x,limit in zip(json.loads(peaks),(72,82,126))),'invalid peak evidence')
    require(len(traces)==len(report['samples'])==2 and len(report['pairs'])==1,
            'requires one paired request length per job')
    n = int(report['section'])
    require(n in (2633,3497),'unknown canary length')
    sha,tag = fingerprint(boundary(n))
    turns = []
    for i,((name,case),item) in enumerate(zip(traces.items(),report['samples'],strict=True)):
        begin = dict(prompt=n,input=tag,context=262144,kv=8,budget=12,drafts=0,cache='off',
                     source='miss',reused=0,reset=int(report['reset']),detail=1)
        require(case['begin']==begin and case['reader'] and case['end']==
                dict(count=12,reason='length',offered=0,taken=0),'invalid request identity')
        label = f"{n}-{'warm' if i else 'first'}"
        require(item['server_case']==name and item['label']==label and item['sha256']==sha and
                item['cold_process']==(i==0) and item['input']==tag and item['prompt']==n and
                item['ids']==[row['id'] for row in case['rows']], 'response identity mismatch')
        on_disk = json.loads((path/(label+'.json')).read_text())
        require(dict(on_disk,server_case=name)==item,'saved HTTP response changed')
        usage,t = item['usage'],item['timings']
        require(usage['prompt_tokens']==n and usage['completion_tokens']==12 and
                usage['total_tokens']==n+12 and usage['prompt_tokens_details']['cached_tokens']==0
                and t['rounds']==11 and t['drafts_offered']==t['drafts_taken']==t['reused_tokens']==0
                and t['prefix_source']=='miss','unexpected cache or draft work')
        h = legacy_hash(case['rows'])
        legacy = re.findall(r'^BITS entry 0 case '+re.escape(name)+
                            r': ([0-9]+) best logits, hash ([0-9a-f]{16})$',text,re.M)
        require(legacy==[('36',h)], 'legacy hash disagrees with all 36 rank records')
        turns.append(dict(name=name,cold_process=i==0,legacy_hash=h,
                          output_sha256=fingerprint(tuple(item['ids']))[0],
                          reader=case['reader'],first_commit=case['rows'][0],
                          replica_disagreement=replica_disagreement(case),
                          reader_to_verify=layer_delta(case,'reader',case,'verify')))
    left,right = traces.values()
    expected = dict(n=n,**compare(left,right,raw_off=True))
    require(report['pairs']==[json.loads(json.dumps(expected))] and
            bool(rc) != expected['diagnostic_match'],'stored verdict disagrees with trace')
    job = dict(run=path.name,job=report['job'],reset=report['reset'],n=n,
               trace_sha256=report['server_sha256'],verdict=report['verdict'],
               rank_values=36,request_sha256=sha,turns=turns,
               previous_complete_key_positions=[n-5,n-2],final_real_position=n-1,
               first_vs_warm=mismatch(left,right))
    pin = {Path(p).name:s for p,s in manifest['sha256'].items()}
    require(len(pin)==len(manifest['sha256']) and {'hy41_flash','runtime.sha256','vegajet-run',
            'canary.py','cases.py','compare.py'}<=pin.keys(),'incomplete executable identities')
    # The dynamically bound loopback port and the one reset switch may vary.
    stable = [x for x in cmd if x!='--reset-far-padding']
    stable[stable.index('--port')+1] = 'PORT'
    return job,(pin,stable),[left,right]


def analyze(paths):
    rows = [load(p) for p in paths]
    require(len({x[0]['job'] for x in rows})==len(rows),'duplicate job')
    result = dict(jobs=[x[0] for x in rows],between_jobs=[])
    for (a,identity,x),(b,other,y) in combinations(rows,2):
        if a['n']!=b['n']:
            continue
        require(identity==other,'different runtime or arm, compare separately')
        for i in (0,1):
            for j in (0,1):
                result['between_jobs'].append(dict(left_run=a['run'],left_turn=i,
                          right_run=b['run'],right_turn=j,n=a['n'],**mismatch(x[i],y[j])))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',type=Path,nargs='+')
    try:
        print(json.dumps(analyze(parser.parse_args().jobs),indent=2,allow_nan=False))
    except (ValueError,KeyError,IndexError,OSError) as exc:
        sys.exit(f'canary audit failed: {exc}')
