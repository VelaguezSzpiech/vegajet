#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Read completed G jobs offline and reconcile native rank, wire and cache records."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from driver import Occupancy, check_events, counter, events, proposals, read_g_trace, replay_choice, wire
from turns import prepare
from canary import read_peaks, sha
from compare import compare, require
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from forensics import legacy_hash, replica_disagreement


def bits(text,traces):
    """A native receipt closes one request before the next GEN can begin."""
    done={}
    pending=None
    for line in text.splitlines():
        if line.startswith('HY41V2 BEGIN '):
            require(pending is None,'unclosed legacy digest')
        elif line.startswith('HY41V2 END '):
            require(pending is None,'overlapping legacy digests')
            pending=re.search(r'\bcase=([^ ]+)',line)[1]
        elif 'BITS entry' in line:
            row=re.fullmatch(r'BITS entry 0 case ([^ :]+): ([0-9]+) best logits, hash ([0-9a-f]{16})',line)
            require(row and row[1]==pending and pending not in done,'orphaned legacy digest')
            done[pending]=(row[2],row[3])
            pending=None
    require(pending is None and list(done)==list(traces),'missing or reordered legacy digests')
    return done


def verify_turn(turn,record,tr,kv,ctx):
    b,e=tr['begin'],tr['end']
    ident=turn.identity()
    require(all(record.get(k)==v for k,v in ident.items()),'saved turn identity changed')
    source='session-ram' if turn.expect else 'miss'
    require(b==dict(prompt=ident['prompt'],input=ident['input'],context=ctx,kv=kv,budget=8,
            drafts=int(ident['drafts']),cache=ident['cache'],source=source,reused=turn.expect,
            reset=1,detail=1) and tr['reader'] is not None, 'wrong reader, cache or input identity')
    ids=[row['id'] for row in tr['rows']]
    eos=e['reason']=='stop'
    require(eos==(ids[-1] in turn.stops) and not set(ids[:-1]).intersection(turn.stops),
            'EOS omitted, duplicated or premature')
    require(record['native_stop']==e['reason'] and record['eos']==(ids[-1] if eos else None) and
            record['ids']==(ids[:-1] if eos else ids),'saved output differs from native')
    expected=wire(replay_choice(turn,record['ids'],e['reason']))
    require(all(record.get(k)==v for k,v in expected.items()),'saved tool or text digest mismatch')
    tm=record['timings']
    require(tm['prefix_source']==source and tm['reused_tokens']==turn.expect and
            tm['drafts_offered']==e['offered'] and tm['drafts_taken']==e['taken'] and
            tm['rounds']+e['taken']==len(ids)-1,'saved timings disagree')
    usage=record['usage']
    require(usage['prompt_tokens']==len(turn.ids) and usage['completion_tokens']==len(record['ids']) and
            usage['total_tokens']==len(turn.ids)+len(record['ids']) and
            usage['prompt_tokens_details']['cached_tokens']==turn.expect,'saved usage disagrees')
    return ids


def inspect(job,project,build):
    data=json.loads((job/'live.json').read_text())
    require(data['server_rc']==0 and data['stock'] and data['reset'] and data['trace']==2,
            'requires clean, corrected, stock detail record')
    ctx=data['context']
    require(ctx in (262144,1048576),'unknown context')
    kv=8 if ctx==262144 else 5
    require(sha(job/'server.log')==data['server_sha256'],'server log changed')
    require(sha(build/'runtime.sha256')==data['g_source_sha256']['runtime.sha256'] and
            sha(build/'hy41_flash')==data['launch']['host'],'different runtime')
    text=(job/'server.log').read_text(errors='replace')
    peaks=read_peaks(text)
    require(peaks==data['peaks'] and peaks[1]<81 and
            'HY41 shutdown '+data['job']+' requested' in text and
            len(re.findall(r'^HY41 final ',text,re.M))==1 and
            re.search(r'^address check: [1-9][0-9]* launches PASS$',text,re.M),'shutdown evidence incomplete')
    traces=read_g_trace(text)
    receipts=bits(text,traces)
    counters=proposals.parse(text)
    require(list(counters)==[k for k,t in traces.items() if t['end']['count']>1],
            'missing or orphaned G counters')
    arm=(build/'arm.txt').read_text().strip()
    loads,saves=events(text,ctx)
    turns=prepare(project,build,data['g_section'],data['g_drafts'],data['g_reverse'])
    require(len(traces)==len(data['attempts'])==len(turns),'unexpected request count')
    audit=[]
    keys=[]
    total_read=total_saved=reused=0
    storage=Occupancy()
    for i,(turn,r,(key,tr)) in enumerate(zip(turns,data['attempts'],traces.items(),strict=True)):
        require(json.loads((job/f'turn-{i:03}.json').read_text())==r and key==r['native_case'],
                'reordered or changed response')
        ids=verify_turn(turn,r,tr,kv,ctx)
        require(r['proposal_sha256']==counter(tr,r['timings'],counters.get(key),arm),
                'G proposal counters changed')
        io=check_events(key,turn,loads,saves,kv)
        storage.check(turn,io['saves'],kv)
        require(io['load']==r['load'] and io['saves']==r['saves'],'checkpoint trace disagrees')
        if io['load']:
            keys.append(key)
            total_read+=io['load']['bytes']
            reused+=io['load']['cut']
        total_saved+=sum(row['bytes'] for row in io['saves'])
        # Direct near-reader output is absent in the old binary digest.
        # Far prompts recompute that first output, so all rows are present.
        rows=tr['rows'][int(len(turn.ids)<=2048):]
        legacy=legacy_hash(rows)
        require(receipts[key]==(str(3*len(rows)),legacy),'legacy rank hash mismatch')
        disagreement=replica_disagreement(tr)
        audit.append((r,tr,dict(label=r['label'],n=len(turn.ids),reused=turn.expect,legacy=legacy,
                  committed_rows=len(ids),checked_legacy_rows=len(rows),replica_disagreement=disagreement,
                  terminal=eos_string(r))))
    require(list(loads)==keys and set(saves)<=set(keys),'unmatched G event')
    summary=dict(job=job.name,context=ctx,job_id=data['job'],status=data['status'],peaks=peaks,
                 drafts=data['g_drafts'],reverse=data['g_reverse'],section=data['g_section'],
                 restored_rows=reused,restored_bytes=total_read,captured_bytes=total_saved,
                 attempts=[x[2] for x in audit],log_sha256=data['server_sha256'])
    return summary,audit


def eos_string(record):
    return record['finish']+('/eos' if record['eos'] is not None else '')


def analyze(jobs,project,build):
    reports=[]
    baseline={}
    pairs=[]
    for job in jobs:
        summary,observed=inspect(job,project,build)
        reports.append(summary)
        for r,tr,_ in observed:
            k=(summary['context'],r['sha256'])
            if k not in baseline:
                baseline[k]=(job.name,r,tr)
                continue
            name,control,left=baseline[k]
            v=compare(left,tr)
            v.update(control_job=name,control=control['label'],job=job.name,label=r['label'],
                     wire_equal=all(control[x]==r[x] for x in ('ids','finish','eos','tool_sha256')))
            pairs.append(v)
    require(len({r['job_id'] for r in reports})==len(reports),'duplicate job')
    return dict(observed=reports,pairs=pairs,all_compared_pairs_match=bool(pairs) and
                all(x['diagnostic_match'] and x['wire_equal'] for x in pairs),
                all_replicas_match=all(not any(t['replica_disagreement'].values())
                      for o in reports for t in o['attempts']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('build',type=Path)
    parser.add_argument('jobs',type=Path,nargs='+')
    args=parser.parse_args()
    try:
        result=analyze(args.jobs,args.project.resolve(),args.build.resolve())
    except (ValueError,TypeError,KeyError,OSError) as exc:
        sys.exit(f'G audit incomplete: {exc}')
    print(json.dumps(result,indent=2,allow_nan=False))
    sys.exit(0 if result['all_compared_pairs_match'] and result['all_replicas_match'] and
             all(x['status']=='COLLECTED' for x in result['observed']) else 1)
