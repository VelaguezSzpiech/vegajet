#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retained short receipts, real parser, mutations, synthetic completion and timing rules."""
from pathlib import Path
import copy
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
import task_rates as tr

FILES={
 't02-direct-summary-01':'de4497237cb14949197cb558b89c0fc4649ea12a7af3d8a5e014be8e6059553b',
 't02-router-summary-01':'c3f463ba9adf962747eeb6ef84a7fafbb8730afabf5bd87d14905187ff6fe676',
}

def main(root):
    if not __debug__:raise SystemExit('assertions required')
    d=root/'tools/boot1511'
    counts=0
    def reject(f,*args):
        nonlocal counts
        try:f(*args)
        except (ValueError,TypeError):
            counts+=1
            return
        raise AssertionError('unsafe rate accepted')
    single=dict(comparison='standalone',pairs=[],status='OBSERVATION_ONLY')
    meta=dict(comparison='standalone',parity_checks=0,intact_brackets=False,
              eligible_for_confirmation=False)
    tr.check_status(single,single,meta)
    for k,v in (('status','COLLECTED'),('status','HOLD_STATE'),('status','HOLD_DRIFT'),
                ('status','INCOMPLETE'),('pairs',[{}]),('pairs',None)):
        changed=dict(single,**{k:v})
        reject(tr.check_status,changed,changed,meta)
    for k,v in (('comparison','T02'),('parity_checks',False),('parity_checks',1),
                ('eligible_for_confirmation',True),('intact_brackets',True)):
        reject(tr.check_status,single,single,dict(meta,**{k:v}))
    pair=dict(commits_match=True,diagnostic_match=True)
    multi=dict(comparison='T02',pairs=[pair],status='COLLECTED')
    tr.check_status(multi,multi,multi)
    reject(tr.check_status,multi,single,multi)
    for k,v in (('pairs',[]),('pairs',[dict(pair,diagnostic_match=False)]),
                ('pairs',[dict(pair,commits_match=False)]),('status','OBSERVATION_ONLY')):
        changed=dict(multi,**{k:v})
        reject(tr.check_status,changed,changed,multi)
    for file,pin in FILES.items():
        p=d/(file+'.json')
        s=tr.get(p)
        reject(tr.audit,root,p,'0'*64)
        out=tr.audit(root,p,pin)
        assert not out['complete_standalone'] and not out['certified'] and not out['promotion']
        assert out['verified_coding_per_inclusive_hour'] is out['solved_per_supervised_hour'] is None
        assert out['setup_through_drain_s']>out['supervised_wall_s']>0
        assert out['all']['counts']['tools_completed']==3 and out['all']['counts']['calls']==6
        assert out['conditional_intervals'] is None and out['all']['ttft_p95_ms'] is None
        item,=s['input_collections']
        rows,_=tr.read(root,item,s)
        for k,v in (('live_sha256','0'*64),('job','1'*32),('seconds',0),('status','INCOMPLETE'),
                    ('ordinals',[]),('created',0),('drained',0),('started_epoch_ns',1),('final_epoch_ns',1)):
            reject(tr.read,root,dict(item,**{k:v}),s)
        for scope,key,value in (
           ('observations','received',False),('observations','native_tokens',0),
           ('observations','error','invalid_tool_output'),('observations','output_tokens',True),
           ('observations','eos',None),('observations','session_wall_s',-1),
           ('proposals','copy_taken',999),('proposals','copy_offered',999),
           ('proposals','model_taken',0),('proposals','model_offered',True),
           ('timings','drafts_taken',0),('timings','decode_ms',float('nan')),
           ('timings','first_token_ms',float('inf')),('native_end','count',10),
           ('row','reason_tokens',False),('row','generated',0),('row','passed',0),
           ('row','final',False),('row','solved',False),('row','status','length'),
           ('row','turns',[]),('row','observations',[])):
            changed=copy.deepcopy(rows)
            q=changed[0]
            if scope!='row':
                q=q['observations'][0]
                if scope!='observations':q=q[scope]
            q[key]=value
            reject(tr.metrics,changed)
        with tempfile.TemporaryDirectory(dir=root) as td:
            p=Path(td)/'test.json'
            for k,v in (('count',True),('promotion',True),('ordered_inputs',False),
                        ('drift',['mutation']),('valid_calls',0),('solved',99),('graded_seconds',0),
                        ('model_offered',0),('statuses',{}),('elapsed_s',1),('input_collections',[])):
                p.write_bytes(tr.canonical(dict(s,**{k:v})))
                reject(tr.audit,root,p,tr.sha(p))
    suite=[dict(id=f'pilot-{kind}-{i:02d}',kind=kind,ordinal=12*n+i,arm='stock',solved=True,
                end_to_end_s=1) for n,kind in enumerate(('fix','feature','tool','reason','document'))
            for i in range(12)]
    meta=dict(comparison='standalone',count=60,expected=60,missing=[])
    assert tr.qualification(suite,meta,60)
    for k,v in (('id','pilot-fix-01'),('ordinal',False),('kind','tool'),('arm','other')):
        assert not tr.qualification([dict(suite[0],**{k:v}),*suite[1:]],meta,60)
    for k,v in (('missing',[59]),('count',59),('comparison','T01-direct'),('expected',120)):
        assert not tr.qualification(suite,dict(meta,**{k:v}),60)
    assert not tr.qualification(suite[::-1],meta,60)
    reject(tr.uncertainty,suite,59.9)
    reject(tr.uncertainty,suite[:-1],80)
    reject(tr.uncertainty,[suite[0],*suite[:-1]],80)
    out=tr.uncertainty(suite,100)
    assert out['coding_per_inclusive_hour']==[864]*2 and out['solved_per_inclusive_hour']==[2160]*2
    suite[0]['solved']=False
    lo,hi=tr.uncertainty(suite,100)['coding_per_inclusive_hour']
    assert lo<hi==864
    print('PASS two short task leases,',counts,'refusals, nine excluded rosters and known interval controls.',
          'No hardware actions or new task grades.')

if __name__=='__main__':main(Path(sys.argv[1]))
