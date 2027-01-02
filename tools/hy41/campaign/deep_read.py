#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""One raw trace, one lease, optional boundary probes. No automatic repeats."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import live
from live import require,sha,write,read_trace
from transcript import replay,same
import deep_inputs as inputs
import deep_receipt as receipt
from deep_inputs import grade,QUALITY,PLAN


def score(a,fixture,text,finish,scratch):
    expected=fixture.answers
    if a.deep_stage=='dependency':
        ok,n=grade.grade(expected,text,scratch)
        return dict(checks=n,passed=ok,solved=bool(ok==n and finish=='stop'),
                    natural_end=finish=='stop',release=expected.release,
                    positions=expected.positions)
    if a.deep_stage in ('ledger','depth'):
        # The X resolution repeats key B. Require a second occurrence in order.
        pattern=r'(?<![A-Za-z0-9_-])(?:'+'|'.join(map(re.escape,dict.fromkeys(expected)))+r')(?![A-Za-z0-9_-])'
        found=re.findall(pattern,text)
        hits=[int(x in found) for x in expected[:7]]
        ordered=found==expected
        exact=text.strip().splitlines()==expected
        valid=ordered and exact
        return dict(depths=list(inputs.depth_matrix.DEPTHS),distinct_hits=sum(hits),per_depth=hits,
                    ordered=ordered,exact_lines=exact,natural_end=finish=='stop',
                    solved=bool(valid and finish=='stop'))
    return dict(measurement='length' if finish=='length' else 'natural_stop',
                completed_budget=finish=='length',solved=None)


def rejected(c,ctx):
    records=[]
    for n,budget in ((ctx,1),(ctx+1,1),(ctx-1,2),(ctx-4096,4097)):
        body=dict(prompt=[1]*n,max_tokens=budget,prefix_cache='off',drafts=False)
        exp=f'the text has {n} tokens'+(f' and {budget} were requested' if n<ctx else '')
        exp+=f', the context holds {ctx}'
        msg=c.request('/v1/completions',body,400)
        require(same(msg,dict(error=dict(message=exp,type='invalid_request_error',param=None,code=400))),
                'incorrect context error or truncated input')
        records.append(dict(prompt=n,budget=budget,response=msg))
    require('HY41V2 BEGIN' not in c.log.read_text(),'overflow launched inference')
    return records


def choose(a):
    tagfile=live.BUILD/'decode-trial'
    tag=tagfile.read_text().strip() if tagfile.is_file() else None
    if a.hy41_decode:
        require(tag in ('D01','D02','D01_D02',receipt.AUDIT) and a.ctx==1048576 and
                not a.overlay and a.trace==2 and (a.hy41_decode=='control' or
                set(a.hy41_decode.split('_'))<=set(tag.split('_'))),'wrong decode pack or controls')
        require(a.stage in ('coding','edit','json','repeat'),'wrong diagnostic corpus')
    else:
        require(tag is None,'unselected decode pack')
    require(a.trace and a.reset and not a.prefix_ram and a.process is None,'unsupported request policy')
    return tag


def snapshot(c,fixture,tok,tag):
    a=c.a
    case=fixture.case
    c.report.update(expected_turns=1,require_pairs=False,fixture=fixture.meta,
                    decode_tag=tag,selector=a.hy41_decode)
    raw=array('I',case.prompt)
    require(sys.byteorder=='little' and raw.itemsize==4 and
            hashlib.sha256(raw).hexdigest()==fixture.meta['sha256'],'prompt bytes changed')
    with (a.out/'prompt.u32').open('xb') as f:raw.tofile(f)
    c.bind('prompt.u32')
    def final(log):
        c.report['timing_credit']=False
        replay(c,log,live.PACK)
        s,=c.report['attempts']
        receipt.adapter(log,s)
        tr,=read_trace(log.splitlines(True)).values()
        wire=json.loads((a.out/'wire.json').read_text())
        result=receipt.align(tok,case,wire,tr,a.ctx)
        require(all(same(s[k],v) for k,v in result.items()),'response changed after collection')
        diag=receipt.decode(log,s,c.frozen_copy.get(s['native_case']),tag,a.hy41_decode,case.prompt)
        require(same(diag,c.report['decode_observation']),'changed decode diagnostics')
        if a.deep_stage=='last':
            require(s['prompt']+len(tr['rows'])==a.ctx and tr['rows'][-1]['at']==a.ctx-1,
                    'actual terminal position not reached')
        return 1
    c.final_check=final


def collect(c,fixture,tok,tag):
    a=c.a
    case=fixture.case
    with c.opened():
        if a.deep_stage=='last':
            records=rejected(c,a.ctx)
            write(a.out/'limit.json',records)
            c.bind('limit.json')
            c.report['overflow_cases']=len(records)
        heat=c.cool()
        require(c.end-time.monotonic()>len(case.prompt)/110+case.budget/30+4,'lease too short')
        body=case.request()
        start=time.monotonic()
        require(0<=round(start*1e9)-heat[4]<=750000000,'admission expired before request')
        wire=c.request('/v1/completions',body)
        wall=time.monotonic()-start
        write(a.out/'wire.json',wire)
        c.bind('wire.json')
        text=c.log.read_text()
        (key,tr),=read_trace(text.splitlines(True)).items()
        c.trace_count=1
        c.remember(key,tr)
        aligned=receipt.align(tok,case,wire,tr,a.ctx)
        s=dict(**case.identity(),native_case=key,temperature=heat,start=start,wall=wall,**aligned)
        receipt.adapter(text,s)
        c.report['attempts'].append(s)
        write(a.out/'turn-000.json',s)
        c.bind('turn-000.json')
        c.report['decode_observation']=receipt.decode(text,s,c.frozen_copy.get(key),tag,a.hy41_decode,case.prompt)
    if c.report['status']!='OBSERVATION_ONLY':return 1
    require(all(sha(a.out/n)==h for n,h in c.report['evidence_sha256'].items()),'late evidence change')
    gradebook=score(a,fixture,wire['choices'][0]['text'],aligned['finish'],a.out)
    gradebook.update(live_sha256=sha(a.out/'live.json'),wire_sha256=sha(a.out/'wire.json'),
                     fixture=fixture.meta,lease_job=c.report['job'],elapsed=c.report['wall'])
    write(a.out/'score.json',gradebook)
    print(json.dumps(gradebook,sort_keys=True),flush=True)
    return 0


def options():
    p=live.options(inputs.STAGES)
    p.add_argument('--live',action='store_true')
    p.add_argument('--drafts',action='store_true')
    p.add_argument('--length',type=int,choices=inputs.LENGTHS)
    p.add_argument('--budget',type=int)
    p.add_argument('--seed',type=int,default=1229,choices=inputs.depth_matrix.SEEDS)
    p.add_argument('--slot',type=int,default=0)
    p.add_argument('--slots',type=int,default=1)
    p.add_argument('--share',type=int,default=0)
    p.add_argument('--hy41-decode',choices=('control','D01','D02','D01_D02'))
    return p


def main():
    a=options().parse_args()
    require(a.pin==sha(live.PACK/'live.sha256'),'wrong pack digest')
    tag=choose(a)
    a.sources=[Path(__file__).resolve(),live.HERE/'deep_inputs.py',live.HERE/'depth_matrix.py',
               live.HERE/'deep_receipt.py',live.HERE/'adapter_timing.py',
               QUALITY/'grade.py',QUALITY/'sql_worker.py',
               PLAN/'depth.py',PLAN/'limit.py',live.BUILD/'hy41_text.py',live.BUILD/'chat_template.jinja',
               live.BUILD/'tokenizer.json',live.BUILD/'arm.txt']
    pins=[sha(p) for p in a.sources]
    tok,chat=inputs.tokenizer()
    fixture=inputs.make(a,tok,chat)
    require([sha(p) for p in a.sources]==pins,'fixture inputs changed')
    a.deep_stage=a.stage
    a.stage='protocol'  # select the frozen post-drain callback
    case=fixture.case
    lease=math.ceil(len(case.prompt)/110+case.budget/30+360)
    print(json.dumps(dict(**fixture.meta,minimum_lease=lease,selector=a.hy41_decode,
                          host=tag,offline=not a.live),sort_keys=True),flush=True)
    if not a.live:return 0
    require(lease<=a.seconds<=21600,'allow a full read, pauses and cleanup')
    c=live.initialize(a)
    snapshot(c,fixture,tok,tag)
    require([sha(p) for p in a.sources]==pins,'source mismatch before launch')
    return collect(c,fixture,tok,tag)


if __name__=='__main__':sys.exit(main())
