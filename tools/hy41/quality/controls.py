"""CPU controls only. Never accepts responses, model paths, endpoints or executable commands."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from grade import canonical, grade, parse
from paired import LIMITS, PAIRS, Renderer, digest, freeze, run_pair, schedule, settings, summarize, trial
from suite import suite


def require(ok, label):
    if not ok:
        raise AssertionError(label)


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('accepted invalid input')


class Control:
    """Authored fixtures only. Response counts are synthetic, never model measurements."""
    def __init__(self,case,mode):
        self.case=case
        self.mode=mode
        self.requests=[]

    def begin(self,*,cold,overlay,deadline):
        self.requests=[]
        return self

    def complete(self,request,ids,deadline):
        case=self.case
        step=len(self.requests)
        self.requests.append(request)
        if self.mode=='timeout':
            raise TimeoutError
        msg=dict(finish='stop',content='',calls=[],reasoning_content='',tokens=1,reason_tokens=0)
        if step<len(case.steps):
            name,args,_=case.steps[step]
            call=dict(name=name,arguments=canonical(args).decode())
            if self.mode=='bad_arguments':
                call['arguments']='{"key":false}'
            if self.mode=='bad_second' and step==1:
                call['arguments']='{}'
            msg.update(finish='tool_calls',calls=[call]*(2 if self.mode=='duplicate' else 1),
                       reasoning_content='PRIVATE-CONTROL-'+case.id+'-'+str(step))
        else:
            msg['content']=canonical(case.failure if self.mode=='failure' else case.reference).decode()
            if self.mode=='length':
                msg['finish']='length'
            if self.mode=='over':
                msg['tokens']=LIMITS['tokens']+1
            if self.mode=='missing':
                msg['content']=' '
            if self.mode=='extra_call':
                msg['calls']=[{}]
        return msg


def negative_tests(cases,renderer,out):
    fix=cases[0]
    for invalid in ('{"a":1,"a":2}','NaN','{"a":Infinity}'):
        rejected(lambda:parse(invalid))
    for query in ('delete from events','pragma user_version','select 1; select 2',
                  'select random()','select * from sqlite_master','attach database \'never\' as other'):
        require(grade(fix,json.dumps({'metric.sql':query}),out)[0]==0,query)
    feature=cases[12]
    for name in feature.reference:
        bad=dict(feature.reference)
        bad[name]=feature.failure[name]
        passed,total=grade(feature,json.dumps(bad),out)
        require(0<passed<total,'each file must independently matter')
    require(grade(feature,'{"../stage.sql":"select 1"}',out)[0]==0,'filename')
    tool=cases[24]
    for mode in ('timeout','missing','length','over','extra_call','bad_arguments','duplicate','bad_second'):
        row=trial(tool,dict(cold=False,arm='preserve'),Control(tool,mode),renderer,out)
        require(not row['solved'] and not row['final'],mode)
        if mode in ('bad_arguments','duplicate','bad_second'):
            require(row['calls']==int(mode=='bad_second'),'invalid side effect')
    for c in cases[24:36]:
        require(settings(c,'route')['reasoning_effort']=='no_think','route')
    require(settings(fix,'route')['reasoning_effort']=='high','route')
    require(settings(fix,'overlay')['overlay'] and not settings(fix,'stock')['overlay'],'overlay isolation')


def cache_tests(renderer,request):
    renderer.prefixes.clear()
    def check(req,hit):
        text,ids,info=renderer.render(req,True)
        require(info['hit']==hit and ids==renderer.tok.encode(text),'invalidation or ID mismatch')
    check(request,False)
    check(request,True)
    changed=deepcopy(request)
    changed['tools'].reverse()
    check(changed,False)
    changed['tools'][0]['function']['parameters']['description']='schema revision'
    check(changed,False)
    changed['messages'][0]['content']+='!'
    check(changed,False)
    changed['reasoning_effort']='no_think'
    check(changed,False)
    old=renderer.identity
    renderer.identity=(old[0],'different-template-revision')
    check(changed,False)
    renderer.identity=old


def controls(split,renderer,out):
    cases=list(suite(split))
    require(Counter(c.kind for c in cases)==dict.fromkeys(('fix','feature','reason','tool','document'),12),'strata')
    negative_tests(cases,renderer,out)
    counts=Counter()
    rows=[]
    failures={}
    with (out/(split+'.jsonl')).open('x') as log:
        def record(row,mode):
            require('PRIVATE-CONTROL' not in json.dumps(row),'history leak')
            print(json.dumps(dict(row,control=mode)),file=log,flush=True)
        for c,slot in schedule(split,'T04',True):
            row=trial(c,slot,Control(c,'reference'),renderer,out)
            require(row['solved'] and not any(t['hit'] for t in row['turns'][:1]),c.id)
            rows.append(row)
            record(row,'reference')
            if slot['leg']==0:
                counts['reference']+=1
                counts['checks']+=row['total']
                bad=trial(c,slot,Control(c,'failure'),renderer,out)
                require(bad['status']=='wrong' and not bad['solved'],c.id+' failure')
                failures[c.id]=bad
                counts['failure_rejected']+=1
                record(bad,'failure')
        report=summarize(rows,split,'T04',True)
        require(report['prompt_parity'] and report['all']['ci95']==[0,0],'cold parity')
        rejected(lambda:summarize(rows[:-1],split,'T04',True))
        broken=deepcopy(rows)
        broken[0]['turns'][0]['ids_sha256']='corrupt'
        require(not summarize(broken,split,'T04',True)['prompt_parity'],'missed exact drift')
        # Only authored rows: exercise bracketing, worker failures and wall-hour denominators.
        lookup={(r['id'],r['arm']):r for r in rows}
        warm=[dict(lookup[c.id,s['arm']],**s) for c,s in schedule(split,'T04',False)]
        require('tokenizer_speedup' in summarize(warm,split,'T04',False),'block aggregation')
        negative=[dict(failures[r['id']],arm='cache',leg=r['leg'],settings=r['settings'])
                  if r['arm']=='cache' else r for r in rows]
        loss=summarize(negative,split,'T04',True)
        require(loss['all']['ci95']==[-1,-1] and loss['arms']['cache']['solved_per_hour']==0,'failed denominator')
        for case in cases[24:36]:
            for arm in PAIRS['T02']:
                client=Control(case,'reference')
                row=trial(case,dict(id=case.id,cold=False,arm=arm,comparison='T02'),client,renderer,out)
                require(row['solved'] and row['calls']==2,'tool continuation')
                record(row,'reference')
                for j,request in enumerate(client.requests):
                    text,_,_=renderer.render(request,False)
                    require(text.count('PRIVATE-CONTROL-')==(j if arm=='preserve' else 0),'history boundary')
                counts['tool_histories']+=1
        cache_tests(renderer,client.requests[0])
        # A true cache hit, not just cold split/concatenate, on every prompt.
        for case in cases:
            client=Control(case,'reference')
            trial_row=trial(case,dict(id=case.id,cold=False,arm='cache',comparison='T04'),client,renderer,out)
            require(trial_row['solved'],'warm reference')
            for req in client.requests:
                full=renderer.render(req,False)
                cached=renderer.render(req,True)
                require(full[:2]==cached[:2] and cached[2]['hit'],'warm IDs')
                counts['warm_exact_turns']+=1
                print(json.dumps(dict(id=case.id,control='warm_tokenizer_only',full=full[2],cached=cached[2])),file=log)
    for comparison in PAIRS:
        plan=[s for _,s in schedule(split,comparison,False)]
        require(len(plan)==540 and all(plan[j]['arm']==plan[j+2]['arm']!=plan[j+1]['arm'] for j in range(0,len(plan),3)),'warm schedule')
    return dict(counts,cold_prompt_parity=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    out=args.out
    out.mkdir(mode=0o700,exist_ok=False)
    frozen=freeze(args.tokenizer)
    require(len({t['prompt'] for t in frozen['tasks'].values()})==120,'duplicate tasks')
    (out/'freeze.json').write_bytes(canonical(frozen))
    pins=dict.fromkeys(('build','pack','engram','draft','runtime','settings','overlay'),'0'*64)
    pins.update(compatible_pack='1'*64,tokenizer=frozen['tokenizer'],template=frozen['sources']['chat_template.jinja'])
    rejected(lambda:run_pair(None,args.tokenizer,frozen,pins,out/'forbidden','pilot','Q08',True))
    rejected(lambda:run_pair(None,args.tokenizer,frozen,pins,out/'forbidden','confirmation','T01-route',True))
    renderer=Renderer(args.tokenizer)
    result={'scope':'AUTHORED CONTROLS ONLY; no model measurements or certification',
            'freeze_sha256':digest(canonical(frozen))}
    for split in ('pilot','confirmation'):
        result[split]=controls(split,renderer,out)
    require(canonical(freeze(args.tokenizer))==canonical(frozen),'source drift')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
