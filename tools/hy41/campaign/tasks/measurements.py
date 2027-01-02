# SPDX-License-Identifier: AGPL-3.0-only
"""Retain the monotonic session spans and process CPU readings behind each result."""
import math
import time
from types import FunctionType
from common import canonical, digest, paired, require, strict_json, observed_grade
import admissions
from regrade import TRANSPORT


class Clock:
    """Keep raw boundaries without changing global time, frozen code or its caches."""
    def __init__(self, function):
        self.samples=[]
        # Give just this function an isolated globals dictionary. Its bytecode,
        # original closures, arguments, dependencies and clock sources are unchanged.
        self.run=FunctionType(function.__code__,dict(function.__globals__,time=self),
                              function.__name__,function.__defaults__,function.__closure__)
        self.run.__kwdefaults__=function.__kwdefaults__

    def process_time_ns(self):
        stamp=time.process_time_ns()
        self.samples.append(stamp)
        return stamp

    def monotonic(self):
        stamp=time.monotonic()
        self.samples.append(stamp)
        return stamp

    def take(self):
        values,self.samples=self.samples,[]
        return values


class ObservedRenderer(paired.Renderer):
    def __init__(self, path):
        super().__init__(path)
        self.samples = []
        self.cpu=Clock(paired.Renderer.render)
        self.trial=Clock(paired.trial)
        self.grade_spans=[]
        self.worker_timeout=False
        self.trial.run.__globals__['grade']=self.grade

    def grade(self,*args,**kwargs):
        begin=time.monotonic_ns()
        try:
            result,self.worker_timeout=observed_grade(*args,**kwargs)
            return result
        finally:
            self.grade_spans.append([begin,time.monotonic_ns()])

    def render(self, request, cache):
        begin = time.monotonic_ns()
        cpu0 = time.process_time_ns()
        text, ids, stats = self.cpu.run(self,request,cache)
        cpu1 = time.process_time_ns()
        end = time.monotonic_ns()
        self.samples.append(dict(begin=begin,end=end,cpu0=cpu0,cpu1=cpu1,
                                 phases=self.cpu.take(),**stats))
        return text, ids, stats


def validate_costs(row):
    sessions = [obs['session_wall_s'] for obs in row['observations']]
    require(all(type(s) in (float,int) and math.isfinite(s) and s > 0 for s in sessions)
            and sum(sessions) <= row['request_s'] + 1e-6,
            'session spans outside the measured request')
    for t in row['turns']:
        require(all(type(t[k]) is int and 0 <= t[k] <= row['request_s']*1e9 + 1_000_000
                    for k in ('tokenizer_cpu_ns','render_ns')), 'renderer timings outside request')


def record(index, renderer, bound, arrival, ready, graded, start, outer):
    samples, renderer.samples = renderer.samples, []
    http, bound.samples = bound.samples, []
    health,bound.admission=bound.admission,None
    grading,renderer.grade_spans=renderer.grade_spans,[]
    expired,renderer.worker_timeout=renderer.worker_timeout,False
    return dict(ordinal=index, arrivals_s=arrival, ready_s=ready, graded_s=graded,
                start_s=start, renderer=samples, sessions=http, trial=renderer.trial.take(),
                session_admission=health,grading=grading,outer_ns=outer,worker_timeout=expired)


def deadline_class(row,proof,observations):
    """Distinguish a measured deadline from an early link timeout."""
    if row['status']!='timeout':
        return None
    if any(obs['error'] in TRANSPORT for obs in observations):
        return 'unverified-transport'
    clock=proof['trial']
    if len(clock)<2 or proof['session_admission'] is None:
        return 'unverified-admission'
    normal=clock[0]+paired.LIMITS['seconds']
    active=proof['start_s']+paired.LIMITS['seconds'] if row['cold'] else normal
    if len(row['turns'])==len(observations)+1 and clock[-2]>=normal:
        return 'render'
    if not observations or clock[-1]<active:
        return 'unverified-transport'
    if observations[-1]['error']=='TimeoutError':
        # A 200 envelope may be syntactically valid but unrelated to this
        # prompt. An expiry in exchange cleanup loses normalization, so only
        # the later, post-normalization remaining() check is eligible.
        last=observations[-1]
        complete=('calls_sha256','tool_count','reasoning_tokens','content_sha256','finish',
                  'output_tokens','output_ids_sha256','render_sha256','route')
        return ('session' if last.get('received') is True and 'deadline_collision' not in last
                and all(k in last for k in complete)
                and proof['sessions'] and proof['sessions'][-1][1]>=round(active*1e9)-1
                else 'unverified-transport')
    return 'trial' if clock[-1]>=normal else 'cold'


def check(row, proof):
    validate_costs(row)
    arrival, ready, graded, start = [proof[k] for k in ('arrivals_s','ready_s','graded_s','start_s')]
    require(proof['ordinal']==row['ordinal'] and all(type(t) is float and math.isfinite(t) for t in
                (arrival,ready,graded,start)) and 0<start<=arrival<=ready<graded,
            'invalid measurement clocks')
    setup = arrival-start if row['cold'] else 0.
    clock=proof['trial']
    require(len(clock)>=2 and all(type(t) is float and math.isfinite(t) for t in clock)
            and clock==sorted(clock) and ready<=clock[0]<clock[-1]<=graded
            and clock[-1]-clock[0]==row['request_s'],
            'request duration disagrees with frozen trial clock')
    entry,waiting,cooled,prepared,returned,finished=proof['outer_ns']
    require(all(type(t) is int and t>0 for t in proof['outer_ns'])
            and entry<=round(arrival*1e9)<=waiting<cooled<=prepared<=round(ready*1e9)
            and round(clock[-1]*1e9)<=returned<=round(graded*1e9)<=finished,
            'cooling entry or executable grade timing changed')
    ran=bool(row['final'] and clock[-1]<clock[0]+paired.LIMITS['seconds'])
    timeout=proof.get('worker_timeout',False)
    require(type(timeout) is bool and row.get('worker_timeout',False) is timeout and
            (not timeout or ran and row['kind'] in ('fix','feature') and not row['passed']
             and not row['solved'] and row['status'] in ('wrong','timeout')),
            'invalid executable grader timeout')
    require(len(proof['grading'])==int(ran),'missing or unearned grading record')
    if ran:
        left,right=proof['grading'][0]
        require(type(left) is type(right) is int and round(clock[-1]*1e9)<=left<right<=returned,
                'grade outside measured task interval')
    expected=2+2*len(row['turns'])
    deadline_type=deadline_class(row,proof,row['observations'])
    require(row.get('deadline_class')==deadline_type,'unproven or altered task timeout')
    render_timeout=deadline_type=='render'
    early=(render_timeout or bool(row['observations'][-1].get('error'))
           or row['turns'][-1].get('finish')=='length')
    require(len(clock)==expected-int(early) and
            (not early or row['status'] in ('length','timeout','invalid','transport')),
            'missing or unexpected intermediate deadline observations')
    deadline=(start if row['cold'] else clock[0])+paired.LIMITS['seconds']
    require(clock[-1]<deadline or row['status']=='timeout','completed after deadline')
    require(abs(row['startup_s']-setup)<1e-6 and abs(row['cooling_s']-(ready-arrival))<1e-6
            and abs(row['end_to_end_s']-(graded-arrival+setup))<1e-6
            and row['request_s'] <= graded-ready+1e-6,'invalid measured trial span')
    stamp=row['temperature'][4]
    require(type(stamp) is int and waiting-750_000_000<=stamp<=cooled,
            'temperature frame did not cover task admission')
    gate=proof['session_admission']
    stamp=gate['observed_ns']
    require(stamp>=int(clock[0]*1e9)-1 and gate['temperature'][4]>=row['temperature'][4] and
            gate==admissions.observed(gate['temperature'],stamp),'invalid session health receipt')
    previous=stamp
    previous_cpu=0
    require(proof['renderer'] and proof['sessions'] and
            (proof['sessions'][-1][1]-proof['renderer'][0]['begin'])/1e9 <= row['request_s']+1e-6,
            'inter-turn or rendering time missing from request')
    turns=row['turns'][:-1] if render_timeout else row['turns']
    renders=proof['renderer'][:-1] if render_timeout else proof['renderer']
    for i,(sample,session,turn,obs) in enumerate(zip(renders,proof['sessions'],turns,
                                                    row['observations'],strict=True)):
        begin,end,cpu0,cpu1 = [sample[k] for k in ('begin','end','cpu0','cpu1')]
        left,right = session
        if 'deadline_collision' in obs:
            item=obs['deadline_collision']
            require(obs['error']=='OSError' and obs['received'] is False
                    and type(item['observed_ns']) is type(item['deadline_ns']) is int
                    and item['phase'] in ('enter','read','exit','response','pending','close','connect',
                                          'request','getresponse','deadline')
                    and left<=item['observed_ns']<=right and abs(item['deadline_ns']-deadline*1e9)<2
                    and type(item['names']) is list and item['names']
                    and all(type(name) is str and name for name in item['names']),
                    'unverified transport and deadline collision')
        r0,r1,t0,t1=sample['phases']
        before=round(clock[1+2*i]*1e9)
        after=round(clock[2+2*i]*1e9)
        require(all(type(t) is int and t>0 for t in (begin,end,cpu0,cpu1,left,right,r0,r1,t0,t1))
                and previous <= begin < end <= left < right <= int(clock[-1]*1e9)+1
                and end<=before+1 and before<=left+1 and right<=after+1
                and previous_cpu<=cpu0<=r0<=r1<=t0<=t1<=cpu1
                and sample['render_ns']==r1-r0 and sample['tokenizer_cpu_ns']==t1-t0
                and abs((right-left)/1e9-obs['session_wall_s'])<1e-9,
                'inconsistent independent timing records')
        fields = ['render_ns','tokenizer_cpu_ns','hit','prompt_tokens','ids_sha256','render_sha256']
        require(canonical({k:sample[k] for k in fields}) == canonical({k:turn[k] for k in fields}),
                'renderer receipt mismatch')
        previous=max(right,after-1)
        previous_cpu=cpu1
    if render_timeout:
        sample=proof['renderer'][-1]
        begin,end,cpu0,cpu1=[sample[k] for k in ('begin','end','cpu0','cpu1')]
        r0,r1,t0,t1=sample['phases']
        fields=['render_ns','tokenizer_cpu_ns','hit','prompt_tokens','ids_sha256','render_sha256']
        require(all(type(t) is int and t>0 for t in (begin,end,cpu0,cpu1,r0,r1,t0,t1)) and
                previous<=begin<end<=round(clock[-2]*1e9)+1 and clock[-2]>=clock[0]+paired.LIMITS['seconds']
                and previous_cpu<=cpu0<=r0<=r1<=t0<=t1<=cpu1 and
                sample['render_ns']==r1-r0 and sample['tokenizer_cpu_ns']==t1-t0 and
                canonical([sample[k] for k in fields])==canonical([row['turns'][-1][k] for k in fields]),
                'different undispatched continuation')


def attempt(row,proof):
    return dict(ordinal=row['ordinal'],id=row['id'],arm=row['arm'],status=row['status'],
                sha256=digest(row),temperature=row['temperature'],start=proof['ready_s'],
                observed_ns=proof['outer_ns'][2],
                session_admission=proof['session_admission'],intervals=proof['sessions'],
                wall=proof['graded_s']-proof['ready_s'])


def origin(report):
    start,ready=report['client_started_s'],report['ready_seconds']
    first,last=report['hardware_interval_ns']
    begin,end=report['collection_interval_ns']
    require(all(type(t) is float and math.isfinite(t) and t>0 for t in (start,ready))
            and round(start*1e9)<=first<=round((start+ready)*1e9)<=begin<end<=last,
            'startup does not bracket the initial hardware and READY observations')
    if report.get('wall') is not None:
        require(last<=round((start+report['wall'])*1e9)+1,'hardware extends beyond supervised elapsed time')
    return start


def retained(path, rows, report=None, *, attempts=None):
    stream = [strict_json(line) for line in path.read_bytes().splitlines()]
    if attempts is not None:
        require(canonical(attempts)==canonical([attempt(row,proof) for row,proof in zip(rows,stream,strict=True)]),
                'different measured HTTP spans or temperatures')
    start = end = None
    last_cpu=0
    last_outer=0
    process=origin(report) if report is not None else None
    for row, proof in zip(rows,stream,strict=True):
        check(row,proof)
        require(last_outer<=proof['outer_ns'][0],'overlapping task boundary captures')
        last_outer=proof['outer_ns'][-1]
        require(proof['renderer'][0]['cpu0']>=last_cpu,'renderer CPU clock reset within a process')
        last_cpu=proof['renderer'][-1]['cpu1']
        if report is not None:
            grouped=report.get('natural_only',False)
            require(grouped is row.get('natural',False) and
                    (not grouped or row['cold'] is (start is None) and proof['start_s']==process),
                    'different natural launch or startup assignment')
            if row['cold']:
                require(proof['start_s']==process and row['startup_s']>=report['ready_seconds'],
                        'cold startup omitted queueing, loading or readiness')
            stamp=row['temperature'][4]
            lo,hi=report['hardware_interval_ns']
            begin,end_ns=report['collection_interval_ns']
            if not row['cold'] and not grouped:
                require(begin<=round(proof['start_s']*1e9)+1<=end_ns,'warm start outside callback')
            require(lo<=report['ready_monotonic_ns']<=stamp<=hi and
                    begin<=int(proof['arrivals_s']*1e9)+1 and int(proof['graded_s']*1e9)<=end_ns+1
                    and lo<=begin<end_ns<=hi,'task outside observed hardware interval')
            if 'pulses' in report:
                require(report['pulses']['first']<=stamp<=report['pulses']['last'],
                        'task outside heartbeat interval')
            require(start is None or prev<=stamp,'nonmonotonic hardware observations')
            prev=stamp
        require(start is None or start == proof['start_s'] and end <= proof['arrivals_s'],
                'inconsistent launch identity or overlapping serial tasks')
        start, end = proof['start_s'], proof['graded_s']
    if report is not None and 'quality' in report:
        measured=report['quality']
        published=measured['summary_ns']
        require(type(published) is int and last_outer<=published<=report['collection_interval_ns'][1]
                and measured['elapsed_s']==published/1e9-start,
                'collection summary not bound to task clock')
    return end-start
