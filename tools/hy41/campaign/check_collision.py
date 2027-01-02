#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Script a real guarded HTTP exchange crossing a task deadline during cleanup."""
import argparse
from email.message import Message
from io import BytesIO
from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'tasks'))
import offline
import transport_guard
from common import BUCKET, localhost, require, strict_json, write
from collect import scores
from measurements import check, ObservedRenderer
import natural

PACKETS=('read','real','token','finish','prompt','verified')


@contextmanager
def crossing(error, enabled=lambda: True):
    """The scripted producer emits its trace before the HTTP fault is delivered."""
    plain_ns=time.monotonic_ns
    tick=0
    complete,guarded,request=transport_guard.complete,transport_guard.exchange,localhost.exchange
    render=ObservedRenderer.render
    def render_delayed(renderer,query,cache):
        nonlocal tick
        if error=='render' and enabled() and localhost.exchange.step>=1:
            tick=601_000_000_000
        return render(renderer,query,cache)
    def inject(session, query, ids, deadline):
        nonlocal tick
        if not enabled() or error=='render':
            return complete(session,query,ids,deadline)
        producer=localhost.exchange
        edge=round(min(session.deadline,deadline)*1e9)
        normalize=session.normalize
        def delayed(*args):
            nonlocal tick
            if error=='binding':
                tick=edge+1_000_000-plain_ns()
            msg=normalize(*args)
            if error=='verified':
                tick=edge+1_000_000-plain_ns()
            return msg
        class Packet(BytesIO):
            def read(self):
                nonlocal tick
                tick=edge-1_000_000_000-plain_ns()
                if error=='read':
                    raise TimeoutError
                return super().read()
            def __exit__(self,*args):
                nonlocal tick
                if error not in ('verified','binding'):
                    tick=edge+200_000-plain_ns()
                return super().__exit__(*args)

        class Script:
            def __init__(self,address,port,timeout):
                require(address=='127.0.0.1' and port==session.port and timeout>0,'wrong endpoint')
            def connect(self):self.sock=None
            def request(self,verb,target,payload,headers):
                require(verb=='POST','missing submitted request')
                self.target=target
                self.reply=producer(session.port,target,deadline,json.loads(payload))
            def getresponse(self):
                nonlocal tick
                tick=edge+(200_000 if error=='socket' else -2_000_000_000)-plain_ns()
                if error in PACKETS or error=='binding':
                    if error=='token':
                        self.reply['token_ids'][0]^=1
                    if error in ('prompt','binding'):
                        for k in ('prompt_tokens','total_tokens'):
                            self.reply['usage'][k]+=1
                        tm=self.reply['timings']
                        if tm['prompt_ms']:
                            tm['prompt_tokens_per_second']=tm['prompt_tok_per_s']=round(
                                1000*self.reply['usage']['prompt_tokens']/tm['prompt_ms'],1)
                    if error=='finish':
                        # Preserve a well-formed response while contradicting
                        # what its native IDs actually requested.
                        msg=self.reply['choices'][0]['message']
                        if msg.get('tool_calls'):
                            fn=msg['tool_calls'][0]['function']
                            fn['arguments']='{"path":"unrelated"}'
                        else:
                            require(type(msg.get('content')) is str,'missing final answer')
                            msg['content']+=' altered'
                    raw=json.dumps(self.reply).encode()
                    transport_guard.decode(raw.decode(),self.target)
                    packet=Packet(raw)
                    packet.headers=Message()
                    packet.headers['Content-Type']='application/json'
                    packet.headers['Content-Length']=str(len(raw))
                    packet.status=200
                    packet.length=len(raw)
                    return packet
                if error=='reset':
                    raise ConnectionResetError
                if error=='os':
                    raise OSError
                if error=='incomplete':
                    raise http.client.IncompleteRead(b'0')
                raise TimeoutError
            def close(self):
                nonlocal tick
                if error not in ('verified','binding'):
                    tick=edge+1_000_000-plain_ns()
        with patch.object(localhost,'exchange',request),\
             patch.object(session,'normalize',delayed),\
             patch.object(transport_guard,'exchange',guarded),\
             patch.object(http.client,'HTTPConnection',Script):
            return complete(session,query,ids,deadline)
    with patch.object(time,'monotonic',lambda:(plain_ns()+tick)/1e9),\
         patch.object(time,'monotonic_ns',lambda:plain_ns()+tick),\
         patch.object(ObservedRenderer,'render',render_delayed),\
         patch.object(transport_guard,'complete',inject):
        yield


def challenge(folder,error,cold):
    if error=='binding':
        # A prompt-count contradiction reaches the pre-normalization binding
        # after a successful exchange. It deliberately aborts the collection.
        from check_interrupted import challenge as interrupted
        return dict(script=error,cold=cold,**interrupted(folder,2,cold))
    args=offline.options(folder,'T02',count=1,cold=cold,task_id='pilot-tool-00')
    with crossing(error):
        rows,_,_=offline.execute(args)
    row,=rows
    obs,=row['observations']
    proof=strict_json((folder/'measurements.jsonl').read_bytes())
    summary=scores(rows,0,offline=True)
    outcome=error=='verified'
    submitted=error!='render'
    broken=error=='read' or (submitted and error not in PACKETS)
    require(row['status']=='timeout' and not row['solved'] and row['native_generated']>0 and
            row['native_generated']==row['discarded' if submitted else 'generated'] and
            row['generated' if submitted else 'discarded']==0 and row['calls']==int(not submitted) and
            len(obs['native_ids_sha256'])==64 and obs['received'] is (outcome or not submitted),
            'lost native output, deadline, or model credit')
    require(summary['unverified_timeouts']==int(not outcome) and
            summary['verified_timeouts']==int(outcome) and summary['transport_errors']==int(broken) and
            row['deadline_class']==('session' if outcome else 'unverified-transport' if submitted else 'render') and
            obs['error']==('OSError' if broken else 'TimeoutError' if submitted else None),
            'transport error classified as model timeout')
    if outcome:
        for key in ('calls_sha256','tool_count','reasoning_tokens','content_sha256','finish'):
            altered={k:v for k,v in obs.items() if k!=key}
            offline.rejected(lambda:check({**row,'observations':[altered]},proof))
    if broken:
        item=obs['deadline_collision']
        root=dict(reset='ConnectionResetError',os='OSError',incomplete='IncompleteRead',early='TimeoutError',
                  read='TimeoutError',socket='TimeoutError')
        require(item['names'][-1]==root[error] and
                item['phase']==('read' if error=='read' else 'getresponse') and
                ((item['observed_ns']<item['deadline_ns']) is (error!='socket')) and
                item['deadline_ns']<proof['sessions'][0][1],
                'cleanup hid an underlying failure')
        for field in ('observed_ns','deadline_ns','names','phase'):
            altered={**obs,'deadline_collision':{**item,field:0}}
            offline.rejected(lambda:check({**row,'observations':[altered]},proof))
    for split in ('pilot','confirmation'):
        report=dict(split=split,comparison='T02',count=120,regraded=120,missing=[],ordered_inputs=True,
                    statuses={'timeout':1},drift=[],input_collections=[dict(status='COLLECTED')],
                    transport_errors=summary['transport_errors'],unverified_timeouts=summary['unverified_timeouts'],
                    verified_timeouts=summary['verified_timeouts'],
                    natural=dict(complete=True,matched_cold=True,registered=dict(primary='tool'),
                                 solve=dict(tool=dict(delta=.5,ci95=[.2,.9]))))
        natural.verdict(report)
        require(report['eligible_for_confirmation'] is (outcome and split=='pilot') and
                report['quality_gain'] is (outcome and split=='confirmation') and not report['promotion'],
                'wrong counterfactual quality verdict')
    return dict(cold=cold,script=error,classification=row['deadline_class'],error=obs['error'],
                origin=obs.get('deadline_collision'),native_tokens=row['native_generated'],
                native_regrades=1,grade_credit=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--script',choices=('reset','os','incomplete','early','render','socket','binding',
                                        *PACKETS),required=True)
    p.add_argument('--cold',action='store_true')
    a=p.parse_args()
    require(a.out.resolve().is_relative_to((BUCKET/'tools').resolve()) and not a.out.exists(),
            'new CPU control path required')
    details=challenge(a.out,a.script,a.cold)
    result=dict(status='PASS',scope='scripted CPU HTTP, synthetic cleanup across 600s deadline',
                device_access=False,model_measurements=0,**details)
    write(a.out/'summary.json',result)
    print(json.dumps(result))
