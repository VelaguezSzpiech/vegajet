import json, subprocess, time, urllib.request
from pathlib import Path
ROOT=Path('$HOME/local-ai'); OUT=ROOT/'run/flash-progress-stability-c801e5'; OUT.mkdir(exist_ok=True)
URL='http://127.0.0.1:8080'; started=time.monotonic(); results=[]
def post(path,body,timeout=240):
    assert not (ROOT/'run/TRIPPED').exists(), 'guard trip'
    assert not (ROOT/'run/NO-GPU-STOP').exists(), 'user stop flag'
    req=urllib.request.Request(URL+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.load(r)
def count(text):
    return post('/v1/messages/count_tokens',{'model':'flash-next-coder','messages':[{'role':'user','content':text}]})['input_tokens']
try:
    for unit in ('mi50-guard','mi50-fan-curve'):
        subprocess.run(['systemctl','is-active','--quiet',unit],check=True)
    hw=next(Path('/sys/bus/pci/devices/<pci-0b>/hwmon').glob('hwmon*'))
    assert int((hw/'power1_cap').read_text())==130000000
    assert not (ROOT/'run/TRIPPED').exists()
    subprocess.run(['systemctl','--user','start','strata-coder'],check=True)
    for _ in range(100):
        assert not (ROOT/'run/TRIPPED').exists(), 'guard trip during startup'
        try:
            with urllib.request.urlopen(URL+'/v1/models',timeout=2) as r: json.load(r)
            break
        except OSError: time.sleep(1)
    else: raise RuntimeError('startup did not become ready')
    corpus=(ROOT/'run/ornith-assets/prompts/depth-65536.txt').read_text()
    question='\n\nReview the supplied code. Explain a concrete correctness issue and provide a Python implementation of its fix with tests. Do not repeat the supplied text.'
    lo,hi,best=0,len(corpus),0
    while lo<=hi:
        mid=(lo+hi)//2
        if count(corpus[:mid]+question)<=32768: best=mid;lo=mid+1
        else: hi=mid-1
    prompt=corpus[:best]+question
    actual=count(prompt)
    assert actual>=32000,actual
    (OUT/'prompt.txt').write_text(prompt)
    print('POPULATED_PROMPT_TOKENS',actual,flush=True)
    messages=[{'role':'user','content':prompt}]
    active_start=time.monotonic()
    topics=['boundary cases','concurrency','memory use','exception safety','data integrity','property tests','performance bottlenecks','API design']
    turn=0
    while time.monotonic()-active_start<600:
        if turn:
            messages.append({'role':'user','content':f'Now review {topics[(turn-1)%len(topics)]}. Give a different concrete implementation example and tests. Be detailed. Round {turn}.'})
        t=time.monotonic()
        response=post('/v1/chat/completions',{'model':'flash-next-coder','messages':messages,'max_tokens':1024,'temperature':0,'reasoning_effort':'none'})
        assert not (ROOT/'run/TRIPPED').exists(),'guard tripped'
        message=response['choices'][0]['message']
        assert message.get('content'),'no visible answer'
        row={'turn':turn,'wall_s':time.monotonic()-t,'response':response}
        results.append(row); (OUT/'responses.json').write_text(json.dumps(results,indent=2))
        print('COMPLETED_TURN',turn,'wall_s',round(row['wall_s'],2),'usage',response.get('usage'),flush=True)
        messages.append({'role':'assistant','content':message['content']});turn+=1
    summary={'initial_prompt_tokens':actual,'completed_turns':turn,'loaded_exercise_s':time.monotonic()-active_start,'total_s':time.monotonic()-started,'guard_trip':False}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print('REAL_CONTEXT_PASS',json.dumps(summary),flush=True)
except BaseException as exc:
    print('REAL_CONTEXT_FAILED',repr(exc),flush=True)
    subprocess.run(['systemctl','--user','stop','strata-coder'],timeout=45)
    (OUT/'failure.json').write_text(json.dumps({'error':repr(exc),'total_s':time.monotonic()-started,'completed_turns':len(results)}))
    raise
