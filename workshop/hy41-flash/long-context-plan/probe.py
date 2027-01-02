import os,sys,time,urllib.request,json,subprocess,signal,hashlib,concurrent.futures as cf
from pathlib import Path
out=Path('results')
ctx=int(sys.argv[1])
tag=str(ctx)+('-stock' if '--stock' in sys.argv else '-overlay')
port=18141
url=f'http://127.0.0.1:{port}/v1/'
def ask(label,prompt,draft=True,cache='off',n=32,**kwargs):
    chat=isinstance(prompt,str)
    payload=dict(max_tokens=n,return_token_ids=True,drafts=draft,prefix_cache=cache,**kwargs)
    if chat:payload['messages']=[{'role':'user','content':prompt}]
    else:payload['prompt']=prompt
    start=time.monotonic()
    req=urllib.request.Request(url+('chat/completions' if chat else 'completions'),json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=4900) as f:r=json.load(f)
    ids=r['token_ids']
    row=dict(label=label,wall=round(time.monotonic()-start,3),start=start,sha=hashlib.sha256(str(ids).encode()).hexdigest(),finish=r['choices'][0]['finish_reason'],usage=r['usage'],**r['timings'])
    if chat:row['answer']=r['choices'][0]['message']['content']
    print(json.dumps(row),flush=True)
    return ids
def run():
    for sz in [128,2047,2048,2049,2633,3497]:
        prompt=([44,13,22,17,46,16,92,881,219,65]*((sz+9)//10))[:sz]
        for j,(d,c) in enumerate([(False,'off'),(False,'off'),(True,'off'),(True,'live')]):
            ask(f'boundary-{sz}-{j}',prompt,d,c,12)
    for i in range(5):
        for j,d in enumerate([False,True,False] if i%2==0 else [True,False,True]):
            ask(f'code-{i}-{j}-{int(d)}','Write a Python function to parse a CSV file into a list of typed records. Include type hints and thorough unit tests.',d,n=160,reasoning_effort='no_think')
    for count in [1,2,4,8]:
        with cf.ThreadPoolExecutor(count) as pool:
            list(pool.map(lambda i:ask(f'client-{count}-{i}',f'List 50 major cities, starting with number {i+1}.',n=64,reasoning_effort='no_think'),range(count)))
    for mode in ('no_think','high'):
        for i in range(6):
            ask(f'math-{mode}-{i}',f'Output only the integer result of {17+i} * {23+i} + 9.',n=256,reasoning_effort=mode)
    for j,d in enumerate([False,True,False]):
        ask(f'8k-{j}',[44,13,22,17,46,16,92,881]*1024,d,n=128)
if __name__=='__main__':
    with open(out/(tag+'.server'),'x') as log:
        p=subprocess.Popen(['vegajet-hy41','--ctx',str(ctx),'--hours','2','--wait','30','--port',str(port)]+sys.argv[2:],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(450):
                if p.poll()!=None:raise RuntimeError('launcher exited '+str(p.returncode))
                if 'READY' in (out/(tag+'.server')).read_text(errors='replace'):
                    with urllib.request.urlopen(url+'models',timeout=5) as f:print(f.read(),file=sys.stderr)
                    break
                time.sleep(1)
            else:raise TimeoutError()
            run()
        finally:
            if p.poll()==None:p.send_signal(signal.SIGINT)
            print('launcher exit',p.wait(timeout=100),file=sys.stderr)
