"""many_client.py PORT: questions one after the other, then all at once; the texts must be equal."""
import json,sys,threading,time,urllib.request
U=f'http://127.0.0.1:{sys.argv[1]}'
for _ in range(400):
    try: urllib.request.urlopen(U+'/health',timeout=2); break
    except OSError: time.sleep(.25)
else: sys.exit('server did not start')
def ask(q,n,out=None,i=0,stop_after=None):
    r=urllib.request.Request(U+'/v1/chat/completions',json.dumps({'model':'q','messages':[{'role':'user','content':q}],'max_tokens':n,'temperature':0,'stream':True,'stream_options':{'include_usage':True}}).encode(),{'Content-Type':'application/json'})
    t=time.time(); first=None; text=''; k=0; gaps=[]; last=None; use=0
    with urllib.request.urlopen(r,timeout=120) as f:
        for l in f:
            if not l.startswith(b'data: ') or b'[DONE]' in l: continue
            d=json.loads(l[6:]); use=(d.get('usage') or {}).get('completion_tokens',use)
            for c in d.get('choices',[]):
                s=(c['delta'].get('reasoning_content') or '')+(c['delta'].get('content') or '')
                if s:
                    now=time.time(); text+=s; k+=1; first=first or now-t
                    if last: gaps.append(now-last)
                    last=now
            if stop_after and k>=stop_after: break
    x={'text':text,'tokens':use,'first':first or 0,'all':time.time()-t,'gap':max(gaps or [0])}
    if out is not None: out[i]=x
    return x
src=open('/srv/dev/projects/qwen4-race/fused/src/tools/q4/q4_cache.hpp').read()
Q=[('Explain in about 150 words how a heat pump works.',300),('Write a Python function that parses an ISO date without libraries.',300),('Tell a short story about a lighthouse keeper.',300),('What are three differences between TCP and UDP?',300)]
long=('What does the class in this file do? Two sentences.\n```cpp\n'+src+'```',300)
one=[ask(*q) for q in Q]; alone=ask(*long)
print('alone: '+', '.join(f"{x['tokens']/(x['all']-x['first']):.0f}" for x in one+[alone])+f" tok/s, long prompt first text after {alone['first']*1e3:.0f} ms",flush=True)
def together(qs,delay):
    out=[None]*len(qs); th=[]; t=time.time()
    for i,q in enumerate(qs):
        th.append(threading.Thread(target=ask,args=(*q,out,i))); 
        if delay[i]: time.sleep(delay[i])
        th[-1].start()
    for x in th: x.join()
    return out,time.time()-t
for n in (2,3,4):
    o,s=together(Q[:n],[0]*n); same=[a['text']==b['text'] for a,b in zip(o,one)]
    print(f"{n} at once: {sum(x['tokens'] for x in o)/s:.0f} tok/s with prompts, first text after {max(x['first'] for x in o)*1e3:.0f} ms at most, "+('EQUAL' if all(same) else f'DIFFERENT {same}'),flush=True)
new=(long[0].replace('What does','Say what').replace(' do?',' does.'),300)
o,s=together(Q[:3]+[new],[0,0,0,.4]); same=[a['text']==b['text'] for a,b in zip(o[:3],one)]
print(f"new long prompt joins three chats: its first text after {o[3]['first']*1e3:.0f} ms, longest gap of the others {max(x['gap'] for x in o[:3])*1e3:.0f} ms, "+('EQUAL' if all(same) else f'DIFFERENT {same}'),flush=True)
print('the same alone:', 'EQUAL' if ask(*new)['text']==o[3]['text'] else 'DIFFERENT')
ask(*Q[2],stop_after=10); t=time.time(); x=ask(*Q[0]); print(f"after a client left: first text after {x['first']*1e3:.0f} ms, "+('EQUAL' if x['text']==one[0]['text'] else 'DIFFERENT'))
