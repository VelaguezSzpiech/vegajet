"""chat_client.py PORT OUT.json: a conversation with the server; prints times, keeps the texts."""
import json,sys,time,urllib.request
port,out=sys.argv[1:3]; U=f'http://127.0.0.1:{port}'
for _ in range(400):
    try: urllib.request.urlopen(U+'/health',timeout=2); break
    except OSError: time.sleep(.25)
else: sys.exit('server did not start')
def ask(ms,n,stream=True):
    r=urllib.request.Request(U+'/v1/chat/completions',json.dumps({'model':'q','messages':ms,'max_tokens':n,'temperature':0,'stream':stream}).encode(),{'Content-Type':'application/json'})
    t=time.time(); first=None; text=think=''; why=None
    with urllib.request.urlopen(r,timeout=120) as f:
        if not stream:
            c=json.load(f); m=c['choices'][0]; text=m['message'].get('content') or ''; think=m['message'].get('reasoning_content') or ''; why=m['finish_reason']; print('   usage',c.get('usage'))
        else:
            for l in f:
                if not l.startswith(b'data: ') or b'[DONE]' in l: continue
                for c in json.loads(l[6:]).get('choices',[]):
                    d=c['delta']; text+=d.get('content') or ''; think+=d.get('reasoning_content') or ''; why=c.get('finish_reason') or why
                    if first is None and (d.get('content') or d.get('reasoning_content')): first=time.time()-t
    print(f'   first text after {1e3*(first or 0):.0f} ms, all {time.time()-t:.2f} s, {why}, thought {len(think)} chars, answer {len(text)}: {text[:90]!r}',flush=True)
    return {'text':text,'think':think,'why':why}
src=open('/srv/dev/projects/qwen4-race/fused/src/tools/q4/q4_draft_inputs.hpp').read(); log=[]; talk=[]
for q,n in (('What is the capital of Australia? Answer in one sentence.',400),('And how many people live there, roughly? One sentence.',400),
            ('Rename the struct DraftInputs to CheckInputs in this file. Print the complete file and nothing else.\n```cpp\n'+src+'```',1800),('Now rename the method stage to prepare as well. Print the complete file again and nothing else.',1800)):
    talk.append({'role':'user','content':q}); a=ask(talk,n); log.append(a); talk.append({'role':'assistant','content':a['text'],'reasoning_content':a['think']}); time.sleep(1.5)
log.append(ask([{'role':'user','content':'Write one short sentence about the sea.'}],300,False))
for bad in ({'messages':talk[:1],'logprobs':True},{'messages':[]}):
    try: urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps(bad).encode(),{'Content-Type':'application/json'}),timeout=20); print('   NOT REFUSED',list(bad))
    except urllib.error.HTTPError as e: print('   refused',e.code,e.read()[:110])
json.dump(log,open(out,'w'))
