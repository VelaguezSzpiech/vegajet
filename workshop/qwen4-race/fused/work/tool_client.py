"""tool_client.py PORT: calls a tool, gives back the result, forced and named calls."""
import json,sys,time,urllib.request
U=f'http://127.0.0.1:{sys.argv[1]}'; bad=0
for _ in range(400):
    try: urllib.request.urlopen(U+'/health',timeout=2); break
    except OSError: time.sleep(.25)
else: sys.exit('server did not start')
T=[{'type':'function','function':{'name':'get_weather','description':'Current weather of a city','parameters':{'type':'object','properties':{'city':{'type':'string'},'days':{'type':'integer','description':'number of days, 1 to 7'}},'required':['city','days']}}},
   {'type':'function','function':{'name':'write_file','description':'Write a text file','parameters':{'type':'object','properties':{'path':{'type':'string'},'text':{'type':'string'}},'required':['path','text']}}}]
def ask(ms,**k):
    r=urllib.request.Request(U+'/v1/chat/completions',json.dumps({'model':'q','messages':ms,'max_tokens':900,'temperature':0,'tools':T,**k}).encode(),{'Content-Type':'application/json'})
    t=time.time(); c=json.load(urllib.request.urlopen(r,timeout=100))['choices'][0]; m=c['message']
    print(f"{time.time()-t:.2f} s, {c['finish_reason']}, calls {[(x['function']['name'],x['function']['arguments'][:120]) for x in m.get('tool_calls') or []]}, text {(m.get('content') or '')[:120]!r}",flush=True); return m,c['finish_reason']
def check(ok,what):
    global bad
    if not ok: bad+=1; print('   WRONG:',what)
ms=[{'role':'user','content':'What will the weather be in Oslo and in Rome for the next 3 days? Use the tool for both cities.'}]
m,why=ask(ms); cs=m.get('tool_calls') or []; check(why=='tool_calls' and cs,'no call')
for c in cs: a=json.loads(c['function']['arguments']); check(isinstance(a.get('days'),int) and isinstance(a.get('city'),str),a)
ms.append(m)
for c in cs: ms.append({'role':'tool','tool_call_id':c['id'],'content':json.dumps({'city':json.loads(c['function']['arguments'])['city'],'forecast':['sunny 21C','rain 14C','cloudy 17C']})})
for _ in range(3):  # without thinking the model may ask for one city at a time
    m,why=ask(ms); cs=m.get('tool_calls') or []
    if not cs: break
    ms.append(m)
    for c in cs: ms.append({'role':'tool','tool_call_id':c['id'],'content':json.dumps({'city':json.loads(c['function']['arguments'])['city'],'forecast':['rain 9C','rain 8C','sunny 12C']})})
if 1: check(why=='stop' and 'Oslo' in m['content'],'no answer from the results')
m,why=ask([{'role':'user','content':'Write a file /tmp/a.html with a small HTML page that has a heading and a list of two items.'}]); cs=m.get('tool_calls') or []; check(cs and '<' in json.loads(cs[0]['function']['arguments']).get('text',''),'no file')
m,why=ask([{'role':'user','content':'Hello, my city is Paris.'}],tool_choice='required'); check(why=='tool_calls','not forced')
m,why=ask([{'role':'user','content':'Hello, my city is Paris.'}],tool_choice={'type':'function','function':{'name':'get_weather'}}); cs=m.get('tool_calls') or []; check(cs and cs[0]['function']['name']=='get_weather','wrong tool')
m,why=ask([{'role':'user','content':'Say hello in one word.'}]); check(why=='stop' and not m.get('tool_calls'),'needless call')
print('wrong:',bad); sys.exit(bad>0)
