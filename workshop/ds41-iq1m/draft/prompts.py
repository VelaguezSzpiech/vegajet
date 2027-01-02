# writes prompts.txt for cap.cpp: name, token count, ids. Chat template of the 1214 model.
import json,re,jinja2
from tokenizers import Tokenizer
R='$MNT/e/models-test/deepseek-v4.1-flash-1214/'; t=Tokenizer.from_file(R+'tokenizer.json')
c=json.load(open(R+'tokenizer_config.json')); tok=lambda x:x if isinstance(x,str) or x is None else x['content']
env=jinja2.Environment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols']); env.filters['tojson']=lambda x,**k:json.dumps(x,ensure_ascii=False)
def bad(m): raise ValueError(m)
env.globals['raise_exception']=bad
T=env.from_string(open(R+'chat_template.jinja').read())
P={
'code1':'Write a Python function that merges overlapping intervals in a list of (start, end) tuples. Include type hints and three example calls.',
'code2':'Implement an LRU cache class in C++17 with get and put in O(1). Show the full code with a small main function.',
'code3':'Write a SQL query that returns the top three customers by total order value per country. Then explain which indexes help.',
'code4':'Here is a function:\n\ndef mean(xs):\n    s = 0\n    for x in xs:\n        s += x\n    return s / len(xs)\n\nRewrite it so that it handles empty input, any iterable and large floats well, and add pytest tests.',
'code5':'Write a JavaScript function debounce(fn, wait) with a cancel method, and a short usage example in plain HTML.',
'code6':'Write a bash script that finds all files over 100 MB below a folder, sorts them by size and prints the size in a readable form.',
'prose1':'Explain to a beginner how a heat pump works and when it is a better choice than a gas boiler.',
'prose2':'Write a short story about a lighthouse keeper who finds a letter in a bottle.',
'prose3':'Erkläre in einfachen Worten, warum der Himmel blau ist und warum er am Abend rot wird.',
'prose4':'Compare the causes of the First World War given by historians. Give three main positions.',
'prose5':'I have a job interview tomorrow for a warehouse manager position. How should I prepare this evening?',
'prose6':'Summarize the main differences between TCP and UDP and give two typical uses for each.',
}
out=[]
for think in (False,True):
    for k,v in P.items():
        if think and k[-1] not in '12': continue
        s=T.render(messages=[dict(role='user',content=v)],add_generation_prompt=True,bos_token=tok(c.get('bos_token')),eos_token=tok(c.get('eos_token')),thinking=think,enable_thinking=think)
        ids=t.encode(s,add_special_tokens=False).ids; out.append((k+('t' if think else ''),ids))
        if k=='code1': print(repr(s[-160:]))
open('prompts.txt','w').write(''.join(f'{n} {len(i)} {" ".join(map(str,i))}\n' for n,i in out)); print([(n,len(i)) for n,i in out])
