"""Offline preflight over a complete tool block. No model or tool runs."""
import sys,json,time
sys.path.insert(0,'/srv/dev/opt/vegajet-hy41/current')
from hy41_text import Tokenizer, Parser
tok=Tokenizer()
schema=[{'type':'function','function':{'name':'read','parameters':{'type':'object','properties':{'path':{'type':'string'}},'required':['path'],'additionalProperties':False}}}]
symbols=Parser(tok,False,schema).ids
def validate(block):
    allowed={'start':{'calls':'list'},'list':{'call':'name'},'name':{'key':'key','call_end':'more'},'key':{'key_end':'eq'},'eq':{'value':'arg'},'arg':{'value_end':'next'},'next':{'key':'key','call_end':'more'},'more':{'call':'name','calls_end':'done'}}
    state='start'
    raw=bytearray()
    for token in block:
        if token not in symbols:
            if state not in ('name','key','arg') or token in tok.names:raise ValueError('unexpected text')
            raw.extend(tok.raw(token))
            continue
        if symbols[token] not in allowed.get(state,{}):raise ValueError('delimiter')
        name=raw.decode()
        raw.clear()
        if state=='name':
            if name!='read':raise ValueError('unknown tool')
            keys=set()
        if state=='key':
            if name!='path' or name in keys:raise ValueError('invalid key')
            keys.add(name)
        if symbols[token]=='call_end' and keys!={'path'}:raise ValueError('missing key')
        state=allowed[state][symbols[token]]
    if state!='done':raise ValueError('incomplete')
def run(block):
    p=Parser(tok,False,schema)
    calls=[x['function'] for i in block for tag,x in p.feed(i) if tag=='tool']
    return [json.loads(c['arguments']) for c in calls]
def make(v):
    return '<tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>'+v+'</arg_value:opensource></tool_call:opensource>'
def wrap(body):return '<tool_calls:opensource>'+body+'</tool_calls:opensource>'
valid=['a','héllo🙂','a\nb','{"nested":[1,2]}','0012','',' ']
for x in valid:
    for count in (1,2):
        b=tok.encode(wrap(make(x)*count))
        validate(b)
        assert run(b)==[{'path':x}]*count
s=wrap(make('X'))
bad=[s.replace('read','write'),s.replace('path','other'),s.replace('<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>X</arg_value:opensource>',''),s.replace('X','X</arg_value:opensource><arg_key:opensource>path</arg_key:opensource><arg_value:opensource>Y'),s[:-3]]
bad.extend(wrap(make('before'+tok.names[i]+'after')) for i in symbols)
rejected=0
for text in bad:
    b=tok.encode(text)
    try:validate(b)
    except ValueError:rejected+=1
assert rejected==len(bad)
print('strict read-only fixture schema',len(valid)*2,'valid blocks passed, malformed rejected',rejected,'of',len(bad))
