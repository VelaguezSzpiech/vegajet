"""Small fixed diagnostic suite. Never execute arbitrary generated code or call external tools."""
import ast,operator,random,json,time,sys,urllib.request,re,hashlib
from pathlib import Path
ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
def expr(text,x):
    def visit(a):
        if isinstance(a,ast.Name) and a.id=='x':return x
        if isinstance(a,ast.Constant) and type(a.value) is int and abs(a.value)<100000:return a.value
        if isinstance(a,ast.UnaryOp) and isinstance(a.op,ast.USub):return -visit(a.operand)
        if isinstance(a,ast.BinOp) and type(a.op) in ops:
            y=ops[type(a.op)](visit(a.left),visit(a.right))
            if abs(y)<10**12:return y
        raise ValueError('unsupported expression')
    if len(text)>200:raise ValueError('length')
    return visit(ast.parse(text,mode='eval').body)
def tasks():
    fixes=[
    ('pages for x bytes at 64 bytes per page, including a partial last page','x//64','(x+63)//64'),
    ('zero-based index of the last byte for x bytes, or -1 if empty','x','x-1'),
    ('bytes of padding up to the next 16-byte boundary, zero when aligned','16-x%16','(-x)%16'),
    ('sum of all integers from zero through x inclusive','x*(x-1)//2','x*(x+1)//2'),
    ('1-based row of 0-based record x, with seven records per row','(x-1)//7','x//7+1'),
    ('offset in 4096-byte page of a zero-based record x that is 16 bytes long','x%4096','(x*16)%4096'),
    ('tenths of a second elapsed, rounded down, given x milliseconds','x//10','x//100'),
    ('whole seconds remaining after stripping complete minutes from x seconds','x//60','x%60'),
    ('nearest whole number of dozens from x items, halves round up','x//12','(x+6)//12'),
    ('total price in cents for x units at 35 cents each, every fifth unit free','35*x','35*(x-x//5)'),
    ('number of odd integers in [0,x) for nonnegative x','(x+1)//2','x//2'),
    ('number of unordered distinct pairs among x elements','x*x//2','x*(x-1)//2')]
    rule=' Use only x, integer literals, parentheses, +, -, *, // and %. x is a nonnegative integer. No prose or markdown.'
    for i,(desc,bug,answer) in enumerate(fixes):
        yield 'fix',i,'Correct this Python return expression for '+desc+'. Current expression: '+bug+'. Output only the new expression.'+rule,answer
    for i,(scale,bias) in enumerate([(3,7),(9,2),(5,0),(2,19),(11,4),(60,30),(4,8),(100,12),(7,6),(15,31),(6,2),(13,1)]):
        yield 'codec',i,f'Two files must agree. send.py returns x+1 and recv.py returns x-1. New wire contract: multiply x by {scale} then add {bias}. Receiver must recover the original value for valid wire codes. Output a JSON object mapping both exact filenames to corrected Python return expression strings, x is the argument of each function.'+rule,(scale,bias)
    for i in range(12):
        args={'city':['Lima','Oslo','Paris','Köln','Tokyo','Zürich'][i%6],'days':i%5+1,'ref':f'{i:04d}'}
        yield 'tool',i,'Call weather exactly once with city %s, days %s and literal reference string "%s" as ref. Do not invent a forecast.'%tuple(args.values()),args
    rng=random.Random(5419)
    for i in range(12):
        a,b,c,d=rng.sample(range(11,63),4)
        yield 'reason',i,f'There are {a} full boxes of {b} pieces plus {c} loose pieces. Keep exactly {d} pieces in reserve. Ship all others in crates of 17. How many crates are needed including the last partial one? Respond only with an integer.',str((a*b+c-d+16)//17)
    for i in range(12):
        codes=[f'K{rng.randrange(100000,999999)}' for _ in range(3)]
        rows=[f'Row {j}: lot {rng.randrange(1000,9999)} reference A{rng.randrange(100000)}.' for j in range(150)]
        for j,k in zip([7,70,143],range(3)): rows[j]=f'Row {j}: verified depot {k} reference {codes[k]}.'
        yield 'ledger',i,'\n'.join(rows)+'\nReturn a JSON array containing only the three verified depot reference strings in depot order 2,0,1. No markdown.',[codes[2],codes[0],codes[1]]
def score(k,ref,msg):
    s=(msg.get('content') or '').strip()
    if k=='tool':
        c=msg.get('tool_calls',[])
        if len(c)!=1:return False
        f=c[0]['function']
        args=json.loads(f['arguments'])
        return f['name']=='weather' and args==ref and type(args['days']) is int
    if k=='ledger':return json.loads(s)==ref
    if k=='reason':return s==ref
    xs=[*range(40),59,60,63,64,65,99,100,255,256,257,4095,4096,4097,6229]
    if k=='fix':return all(expr(s,x)==expr(ref,x) for x in xs)
    obj=json.loads(s)
    a,b=ref
    return set(obj)=={'send.py','recv.py'} and all(expr(obj['send.py'],x)==x*a+b and expr(obj['recv.py'],x*a+b)==x for x in xs)
tool={'type':'function','function':{'name':'weather','description':'Get a local forecast','parameters':{'type':'object','properties':{'city':{'type':'string'},'days':{'type':'integer'},'ref':{'type':'string'}},'required':['city','days','ref'],'additionalProperties':False}}}
def run(port):
    suite=list(tasks())
    assert len(suite)==60
    random.Random(39).shuffle(suite)
    for j,(k,i,prompt,ref) in enumerate(suite):
        for mode in (('high','no_think') if j%2==0 else ('no_think','high')):
            q=dict(messages=[dict(role='user',content=prompt)],max_tokens=512,reasoning_effort=mode,drafts=True,prefix_cache='off')
            if k=='tool':q['tools']=[tool]
            req=urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions'%port,json.dumps(q).encode(),{'Content-Type':'application/json'})
            t=time.monotonic()
            with urllib.request.urlopen(req,timeout=300) as f:d=json.load(f)
            c=d['choices'][0]
            m=c['message']
            try:ok=c['finish_reason']!='length' and score(k,ref,m)
            except (SyntaxError,ValueError,TypeError,KeyError,AttributeError,ArithmeticError):ok=False
            print(json.dumps(dict(task=k,i=i,mode=mode,ok=ok,sec=time.monotonic()-t,finish=c['finish_reason'],prompt=d['usage']['prompt_tokens'],generated=d['usage']['completion_tokens'],answer=m.get('content'),calls=m.get('tool_calls'))),flush=True)
if __name__=='__main__':
    suite=list(tasks())
    for k,i,p,ref in suite:
        ans={'fix':ref,'reason':ref,'ledger':json.dumps(ref),'tool':''}
        if k=='codec': ans[k]=json.dumps({'send.py':f'x*{ref[0]}+{ref[1]}','recv.py':f'(x-{ref[1]})//{ref[0]}'})
        assert score(k,ref,dict(content=ans[k],tool_calls=[dict(function=dict(name='weather',arguments=json.dumps(ref)))]))
    print(len(suite),'positive controls passed',hashlib.sha256(json.dumps(suite).encode()).hexdigest())
