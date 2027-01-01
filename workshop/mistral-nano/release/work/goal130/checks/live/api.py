"""CPU handler regression test, with no server socket, Pi client or model."""
import ast, io, contextlib, json, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
T=Path(__file__).resolve().parents[4]/'src/tools/m5n'
sys.path.insert(0,str(T))
import nano
tok=nano.Tekken(nano.TOKENIZER)
s=tok.special
start,end=s['[THINK]'],s['[/THINK]']
fixtures=[tok.encode('A visible answer.'),[start]+tok.encode('pending'),
          [start]+tok.encode('ok')+[end]+tok.encode('yes')+[tok.eos],[tok.eos]]
base=subprocess.check_output(['git','-C',str(T),'show','0c34362f:tools/m5n/nano.py'],text=True)
def handler(code):
    mod=ast.parse(code)
    nodes=[f for f in mod.body if isinstance(f,ast.FunctionDef) and f.name in ('text_of','encode','message','answer_parts')]
    serve=next(f for f in mod.body if isinstance(f,ast.FunctionDef) and f.name=='serve')
    nodes+= [f for f in serve.body if isinstance(f,ast.ClassDef) and f.name=='Handler']
    assert len(nodes)==4+int('def answer_parts' in code)
    g=dict(vars(nano)); g.update(tok=tok,a=SimpleNamespace(swarm=True,metrics=True))
    g['engine']=SimpleNamespace(room=250880,archive=None)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'handler.py','exec'),g)
    def run(out,stream):
        def fake(ids,n):
            assert n==256
            return dict(ids=out,id=101,cached_tokens=0,decode_ms=110,prefill_ms=11,drafted=2,accepted=1,
                        sent_ns=1,done_ns=8800,chunk=32,lane=3,lanes=10)
        g['engine'].run=fake
        cls=g['Handler']
        h=cls.__new__(cls)
        data=json.dumps(dict(stream=stream,max_tokens=1,max_completion_tokens=256,messages=[
            dict(role='user',content='first'),dict(role='assistant',content='one'),dict(role='user',content='second')])).encode()
        h.headers={'Content-Length':len(data)}
        h.rfile=io.BytesIO(data);h.path='/v1/chat/completions'
        ret=[]
        h.send=lambda *args:ret.append(args)
        with contextlib.redirect_stdout(io.StringIO()) as logs:
            h.answer()
        assert len(ret)==1 and ret[0][0]==200
        metrics=json.loads(logs.getvalue().split(' ',1)[1])
        return ret,metrics
    return run
prior,current=handler(base),handler((T/'nano.py').read_text())
for ids in fixtures:
    for stream in (False,True):
        a,b=current(ids,stream)
        c,d=prior(ids,stream)
        assert a==c
        assert b['visible']==len(nano.answer_parts(tok,ids)[1])
        assert all(b[k]==d[k] for k in d if k!='visible')
        assert b['sent_ns']==1 and b['done_ns']==8800 and b['lanes']==10
print('PASS 8 in-memory JSON/SSE handler comparisons to 0c34362f, exact visible IDs and added pipe counters')
