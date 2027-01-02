import sys,threading,itertools,types
sys.path.insert(0,'../integration/tools/m5n')
import nano
e=nano.Engine.__new__(nano.Engine)
e.active={}; e.wait={}; e.count=itertools.count(1); e.fast=e.alive=e.wire=True
e.tail_ok=e.send_tail=False; e.wire_tokens=[]; e.wire_id=0
e.pipe=threading.Lock(); e.lock=threading.Lock()
class Pipe:
    def write(self,line):
        print(line,end='')
        n=next(iter(e.wait));e.wait.pop(n)[0].set();e.active.pop(n)
    def flush(self):pass
e.p=types.SimpleNamespace(stdin=Pipe()); tok=nano.Tekken(nano.TOKENIZER)
for i in [262144,11,11]:
    a=nano.encode(tok,[{'role':'user','content':'word '*9000},{'role':'assistant','content':'','token_ids':[i]},{'role':'user','content':'next'}],'low')
    e.run(a,1)
e.wire_tokens=[];e.run(a,1)
