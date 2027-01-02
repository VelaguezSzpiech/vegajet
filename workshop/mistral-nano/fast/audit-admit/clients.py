import itertools,json,queue,sys,threading,types,concurrent.futures as cf
sys.path.insert(0,'../integration/tools/m5n')
import nano
class Pipe:
 def __init__(self):self.sent=queue.Queue();self.recv=queue.Queue();self.fail=False
 def write(self,line):
  if self.fail:raise BrokenPipeError()
  self.sent.put(json.loads(line))
 def flush(self):pass
 def __iter__(self):return iter(self.recv.get,None)
 def reject(self,n):self.recv.put('VJ_M5N_ERROR '+json.dumps({'id':n,'error':'refused'}))
 def ok(self,n):self.recv.put('VJ_M5N_RESULT '+json.dumps({'id':n,'ids':[0]}))
e=nano.Engine.__new__(nano.Engine);p=Pipe(); e.p=types.SimpleNamespace(stdin=p,stdout=p)
e.active={};e.wait={};e.count=itertools.count(1);e.fast=e.alive=e.wire=True;e.tail_ok=e.send_tail=False;e.wire_tokens=[];e.wire_id=0;e.pipe=threading.Lock();e.lock=threading.Lock()
r=threading.Thread(target=e.read,daemon=True);r.start()
with cf.ThreadPoolExecutor(5) as pool:
 for size,n in [(1048575,2),(262143,4)]:
  fs=[pool.submit(e.run,[i]*size,1) for i in range(n)]
  ids=[p.sent.get(timeout=3)['id'] for _ in range(n)];before=dict(e.active)
  assert len(before)==n and isinstance(pool.submit(e.run,[2],1).exception(2),RuntimeError) and e.active==before
  p.reject(ids[-1]);[p.ok(i) for i in ids[:-1]]
  assert sum(isinstance(f.exception(2),RuntimeError) for f in fs)==1 and not e.active and not e.wait
 print('simultaneous 2x1M, 4x262144, busy, reordered success/rejection cleanup PASS')
 p.fail=True
 prompt=[23]*9000
 assert isinstance(pool.submit(e.run,prompt,1).exception(2),RuntimeError) and not e.active and not e.wait
 p.fail=False;f=pool.submit(e.run,prompt,1);req=p.sent.get(timeout=2);print('after failed full write, retry references unsent base',req.get('base'),'sent ids',len(req['ids']));p.reject(req['id']);assert f.exception(2)
 f=pool.submit(e.run,[1],1);p.sent.get(timeout=2);p.recv.put(None);r.join(1);assert f.exception(2) and not e.active and not e.wait and not e.alive
 print('EOF cleanup PASS')
