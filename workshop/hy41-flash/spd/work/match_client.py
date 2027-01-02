"""Run the shipped cert.py unchanged; save exactly the outgoing request bodies."""
import json,sys,runpy,urllib.request
from pathlib import Path
live=Path(sys.argv[1]); dest=Path(sys.argv[2]); port=sys.argv[3]; sizes=sys.argv[4:]
sys.path.insert(0,str(live));sys.argv=[str(live/'cert.py'),port]+[x for size in sizes for x in ('needle',size)]
original=urllib.request.urlopen
with dest.open('xb') as f:
 def capture(req,*args,**kwargs):
  if isinstance(req,urllib.request.Request) and req.data:
   assert req.full_url=='http://127.0.0.1:'+port+'/v1/chat/completions'
   f.write(req.data+b'\n');f.flush()
  return original(req,*args,**kwargs)
 urllib.request.urlopen=capture
 runpy.run_path(sys.argv[0],run_name='__main__')
