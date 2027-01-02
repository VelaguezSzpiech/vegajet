import http.server, threading, tempfile, pathlib, os, subprocess, json
from pathlib import Path
seen=[]
class Handler(http.server.BaseHTTPRequestHandler):
 def do_POST(self):
    q=json.loads(self.rfile.read(int(self.headers['content-length'])))
    seen.append(q)
    self.send_response(200)
    self.send_header('Content-Type','text/event-stream')
    self.end_headers()
    self.wfile.write(b'data: {"id":"a","model":"mistral-5-nano","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"foo"},"finish_reason":null}]}\n\ndata: {"id":"a","model":"mistral-5-nano","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":15,"completion_tokens":1,"total_tokens":16}}\n\ndata: [DONE]\n\n')
with tempfile.TemporaryDirectory(dir='.') as tmp, http.server.HTTPServer(('127.0.0.1',0),Handler) as server:
 threading.Thread(target=server.serve_forever,daemon=True).start()
 home=Path(tmp).resolve()
 target=home/'.pi/nano-swarm'
 target.mkdir(parents=True)
 for name in ['models.json','settings.json']:
    (target/name).write_text((Path.home()/'.pi/nano-swarm'/name).read_text().replace('8137',str(server.server_port)))
 for text in ['first','next']:
    p=subprocess.run(['../../../pi-nano','--session',str(home/'a.jsonl')],input=text,env={**os.environ,'HOME':str(home)},capture_output=True,text=True,timeout=10)
    print(p.returncode,p.stdout[-120:],p.stderr[-280:])
 print([(m['role'],str(m['content'])[:150]) for m in seen[-1]['messages']])
 print(seen[0]["messages"][0]==seen[1]["messages"][0],seen[0]["messages"][0],seen[0].keys())
 assert len(seen)==2 and len(seen[-1]['messages'])==4
