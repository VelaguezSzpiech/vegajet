"""Exercise Pi's tool dispatch and worker sessions using a local deterministic SSE fixture."""
import http.server, threading, tempfile, os, json, subprocess
from pathlib import Path
src=Path('../../..').resolve()
calls=[]
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"context_length":250880}]}')
    def do_POST(self):
        q=json.loads(self.rfile.read(int(self.headers['content-length'])))
        msgs=q['messages']
        finish='stop'
        if q['model']=='parent':
            assert any(t['function']['name']=='nano_swarm' for t in q['tools'])
            if msgs[-1]['role']=='tool':
                assert 'reply' in str(msgs[-1]), str(msgs[-1])[:500]
                delta={'content':'complete'}
            else:
                finish='tool_calls'
                tasks=[dict(lane=i,prompt='Topic '+str(i)) for i in [1,10]]
                delta={'tool_calls':[dict(index=0,id='testid',type='function',function=dict(name='nano_swarm',arguments=json.dumps(dict(tasks=tasks))))]}
        else:
            calls.append(msgs)
            delta={'content':'reply'}
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.end_headers()
        for d,f in [({'role':'assistant',**delta},None),({},finish)]:
            data=dict(id='chatcmpl-fixture',object='chat.completion.chunk',model=q['model'],choices=[dict(index=0,delta=d,finish_reason=f)])
            self.wfile.write(b'data: '+json.dumps(data).encode()+b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')
with tempfile.TemporaryDirectory(dir='.') as tmp, http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
    threading.Thread(target=server.serve_forever,daemon=True).start()
    home=Path(tmp).resolve()
    port=str(server.server_port)
    workers=home/'.pi/nano-long'
    workers.mkdir(parents=True)
    for name in ['models.json','settings.json']:
        s=(Path.home()/'.pi/nano-long'/name).read_text().replace('8137',port)
        (workers/name).write_text(s)
        (home/name).write_text(s.replace('mistral-5-nano','parent'))
    exe=home/'pi-nano'
    exe.write_text((src/exe.name).read_text().replace('8137',port))
    exe.chmod(0o700)
    ext=home/'nano-swarm.ts'
    ext.write_text((src/ext.name).read_text().replace(str(src),str(home)))
    for turn in [1,2]:
        p=subprocess.run(['pi','-p','--no-context-files','--no-mcp','--no-extensions','--no-builtin-tools','--no-skills','-e',str(ext),'--session',str(home/'root.jsonl'),'--model','nano-local/parent','test'],env={**os.environ,'HOME':str(home),'PI_CODING_AGENT_DIR':str(home)},capture_output=True,text=True,timeout=25)
        print(p.returncode,p.stdout[-150:],p.stderr[-400:])
        assert 'complete' in p.stdout
    print([(len(m),[str(x.get("content"))[:55] for x in m]) for m in calls], list(workers.rglob("*.jsonl")))
    assert sorted(map(len,calls))==[2,2,4,4]
    for ms in calls:
        assert ms[1]==ms[-1]
    print('Pi extension dispatch and isolated follow-ups PASS')
