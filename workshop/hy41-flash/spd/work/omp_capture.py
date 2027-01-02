"""Capture the first genuine headless OMP HTTP request locally; no inference, no remote providers."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,os,subprocess,threading
from pathlib import Path
b=Path(os.environ['DEV_BULK'])/'builds/hy41/s1227b/spd/omp'; h=b/'home'; cfg=h/'agent';cfg.mkdir(exist_ok=True)
url='http://127.0.0.1:8100/v1'
(cfg/'models.yml').write_text('''providers:
  sprint:
    baseUrl: http://127.0.0.1:8100/v1
    api: openai-completions
    apiKey: local-test-only
    models:
      - id: hy4.1-flash
        name: Hy4.1 Flash
        reasoning: false
        input: [text]
        contextWindow: 32768
        maxTokens: 1024
        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
''')
task='Use your tools to list this folder, read the server file, and report the default port, the context limit option and one function that handles a chat request, with line numbers. Change nothing.'
env=dict(HOME=str(h),PI_CODING_AGENT_DIR=str(cfg),TMPDIR=str(b/'tmp'),XDG_CONFIG_HOME=str(h/'.config'),PATH='$HOME/.bun/bin:/usr/bin:/bin',TERM='dumb',NO_PROXY='localhost,127.0.0.1',HTTPS_PROXY='http://127.0.0.1:1',HTTP_PROXY='http://127.0.0.1:1',PI_SKIP_VERSION_CHECK='1')
cmd=['$HOME/.bun/bin/omp','--model=sprint/hy4.1-flash','--tools=read','--no-context-files','--no-session','--no-extensions','--no-lsp','--no-skills','--no-rules','--no-title','--mode=json','-p',task]
cmd[cmd.index('-p')+1:]=['@hy41_layout.hpp','@hy41_far_step.hpp','@hy41_step.hpp','@hy41_far.hpp','@hy41_prefill_split.hpp','Read the attached Hy4.1 engine interfaces for context. '+task]
class Capture(BaseHTTPRequestHandler):
 def do_GET(self): self.send_error(404)
 def do_POST(self):
  body=json.loads(self.rfile.read(int(self.headers['content-length'])))
  print('captured',self.path,list(body),body.get('model'),len(str(body)),flush=True)
  if self.path=='/v1/chat/completions' and body.get('model')=='hy4.1-flash':
   (b/'task24.json').write_text(json.dumps(body,ensure_ascii=False))
  self.send_error(400,'offline capture complete')
if __name__=='__main__':
 with ThreadingHTTPServer(('127.0.0.1',8100),Capture) as server:
  threading.Thread(target=server.serve_forever,daemon=True).start()
  with (b/'capture.log').open('w') as f: subprocess.run(cmd,env=env,cwd=b/'task',timeout=18,stdout=f,stderr=f)
  server.shutdown()
