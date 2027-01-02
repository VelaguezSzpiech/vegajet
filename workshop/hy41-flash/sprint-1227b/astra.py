#!/usr/bin/env python3
"""astra.py LANE [MESSAGE]: one turn of the persistent Astra session LANE (A-D); ends at agent_settled or the lane's deadline."""
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path
S = Path(__file__).resolve().parent; L = sys.argv[1]; T0 = 1798380356
d = S / f'{L}.deadline'
end = float(d.read_text()) if d.exists() else T0 + (232 if L == 'D' else 205) * 60
if time.time() >= end: sys.exit('past deadline')
msg = sys.argv[2] if len(sys.argv) > 2 else (S / f'{L}.md').read_text()
cmd = ['pi', '-p', '--mode', 'json', '--session-dir', str(S / 'sessions'), '--session-id', f'hy41-s1227b-{L}',
       '--model', 'openai-codex-2/gpt-6.3-astra', '--thinking', 'medium', msg]
p = subprocess.Popen(cmd, cwd=f'/srv/dev/projects/hy41-flash/sp{L.lower()}/src', env=dict(os.environ, PI_CODEX_FAST='1'),
                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, text=True, errors='replace')
(S / f'{L}.pid').write_text(str(p.pid))
def kill():
    for s in (signal.SIGINT, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: return
        time.sleep(5)
timer = threading.Timer(end - time.time(), kill); timer.daemon = True; timer.start()
signal.signal(signal.SIGTERM, lambda *_: (kill(), sys.exit(1)))
log = open(S / f'{L}.log', 'a'); final = ''
def note(s): log.write(time.strftime('%H:%M:%SZ ', time.gmtime()) + s.replace('\n', ' ')[:400] + '\n'); log.flush()
note('START turn')
for line in p.stdout:
    try: e = json.loads(line)
    except ValueError: note('RAW ' + line); continue
    t = e.get('type', '')
    if t == 'tool_execution_start': note(f"TOOL {e.get('toolName')} {json.dumps(e.get('args'))[:200]}")
    elif t == 'message_end' and e.get('message', {}).get('role') == 'assistant':
        m = e['message']; x = ''.join(c.get('text', '') for c in m.get('content', []) if c.get('type') == 'text')
        if x: final = x; note('SAY ' + x)
        if m.get('errorMessage'): note('ERROR ' + m['errorMessage'])
    elif t == 'agent_settled': break
note('END turn'); (S / f'{L}.final.md').write_text(final); timer.cancel(); kill(); print(final[-3000:])
