#!/usr/bin/env python3
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

root = Path(__file__).parent
output = Path('$HOME/local-ai/run/castagna-qwen27b-59afbb')

def request(path, payload=None, timeout=5):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request('http://127.0.0.1:8092' + path, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)

if __name__ == '__main__':
    started = time.monotonic()
    with (output / 'server.log').open('w') as log:
        server = subprocess.Popen([str(root / 'start.sh')], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = started + 140
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'Server exited {server.returncode}; inspect server.log')
                try:
                    health = request('/health')
                    if health.get('status') == 'ok':
                        break
                except (OSError, urllib.error.HTTPError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError('Startup exceeded 140 seconds')
                time.sleep(1)
            rows = []
            for turn in range(2):
                prompt = ('Implement a Python function stable_unique(items) that preserves order and handles unhashable values. '
                          'Explain its equality semantics and complexity, and show executable assertions covering duplicates, lists and empty input. '
                          'Return concise Python code and a brief explanation.')
                before = time.monotonic()
                result = request('/v1/chat/completions', {'model': 'castagna-qwen38-27b', 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': 256, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}, timeout=max(1, min(100, 175-(before-started))))
                row = {'turn': turn + 1, 'wall_s': time.monotonic()-before, 'response': result}
                rows.append(row)
                (output / 'smoke-results.json').write_text(json.dumps(rows, indent=2))
                message = result['choices'][0]['message']
                assert message.get('content') and 'stable_unique' in message['content'], message
                print(json.dumps({'turn': turn+1, 'wall_s': row['wall_s'], 'usage': result.get('usage'), 'timings': result.get('timings')}), flush=True)
            print('QWEN_REAL_API_SMOKE_PASS', flush=True)
        finally:
            # Only this launcher's unique container; never touch peer services.
            subprocess.run(['sudo', '-n', 'docker', 'stop', '-t', '5', 'castagna-qwen27b-59afbb'], check=False, timeout=15)
            server.wait(timeout=20)
