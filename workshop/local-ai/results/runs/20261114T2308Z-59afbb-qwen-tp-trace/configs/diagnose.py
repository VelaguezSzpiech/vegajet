#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from smoke import request

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: diagnose.py OUTPUT_DIRECTORY')
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    prompts = [
        'Write a Python function that merges two sorted lists into one sorted list.',
        'Write a C function that reverses a singly linked list, with comments.',
        'Write a JavaScript function that debounces another function.',
    ]
    started = time.monotonic()
    results = []
    with (output / 'server.log').open('w') as log:
        server = subprocess.Popen([str(Path(__file__).with_name('start.sh'))], stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'server exited {server.returncode}')
                try:
                    if request('/health').get('status') == 'ok':
                        break
                except (OSError, HTTPError):
                    pass
                if time.monotonic() - started > 110:
                    raise TimeoutError('startup exceeded110s')
                time.sleep(1)
            for index, prompt in enumerate(prompts):
                remaining = 172 - (time.monotonic() - started)
                if remaining < 8:
                    raise TimeoutError('diagnostic total-time budget exhausted')
                before = time.monotonic()
                response = request('/v1/chat/completions', {
                    'messages': [{'role': 'user', 'content': prompt}],
                    'max_tokens': 128, 'temperature': 0, 'cache_prompt': False,
                    'chat_template_kwargs': {'enable_thinking': False},
                }, timeout=min(65, remaining))
                row = {'index': index, 'prompt': prompt, 'wall_s': time.monotonic()-before, 'response': response}
                results.append(row)
                (output / 'responses.json').write_text(json.dumps({'profile': {k: os.environ.get(k) for k in ('QWEN_SPLIT', 'QWEN_DEVICES', 'QWEN_TRACE')}, 'rows': results}, indent=2))
                assert response['choices'][0]['message'].get('content'), response
                print(json.dumps({'index': index, 'wall_s': row['wall_s'], 'timings': response.get('timings')}), flush=True)
            print('QWEN_DIAGNOSTIC_REQUESTS_PASS', flush=True)
        finally:
            subprocess.run(['sudo', '-n', 'docker', 'stop', '-t', '5', 'castagna-qwen27b-59afbb'], check=False, timeout=15)
            server.wait(timeout=20)
