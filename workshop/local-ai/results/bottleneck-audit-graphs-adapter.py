#!/usr/bin/env python3
"""Bounded graph/scheduler log probe; baseline harness unchanged, no profiler."""
import json
import runpy
import subprocess
import urllib.request

popen = subprocess.Popen
request = urllib.request.Request

def logged_popen(args, *pos, **kw):
    if isinstance(args, list) and args[:4] == ['sudo', '-n', 'docker', 'run']:
        args = args.copy()
        idx = args.index('--entrypoint')
        args[idx:idx] = ['-e', 'GGML_CUDA_GRAPH_DEBUG=1', '-e', 'GGML_SCHED_DEBUG=1']
        print('GRAPH_COMMAND', repr(args), flush=True)
    return popen(args, *pos, **kw)

def bounded_request(url, data=None, *pos, **kw):
    if data is not None and '/v1/chat/completions' in url:
        payload = json.loads(data)
        payload['max_tokens'] = 32
        data = json.dumps(payload).encode()
    return request(url, data, *pos, **kw)

subprocess.Popen = logged_popen
urllib.request.Request = bounded_request
runpy.run_path('/tmp/mi50-flash-test.py', run_name='__main__')
