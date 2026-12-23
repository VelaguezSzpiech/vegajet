#!/usr/bin/env python3
"""Live universal serve smoke test. This program launches a GPU workload."""
import argparse
import glob
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

SYSFS = '/sys/bus/pci/devices'


def discover_cards():
    """AMD GPUs with a RAS directory (MI50-class), from VJ_CARDS (comma list) or sysfs; never hardcoded."""
    env = os.environ.get('VJ_CARDS')
    if env:
        return tuple(c for c in env.split(',') if c)
    found = []
    for dev in sorted(glob.glob(os.path.join(SYSFS, '*'))):
        try:
            with open(os.path.join(dev, 'vendor')) as f:
                vendor = f.read().strip()
            with open(os.path.join(dev, 'class')) as f:
                cls = f.read().strip()
        except OSError:
            continue
        if vendor == '0x1002' and cls.startswith('0x0380') and os.path.isdir(os.path.join(dev, 'ras')):
            found.append(os.path.basename(dev))
    return tuple(found)


CARDS = discover_cards()

def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)) if len(a) != len(b) else None)

def parse_ras(text):
    result = {}
    for line in text.splitlines():
        parts = line.split(':', 1)
        if len(parts) == 2 and parts[0].strip().lower() in ('ue', 'ce', 'de'):
            try: result[parts[0].strip().lower()] = int(parts[1].strip())
            except ValueError: pass
    return result

def read_text(path):
    try:
        with open(path, encoding='utf-8') as f: return f.read()
    except OSError: return None

def snapshot(root=SYSFS):
    out = {}
    for card in CARDS:
        base = os.path.join(root, card)
        item = {'hbm_c': None, 'power_w': None, 'ras': {}}
        for field, filename, scale in (('hbm_c', 'temp3_input', 1000), ('power_w', 'power1_average', 1000000)):
            for path in sorted(glob.glob(os.path.join(base, 'hwmon', 'hwmon*', filename))):
                value = read_text(path)
                try:
                    item[field] = int(value.strip()) / scale
                    break
                except (ValueError, AttributeError): pass
        for path in sorted(glob.glob(os.path.join(base, 'ras', '*_err_count'))):
            text = read_text(path)
            if text is not None:
                counts = parse_ras(text)
                if counts: item['ras'][os.path.basename(path)] = counts
        out[card] = item
    return out

def ras_delta(before, after):
    result = {}
    for card in CARDS:
        result[card] = {}
        for name in sorted(set(before[card]['ras']) | set(after[card]['ras'])):
            a = before[card]['ras'].get(name, {}); b = after[card]['ras'].get(name, {})
            result[card][name] = {k: b[k] - a[k] if k in a and k in b else None for k in sorted(set(a) | set(b))}
    return result

def get_models(port, timeout):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('GET', '/v1/models', headers={'Connection': 'close'})
        response = conn.getresponse()
        if response.status != 200: raise ValueError('models HTTP %s' % response.status)
        value = json.loads(response.read())
        if value.get('object') != 'list' or not value.get('data') or not value['data'][0].get('id'):
            raise ValueError('invalid models response')
        return value
    finally: conn.close()

def stream_request(port, path, model, prompt, timeout):
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'stream': True, 'max_tokens': 64, 'temperature': 0}
    if path == '/v1/chat/completions': payload['stream_options'] = {'include_usage': True}
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    start = time.monotonic(); first = None; end = None; text = []; tokens = None; pieces = 0; done = False
    try:
        conn.request('POST', path, body=json.dumps(payload), headers={'Content-Type': 'application/json', 'Connection': 'close'})
        response = conn.getresponse()
        if response.status != 200: raise ValueError('%s HTTP %s: %s' % (path, response.status, response.read().decode(errors='replace')))
        if not response.getheader('Content-Type', '').lower().startswith('text/event-stream'): raise ValueError('not an SSE response')
        event = None; data = []
        while True:
            raw = response.readline()
            if not raw:
                if data or event: raise ValueError('unterminated SSE event')
                break
            line = raw.decode('utf-8').rstrip('\r\n')
            if line:
                if line.startswith(':'): continue
                key, _, val = line.partition(':'); val = val.removeprefix(' ')
                if key == 'event': event = val
                elif key == 'data': data.append(val)
                continue
            if not data and not event: continue
            if done: raise ValueError('event after stream terminator')
            value = '\n'.join(data); data = []; name = event; event = None
            if value == '[DONE]':
                if path != '/v1/chat/completions': raise ValueError('unexpected DONE')
                done = True; end = time.monotonic(); continue
            obj = json.loads(value)
            if 'error' in obj or name == 'error' or obj.get('type') == 'error': raise ValueError('stream error: %s' % obj)
            if path == '/v1/messages':
                if name != obj.get('type'): raise ValueError('Anthropic event type mismatch')
                if name == 'message_stop': done = True; end = time.monotonic()
                content = obj.get('delta', {}).get('text', '')
                usage = obj.get('usage', {}).get('output_tokens')
            else:
                if obj.get('object') != 'chat.completion.chunk': raise ValueError('invalid chat chunk')
                choices = obj.get('choices', [])
                content = choices[0].get('delta', {}).get('content', '') if choices else ''
                usage = (obj.get('usage') or {}).get('completion_tokens')
            if usage is not None: tokens = int(usage)
            if content:
                now = time.monotonic()
                if first is None: first = now
                pieces += 1; text.append(content)
        if not done: raise ValueError('missing stream terminator')
        if first is None: raise ValueError('stream contained no text')
        # Usage is authoritative; chunk count is only an explicitly labeled fallback.
        source = 'usage' if tokens is not None else 'text_chunks_estimate'
        if tokens is None: tokens = pieces
        elapsed = end - first
        return {'text': ''.join(text), 'ttft_ms': (first - start) * 1000, 'tokens': tokens, 'token_source': source, 'tok_s': tokens / elapsed if elapsed > 0 else None}
    finally: conn.close()

def stop_server(proc):
    if proc is None or proc.poll() is not None: return
    try: proc.send_signal(signal.SIGINT)
    except ProcessLookupError: return
    try: proc.wait(timeout=3); return
    except subprocess.TimeoutExpired: pass
    try: proc.terminate()
    except ProcessLookupError: return
    try: proc.wait(timeout=3); return
    except subprocess.TimeoutExpired: pass
    try: proc.kill()
    except ProcessLookupError: return
    proc.wait()

class Monitor:
    def __init__(self, root=SYSFS):
        self.root = root; self.stop = threading.Event(); self.hot = threading.Event(); self.proc = None
        self.before = snapshot(root); self.after = None
        self.peak = {card: {'hbm_c': None, 'power_w': None} for card in CARDS}
        self.warnings = set(); self.thread = threading.Thread(target=self.run, daemon=True)
    def sample(self):
        snap = snapshot(self.root)
        for card, item in snap.items():
            for key in ('hbm_c', 'power_w'):
                v = item[key]; old = self.peak[card][key]
                if v is not None and (old is None or v > old): self.peak[card][key] = v
            temp = item['hbm_c']
            if temp is not None and temp >= 75 and card not in self.warnings:
                self.warnings.add(card); print('WARNING: %s HBM %.1f C' % (card, temp), file=sys.stderr, flush=True)
            if temp is not None and temp >= 80:
                self.hot.set()
                if self.proc is not None: stop_server(self.proc)
        return snap
    def run(self):
        while not self.stop.is_set():
            self.sample()
            if self.hot.is_set(): break
            self.stop.wait(0.1)
    def finish(self):
        self.stop.set(); self.thread.join(); self.after = self.sample()

def scorecard(report):
    def fmt(v): return 'n/a' if v is None else str(round(v, 2)) if isinstance(v, float) else str(v)
    rows = [('attach s', report.get('attach_s')), ('chat TTFT ms', report.get('chat', {}).get('ttft_ms')), ('messages TTFT ms', report.get('messages', {}).get('ttft_ms')), ('chat tok/s', report.get('chat', {}).get('tok_s')), ('messages tok/s', report.get('messages', {}).get('tok_s')), ('first_diff (chat/messages)', report.get('first_diff'))]
    for card in CARDS:
        p = report['telemetry']['peak'][card]
        rows += [(card + ' peak HBM C', p['hbm_c']), (card + ' peak W', p['power_w']), (card + ' UE/DE delta', json.dumps(report['telemetry']['ras_delta'][card], sort_keys=True))]
    print('| Metric | Value |\n|---|---|')
    for key, value in rows: print('| %s | %s |' % (key, fmt(value)))

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='GGUF model path')
    parser.add_argument('--bin', default=os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'build', 'gpu-gfx906', 'vegajet'))
    parser.add_argument('--report', required=True)
    parser.add_argument('--golden', help='JSON containing prompt and generated_text')
    parser.add_argument('--prompt', default='Count to six.')
    parser.add_argument('--tp', type=int, default=3, help='tensor-parallel ranks (this is the TP=3 smoke)')
    parser.add_argument('--strict-golden', action='store_true',
                        help='fail on any difference from --golden (only for a golden captured with the chat template)')
    parser.add_argument('--attach-timeout', type=float, default=300)
    parser.add_argument('--request-timeout', type=float, default=300)
    args = parser.parse_args(argv)
    if args.attach_timeout <= 0 or args.request_timeout <= 0: parser.error('timeouts must be positive')
    report = {'ok': False}; monitor = Monitor(); proc = None
    try:
        golden = None
        if args.golden:
            with open(args.golden, encoding='utf-8') as f: golden = json.load(f)
            if not isinstance(golden.get('prompt'), str) or not isinstance(golden.get('generated_text'), str): raise ValueError('golden requires prompt and generated_text strings')
        prompt = golden['prompt'] if golden else args.prompt
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
        env = os.environ.copy(); env['VJ_ALLOW_GPU'] = '1'
        monitor.sample()
        if monitor.hot.is_set(): raise RuntimeError('HBM temperature safety limit exceeded before launch')
        start = time.monotonic()
        proc = subprocess.Popen([args.bin, 'serve', '--universal', args.model, '--tp', str(args.tp), '--port', str(port)], env=env, stdout=sys.stderr, stderr=sys.stderr)
        monitor.proc = proc; monitor.thread.start()
        while True:
            if monitor.hot.is_set(): raise RuntimeError('HBM temperature safety limit exceeded')
            if proc.poll() is not None: raise RuntimeError('server exited with status %s' % proc.returncode)
            remaining = args.attach_timeout - (time.monotonic() - start)
            if remaining <= 0: raise TimeoutError('server attach timeout')
            try:
                models = get_models(port, min(1, remaining)); break
            except (OSError, ValueError, http.client.HTTPException): time.sleep(min(0.1, remaining))
        report['attach_s'] = time.monotonic() - start; report['models'] = models
        model = models['data'][0]['id']
        for label, path in (('chat', '/v1/chat/completions'), ('messages', '/v1/messages')):
            if monitor.hot.is_set(): raise RuntimeError('HBM temperature safety limit exceeded')
            report[label] = stream_request(port, path, model, prompt, args.request_timeout)
        if golden:
            report['first_diff'] = {k: first_diff(report[k]['text'], golden['generated_text']) for k in ('chat', 'messages')}
            # The goldens are raw completions (llama.cpp, no chat template) while the server applies the model's chat
            # template, so the texts differ by construction; greedy parity is gated on the raw `run --universal` path
            # (tools/greedy_parity.py). Only --strict-golden (a golden captured through the same chat template) fails here.
            if args.strict_golden and any(v is not None for v in report['first_diff'].values()):
                raise ValueError('golden output mismatch')
        if monitor.hot.is_set(): raise RuntimeError('HBM temperature safety limit exceeded')
        report['ok'] = True
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = str(exc) or type(exc).__name__
    finally:
        stop_server(proc)
        if monitor.thread.ident is not None: monitor.finish()
        else: monitor.after = monitor.sample()
        if monitor.hot.is_set(): report['ok'] = False; report['error'] = 'HBM temperature safety limit exceeded'
        report['telemetry'] = {'before': monitor.before, 'after': monitor.after, 'peak': monitor.peak, 'ras_delta': ras_delta(monitor.before, monitor.after), 'warnings': sorted(monitor.warnings), 'thermal_abort': monitor.hot.is_set()}
        scorecard(report)
        with open(args.report, 'w', encoding='utf-8') as f: json.dump(report, f, indent=2); f.write('\n')
    return 0 if report['ok'] else 1

if __name__ == '__main__': sys.exit(main())
