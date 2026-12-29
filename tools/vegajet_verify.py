#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
r"""Offline result example:
{"token_matches":630,"token_total":640,"mean_kl":0.001,
 "needle_hits":3,"needle_total":3,"tool_call_json":"{\"value\":42}"}

Live mode needs --metrics with the first three fields for a full PASS: the
chat API alone has no reference token IDs or full reference distributions.
Use --smoke-only for a separate, explicitly scoped live connectivity gate.
"""
import argparse
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import urllib.parse
import urllib.request


def invalid_number(value):
    raise ValueError(f'not a JSON number: {value}')


def decode(text):
    return json.loads(text, parse_constant=invalid_number)


def read_metrics(path):
    data = decode(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('expected a JSON results object')
    return data


def tool_arguments(value):
    if isinstance(value, str):
        try:
            value = decode(value)
        except ValueError:
            return None
    if isinstance(value, dict) and ('function' in value or value.get('type') == 'function'):
        function = value.get('function')
        if not isinstance(function, dict) or not isinstance(function.get('name'), str) or not function['name'].strip():
            return None
        value = function.get('arguments')
        if isinstance(value, str):
            try:
                value = decode(value)
            except ValueError:
                return None
    return value if isinstance(value, dict) else None


def verify(data, smoke_only=False):
    checks = {}
    if not smoke_only:
        hits = data.get('token_matches')
        total = data.get('token_total', 640)
        kl = data.get('mean_kl')
        checks['token_parity'] = (type(hits) is int and type(total) is int and
                                  640 <= total and 0 <= hits <= total and hits * 640 >= total * 630)
        checks['mean_kl'] = type(kl) in (float, int) and 0 <= kl < 0.002 and math.isfinite(kl)
    needles = data.get('needle_hits')
    checks['needle_recall'] = (type(needles) is int and needles == 3 and
                               data.get('needle_total', 3) == 3)
    checks['tool_call_json'] = tool_arguments(data.get('tool_call_json')) is not None
    if 'short' in data:
        checks['short'] = data['short'] is True
    return checks


def live_probes(endpoint, model):
    url = endpoint.rstrip('/')
    if urllib.parse.urlsplit(url).scheme not in ('http', 'https'):
        raise ValueError('expected HTTP(S) endpoint')
    if not url.endswith('/chat/completions'):
        url += '/chat/completions' if url.endswith('/v1') else '/v1/chat/completions'
    headers = {'Content-Type': 'application/json'}
    if os.getenv('OPENAI_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['OPENAI_API_KEY']

    def chat(text, **kwargs):
        body = {'model': model, 'temperature': 0, 'max_tokens': 128,
                'messages': [{'role': 'user', 'content': text}], **kwargs}
        request = urllib.request.Request(url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            return decode(response.read(2 << 20))['choices'][0]['message']

    short = chat('Reply with exactly OK.').get('content')
    function = {'name': 'record', 'parameters': {'type': 'object', 'required': ['value'],
                'properties': {'value': {'type': 'integer'}}, 'additionalProperties': False}}
    reply = chat('Call record with value 42.', tools=[{'type': 'function', 'function': function}],
                 tool_choice={'type': 'function', 'function': {'name': 'record'}})
    calls = reply.get('tool_calls') or []
    call = calls[0] if len(calls) == 1 else {}
    valid = (call.get('type') == 'function' and call.get('function', {}).get('name') == 'record'
             and tool_arguments(call) == {'value': 42})
    hits = 0
    for position in (16, 256, 496):
        needle = secrets.token_hex(6)
        lines = [f'Inventory row {i}: standard supplies.' for i in range(512)]
        lines.insert(position, 'The retrieval code is ' + needle + '.')
        answer = chat('\n'.join(lines) + '\nReturn only the retrieval code.').get('content')
        hits += isinstance(answer, str) and answer.strip() == needle
    return {'short': isinstance(short, str) and short.strip() == 'OK',
            'tool_call_json': call if valid else None, 'needle_hits': hits, 'needle_total': 3}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--input', type=Path)
    mode.add_argument('--endpoint')
    parser.add_argument('--model')
    extra = parser.add_mutually_exclusive_group()
    extra.add_argument('--metrics', type=Path, help='reference comparison results for live mode')
    extra.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--hsaco', action='append', default=[], help='repeat for multiple objects')
    parser.add_argument('--json', action='store_true', help='JSON is the default output')
    args = parser.parse_args()
    if args.endpoint and not args.model:
        parser.error('--endpoint requires --model')
    if args.input and (args.metrics or args.smoke_only or args.model):
        parser.error('--metrics, --smoke-only and --model require --endpoint')
    report = {'scope': 'smoke' if args.smoke_only else 'full', 'checks': {}}
    try:
        if args.input:
            data = read_metrics(args.input)
        else:
            data = read_metrics(args.metrics) if args.metrics else {}
            if data.get('model', args.model) != args.model:
                raise ValueError('reference metrics model mismatch')
            data.update(live_probes(args.endpoint, args.model))
            if not args.metrics and not args.smoke_only:
                report['error'] = 'Full parity requires --metrics; chat responses alone cannot prove parity.'
        report['checks'] = verify(data, args.smoke_only)
        report['observed'] = {k: data[k] for k in ('token_matches', 'token_total', 'mean_kl',
                              'needle_hits', 'needle_total') if k in data and type(data[k]) in (int, float)
                              and (type(data[k]) is int or math.isfinite(data[k]))}
        if args.hsaco:
            gate = Path(__file__).with_name('vj_strict_gate.py')
            proc = subprocess.run([sys.executable, str(gate), *args.hsaco], timeout=120,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            report['checks']['vj_strict_gate'] = proc.returncode == 0
            report['strict_gate_rc'] = proc.returncode
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            RecursionError, http.client.HTTPException, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
    passed = 'error' not in report and bool(report['checks']) and all(report['checks'].values())
    report['status'] = 'PASS' if passed else 'FAIL'
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if passed else 6


if __name__ == '__main__':
    sys.exit(main())
