#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
r"""Offline result example:
{"token_matches":640,"token_total":640,"mean_kl":0,
 "needle_hits":3,"needle_total":3,"tool_call_json":"{\"value\":42}"}

Generic metrics retain the fleet threshold (630/640 and KL < 0.002). Aggregates are not
campaign evidence. --exact --input FILE compares HY41 TP3 traces offline.
Supply cold_1, cold_2, warm_1, warm_2 (serial controls), shipping and candidate.
Each trace: identity (model=hy41, weights=stock|overlay, prompt_sha256,
target_sha256, ctx, kv=q8|q5, temperature=0, output_budget),
serial controls additionally require drafts:false and prefix_reuse:false,
token_ids (including reasoning/tools), best_logit_bits (one triple of 8-digit
FP32 hex words per ID), state_sha256 (three rank digests), eos (boolean),
stop_cause, tool_calls (list of {name,arguments}), truncated:false.
Use --smoke-only for a separate, explicitly scoped live connectivity gate.
"""
import argparse
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import urllib.parse
import urllib.request


def invalid_number(value):
    raise ValueError(f'not a JSON number: {value}')


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


def finite_float(text):
    value = float(text)
    if value == 0 and any(c in '123456789' for c in text.lower().split('e')[0]):
        raise ValueError('JSON number underflow')
    return value if math.isfinite(value) else invalid_number(text)


def decode(text):
    return json.loads(text, parse_constant=invalid_number, parse_float=finite_float,
                      object_pairs_hook=unique_object)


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


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def canonical_calls(calls):
    if not isinstance(calls, list):
        raise ValueError('expected tool_calls list')
    result = []
    for call in calls:
        name = call['name']
        args = call['arguments']
        if isinstance(args, str):
            args = decode(args)
        if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
            raise ValueError('invalid tool call')
        result.append((name, json.dumps(args, sort_keys=True, allow_nan=False)))
    return result


def exact_checks(data):
    """Compare supplied evidence, not a claim that the captures ran on hardware."""
    names = ('cold_1', 'cold_2', 'warm_1', 'warm_2', 'shipping', 'candidate')
    traces = [data[name] for name in names]
    for name, trace in zip(names, traces):
        identity = trace['identity']
        ctx = identity['ctx']
        budget = identity['output_budget']
        ids = trace['token_ids']
        bits = trace['best_logit_bits']
        states = trace['state_sha256']
        if not (identity['model'] == 'hy41' and identity['weights'] in ('stock', 'overlay')
                and digest(identity['prompt_sha256']) and digest(identity['target_sha256'])
                and type(identity['temperature']) in (int, float) and identity['temperature'] == 0
                and (name in ('shipping', 'candidate') or
                     (trace['drafts'] is False and trace['prefix_reuse'] is False))
                and type(ctx) is int and 0 < ctx <= 1048576
                and identity['kv'] == ('q8' if ctx <= 262144 else 'q5')
                and type(budget) is int and 0 < budget <= ctx
                and isinstance(ids, list) and 0 < len(ids) <= budget
                and all(type(i) is int and i >= 0 for i in ids)
                and isinstance(bits, list) and len(bits) == len(ids)
                and all(isinstance(row, list) and len(row) == 3 and all(
                    isinstance(word, str) and re.fullmatch('[0-9a-fA-F]{8}', word)
                    and int(word, 16) & 0x7f800000 != 0x7f800000 for word in row) for row in bits)
                and isinstance(states, list) and len(states) == 3 and all(map(digest, states))
                and type(trace['eos']) is bool and trace['truncated'] is False
                and trace['stop_cause'] in ('eos', 'stop', 'stop_sequence', 'tool_calls', 'tool_use', 'end_turn', 'length')
                and (trace['stop_cause'] != 'length' or len(ids) == budget)
                and (trace['stop_cause'] != 'eos' or trace['eos'])
                and (trace['stop_cause'] not in ('tool_calls', 'tool_use') or trace['tool_calls'])):
            raise ValueError(f'invalid trace: {name}')
    fields = ('identity', 'token_ids', 'best_logit_bits', 'state_sha256', 'eos', 'stop_cause', 'tool_calls')
    checks = {}
    if 'mean_kl' in data:
        checks['mean_kl'] = type(data['mean_kl']) in (int, float) and data['mean_kl'] == 0
    if 'token_matches' in data or 'token_total' in data:
        checks['token_parity'] = (type(data.get('token_matches')) is int and type(data.get('token_total')) is int
                                  and data['token_matches'] == data['token_total'] == len(traces[0]['token_ids']))
    for field in fields:
        values = [t[field] for t in traces]
        if field == 'tool_calls':
            values = list(map(canonical_calls, values))
        elif field == 'best_logit_bits':
            values = [[[int(word, 16) for word in row] for row in bits] for bits in values]
        elif field == 'identity':
            values = [json.dumps(v, sort_keys=True) for v in values]
        for name, value in zip(names[1:], values[1:]):
            checks[f'{name}.{field}'] = value == values[0]
    return checks


def verify(data, smoke_only=False):
    checks = {}
    if not smoke_only:
        hits = data.get('token_matches')
        total = data.get('token_total')
        kl = data.get('mean_kl')
        checks['token_parity'] = (type(hits) is int and type(total) is int and
                                  total >= 640 and 0 <= hits <= total and hits * 640 >= total * 630)
        checks['mean_kl'] = type(kl) in (float, int) and 0 <= kl < 0.002 and math.isfinite(kl)
    needles = data.get('needle_hits')
    checks['needle_recall'] = (type(needles) is int and needles == 3 and
                               type(data.get('needle_total')) is int and data['needle_total'] == 3)
    call = data.get('tool_call_json')
    if isinstance(call, str):
        try:
            call = decode(call)
        except ValueError:
            call = None
    args = tool_arguments(call) if isinstance(call, dict) else None
    checks['tool_call_json'] = (args == {'value': 42} and type(args['value']) is int
                                and ('function' not in call or (call['function']['name'] == 'record'
                                     and call.get('type', 'function') == 'function')))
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
    extra.add_argument('--exact', action='store_true', help='require campaign trace evidence (offline only)')
    parser.add_argument('--hsaco', action='append', default=[], help='repeat for multiple objects')
    parser.add_argument('--json', action='store_true', help='JSON is the default output')
    args = parser.parse_args()
    if args.endpoint and not args.model:
        parser.error('--endpoint requires --model')
    if args.input and (args.metrics or args.smoke_only or args.model):
        parser.error('--metrics, --smoke-only and --model require --endpoint')
    if args.exact and not args.input:
        parser.error('--exact requires --input')
    report = {'scope': 'exact-traces' if args.exact else 'smoke' if args.smoke_only else 'metrics', 'checks': {}}
    try:
        if args.input:
            data = read_metrics(args.input)
        else:
            data = read_metrics(args.metrics) if args.metrics else {}
            if args.metrics and data.get('model') != args.model:
                raise ValueError('reference metrics model mismatch')
            data.update(live_probes(args.endpoint, args.model))
            if not args.metrics and not args.smoke_only:
                report['error'] = 'Full parity requires --metrics; chat responses alone cannot prove parity.'
        report['checks'] = exact_checks(data) if args.exact else verify(data, args.smoke_only)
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
