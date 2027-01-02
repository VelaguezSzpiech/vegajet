#!/usr/bin/env python3
"""Client for patched vegajet bench --serve-socket. Export P_RAW verbatim.
Set VEGAJET_VRAM_ARENA_GIB=30.2 (or less) BEFORE starting the resident server.
Use DSpark + cascade + dynamic depth, MRI off. No loads, swaps or shutdowns.
"""
import argparse
import csv
import json
import os
import re
import socket
import sys


def rpc(stream, **request):
    stream.write(json.dumps(request).encode() + b'\n')
    stream.flush()
    line = stream.readline(1 << 20)
    if not line.endswith(b'\n'):
        raise ValueError('missing or oversized socket reply')
    reply = json.loads(line)
    if not reply.get('ok'):
        raise ValueError(reply.get('error', 'server refused request'))
    return reply


def metrics(reply, p):
    if reply.get('dspark_p_min') != p:
        raise ValueError('missing or incorrect threshold echo')
    lines = reply['spec_lines']

    def one(name):
        matches = [s for s in lines if s.startswith('[vegajet] ' + name + ':')]
        if len(matches) != 1:
            raise ValueError(f'expected one {name} line; check cascade and dynamic depth')
        return matches[0]

    def field(line, key):
        m = re.search(r'\b' + key + r'=(\d+(?:\.\d+)?)\b', line)
        if not m:
            raise ValueError('missing ' + key + ' in ' + line)
        return m[1]

    if p:
        if float(field(one('dspark confidence schedule'), 'p_min')) != p:
            raise ValueError('engine did not apply threshold')
    elif any('dspark confidence schedule:' in s for s in lines):
        raise ValueError('fixed-depth baseline not active')
    d, v = one('dspark_prof'), one('spec_prof')
    if not int(field(d, 'conf_samples')) or not int(field(d, 'conf_steps')):
        raise ValueError('no confidence samples')
    sha = reply['output_sha256']
    if not re.fullmatch('[a-f0-9]{64}', sha) or not reply['completion_tokens'] or not reply['tok_s']:
        raise ValueError('invalid generation result')
    total = field(d, 'total')
    return [f'{p:.2f}', reply['tok_s'], field(one('spec_cascade'), 'mean_accept'),
            field(d, 'mean_conf'), field(d, 'mean_surv'), field(d, 'truncated'),
            field(v, 'verify'), total, f"{float(total)/int(field(d, 'submissions')):.4f}", sha]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--serve-socket', '--socket', required=True)
    ap.add_argument('--prompt', default=os.getenv('P_RAW'), help='exact P_RAW text (default: $P_RAW)')
    ap.add_argument('-n', type=int, default=64)
    args = ap.parse_args()
    if not args.prompt or not 1 <= args.n <= 1000000:
        ap.error('export P_RAW or supply --prompt; n must be positive and <= 1000000')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    hashes = set()
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(600)
        sock.connect(args.serve_socket)
        with sock.makefile('rwb') as stream:
            ping = rpc(stream, cmd='ping')
            if not ping.get('loaded') or not ping.get('dspark_p_min_eval'):
                raise ValueError('requires patched, loaded resident server')
            writer.writerow('p_min tok/s mean_accept mean_conf mean_surv truncated verify_ms dspark_ms dspark_ms_per_sub output_sha256'.split())
            for p in (0.0, 0.10, 0.15, 0.20):
                result = rpc(stream, cmd='eval', prompt=args.prompt, raw_prompt=True,
                             n=args.n, sweep=1, mri=False, dspark_p_min=p)
                row = metrics(result, p)
                writer.writerow(row)
                sys.stdout.flush()
                hashes.add(row[-1])
    if len(hashes) != 1:
        raise ValueError('greedy output hashes differ across thresholds')


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError, ZeroDivisionError) as err:
        sys.exit(f'sweep failed: {err}')
