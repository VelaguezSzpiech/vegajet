#!/usr/bin/env python3
"""Send TASK.md and only its allowed files to an OpenAI-compatible endpoint."""

import argparse
import ipaddress
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from vj_pack_task import allowed_paths, check_file

LIMIT = 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def endpoint(base, authenticated):
    uri = urllib.parse.urlsplit(base)
    if uri.scheme not in ('http', 'https') or not uri.hostname or uri.username or uri.password or uri.query or uri.fragment:
        raise ValueError('base URL must be an HTTP(S) URL without userinfo, query or fragment')
    try:
        local = ipaddress.ip_address(uri.hostname).is_loopback
    except ValueError:
        local = uri.hostname == 'localhost'
    if authenticated and uri.scheme != 'https' and not local:
        raise ValueError('sending an API key to a non-loopback endpoint requires HTTPS')
    path = uri.path.rstrip('/')
    if not path.endswith('/v1'):
        path += '/v1'
    return uri._replace(path=path + '/chat/completions').geturl()


def task_inputs(root, path):
    if path.stat().st_size > 4096:
        raise ValueError('TASK.md exceeds 4 KiB')
    task = path.read_text(encoding='utf-8')
    match = re.search(r'^## Allowed files\n\n((?:- `[^`\n]+`\n){1,2})\n', task, re.MULTILINE)
    if not match:
        raise ValueError('TASK.md is missing its generated allowlist')
    names = allowed_paths(re.findall(r'^- `([^`]+)`$', match[1], re.MULTILINE))
    files = {}
    for name in names:
        path = check_file(root, name)
        if path.stat().st_size > LIMIT:
            raise ValueError(f'editable file exceeds request limit: {name}')
        files[name] = path.read_text(encoding='utf-8')
    return task, files


def response_patch(args, task, files):
    secret = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not secret:
        raise ValueError('specified API key environment variable is unset or empty')
    body = json.dumps({'model': args.model, 'temperature': 0, 'messages': [
        {'role': 'system', 'content': 'Return only a unified diff with a/ and b/ paths, or NO_CHANGES. '
                                     'Edit only existing listed files. Do not change modes or rename any files.'},
        {'role': 'user', 'content': task + '\nEditable files (JSON):\n' + json.dumps(files)},
    ]}).encode()
    headers = {'Content-Type': 'application/json'}
    if secret:
        headers['Authorization'] = 'Bearer ' + secret
    request = urllib.request.Request(endpoint(args.base_url, bool(secret)), data=body, headers=headers)
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=args.timeout) as response:
        data = response.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError('API response exceeds patch size limit')
    content = json.loads(data)['choices'][0]['message']['content']
    if not isinstance(content, str):
        raise ValueError('API did not return a text patch')
    content = content.strip('\n')
    fence = re.fullmatch(r'```(?:diff|patch)?\n(.*)\n```', content, flags=re.DOTALL)
    return (fence[1] if fence else content) + '\n'


def apply(root, patch, files):
    if patch.strip() == 'NO_CHANGES':
        return
    def git_apply(*options):
        return subprocess.check_output(['git', 'apply', *options, '-'], cwd=root, input=patch.encode(),
                                       stderr=subprocess.PIPE)
    stats = git_apply('--numstat', '-z').split(b'\0')[:-1]
    names = {stat.split(b'\t', 2)[-1].decode() for stat in stats}
    if not names or not names <= files.keys() or git_apply('--summary'):
        raise ValueError('response edits an unapproved path, file mode or binary')
    if any(not all(n.isdigit() for n in stat.split(b'\t', 2)[:2]) for stat in stats):
        raise ValueError('binary patch is not permitted')
    for name in names:
        check_file(root, name)
    git_apply('--check')
    git_apply()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--api-key-env', help='name of the environment variable holding the API key')
    ap.add_argument('--task-file', type=Path, default=Path(os.environ.get('VJ_TASK_FILE', 'TASK.md')))
    ap.add_argument('--timeout', type=int, default=120)
    args = ap.parse_args()
    try:
        root = Path.cwd().resolve()
        task, files = task_inputs(root, args.task_file)
        apply(root, response_patch(args, task, files), files)
    except urllib.error.HTTPError as exc:
        print(f'vj_raw_worker: API request rejected (HTTP {exc.code})', file=sys.stderr)
        return 4
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
        print(f'vj_raw_worker: {exc}', file=sys.stderr)
        return 4
    return 0


if __name__ == '__main__':
    sys.exit(main())
