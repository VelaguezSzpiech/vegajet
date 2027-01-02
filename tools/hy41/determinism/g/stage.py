#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Assemble a private, default-off G runtime using a manifest-verified base."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def adapter(src):
    def replace(before,after):
        nonlocal src
        require(src.count(before)==1, 'unexpected adapter layout at '+before)
        src = src.replace(before,after)
    replace('from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer',
            'from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\nimport secrets')
    replace('H = os.path.dirname(os.path.realpath(__file__));',
            'from hy41_g_policy import policy as session_policy\nH = os.path.dirname(os.path.realpath(__file__));')
    replace("p.add_argument('--prefix-ram',",
            """p.add_argument('--session-mib',type=int,default=0)
p.add_argument('--session-slots',type=int,default=8)
p.add_argument('--prefix-ram',""")
    replace('a = p.parse_args()',"""a = p.parse_args()
if not 0 <= a.session_mib <= 32768 or not 1 <= a.session_slots <= 32:
    p.error('invalid RAM checkpoint limits')
if '--g-ram' in a.more.split() or (a.session_mib and (a.more or a.prefix_ram or a.ctx % 128
        or not 4096 <= a.ctx <= 1048576 or os.environ.get('HY41_RESET_FAR_PADDING') != '1')):
    p.error('G requires corrected tail, native profiles, and no competing legacy cache')""")
    replace('        self.p = subprocess.Popen(cmd,',"""        if a.session_mib:
            cmd.extend(['--g-ram', str(a.session_slots), str(a.session_mib), secrets.token_hex(32)])
        self.p = subprocess.Popen(cmd,""")
    replace("'active_slots': 1, 'parked_slots': 0,",
            "'active_slots': 1, 'parked_slots': 0, 'g_session_mib': a.session_mib, 'g_session_slots': a.session_slots,")
    start = src.index("        if cache not in ('off', 'live', 'ram')")
    stop = src.index('        room = E.context - len(ids)', start)
    old = src[start:stop]
    replace(old,"""        if cache == 'multi':
            if not a.session_mib:
                raise Bad('multi requires --session-mib')
            policy = session_policy(q,ids,T,C,tools,e if chat else None)
        else:
            if 'cache_group' in q or 'cache_anchor' in q:
                raise Bad('cache_group and cache_anchor require multi')
"""+''.join('    '+line for line in old.splitlines(True)))
    replace("                        elif w[0] == 'TOK':",
"""                            if cache == 'multi':
                                kept, source = info['reused_tokens'], info['prefix_source']
                                if not ((kept == 0 and source == 'miss') or
                                        (512 <= kept < len(ids) and kept%128 == 0 and source == 'session-ram')):
                                    raise RuntimeError('invalid session checkpoint response')
                        elif w[0] == 'TOK':""")
    replace('                ids = T.encode(text)\n                think = text.endswith(',
"""                ids = T.encode(text)
                if cache == 'multi':
                    policy = session_policy(q,ids,T,C,tools,e)
                think = text.endswith(""")
    compile(src,'hy41_serve.py','exec')
    return src


def stage(project,base,host,output):
    root = Path(os.environ['DEV_BULK']).resolve()/'builds'/'hy41'
    require(output!=root and output.is_relative_to(root) and not output.exists(),
            'fresh bulk build root required')
    source, = base.glob('source.*/core/heat_frame.hpp')
    guard = host/'source/core/heat_frame.hpp'
    require(sha(source)==sha(guard)=='e53a7359a355f79e2c59cef696010a7611edda3c1141223b1d47c871e8a7061d',
            'expected strict HBM72 J81 VrMem1 126 host and matching base')
    subprocess.run(['sha256sum','-c','--quiet',host/'staged.sha256'],cwd=host/'source',check=True)
    require((base/'BUILT').is_file() and (base/'diagnostic').read_text().strip()=='1',
            'use the validated diagnostic base')
    prototype = project/'spg/src/tools/hy41_live/hy41_sessions.py'
    require(sha(prototype)=='8114cb2df55f2ec504d4a95788d33566a8dee67b3e1e486862bcd0fa7f51f5e3',
            'unrecognized G policy')
    require((host/'build/hy41_flash').is_file(),'G host not built')
    manifest = (base/'runtime.sha256').read_text()
    entries = {}
    for line in manifest.splitlines():
        h,name = line.split('  ',1)
        p = base/name
        require(name not in entries and p.is_file() and not p.is_symlink() and
                p.resolve().is_relative_to(base) and sha(p)==h,'base manifest mismatch '+name)
        entries[name] = h
    require(all(x in entries for x in ('hy41_flash','hy41_serve.py','watch.so','watch.uid','guarded.py')),
            'incomplete base manifest')
    require(entries['watch.so']=='20be5679da6417312bf01155bb3d8ee5bcc264910b054ec06d71ce11b4e4d0de'
            and entries['guarded.py']=='34c432a8ae1c1990c1d3357201d8a52c4c1a717f1be89d4445de71452c1f5c57',
            'unrecognized supervisor or sensor bridge, re-audit before staging')
    src = adapter((base/'hy41_serve.py').read_text())
    output.mkdir(mode=0o700)
    out = output/'build/engines/hy41'
    out.mkdir(parents=True)
    for name,h in entries.items():
        p = out/name
        p.parent.mkdir(parents=True,exist_ok=True)
        if name=='hy41_serve.py':
            p.write_text(src)
        elif name=='hy41_flash':
            shutil.copy2(host/'build/hy41_flash',p)
        else:
            shutil.copy2(base/name,p)
            require(sha(p)==h,'staging mismatch '+name)
    # Copy only the original policy, no disk-mode loader or secret paths.
    text = prototype.read_text()
    policy = '# SPDX-License-Identifier: AGPL-3.0-only\nimport re\n'+text[text.index('def policy('):]
    compile(policy,'hy41_g_policy.py','exec')
    (out/'hy41_g_policy.py').write_text(policy)
    (out/'g-ram').write_text('1\n')
    names = sorted([*entries,'hy41_g_policy.py','g-ram'])
    (out/'runtime.sha256').write_text(''.join(f'{sha(out/name)}  {name}\n' for name in names))
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],cwd=out,check=True)
    info = dict(base=sha(base/'runtime.sha256'),base_path=str(base),heat=sha(guard),
                staged_host=sha(host/'staged.sha256'),host=sha(out/'hy41_flash'),
                runtime=sha(out/'runtime.sha256'),policy=sha(prototype),guard=sha(out/'guarded.py'),
                watch=sha(out/'watch.so'),adapter=sha(out/'hy41_serve.py'),stager=sha(Path(__file__)))
    (output/'assembly.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,sort_keys=True))
    (out/'BUILT').write_text('ok\n')


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('project','base','host','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    stage(*(p.resolve() for p in (args.project,args.base,args.host,args.output)))
