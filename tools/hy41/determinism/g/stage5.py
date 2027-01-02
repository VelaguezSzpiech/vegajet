#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Stage private G hosts on the matched raw5 watchdog and writer.

The default copies the full Spine Messages bridge. --openai-only explicitly
omits the two optional bridge files and retains the adapter's 503 refusal.
No executable in a staged package is started here.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from stage import adapter, require, sha

HERE=Path(__file__).resolve().parent
HEAT='af252c76b456d1fb698de8b345866356ee57b13632375996a8894f9e2e53ab0e'
HOST='77bd21e001a6a9ee4a57bb051a3b2b3d591c5c6d4bb8dba4dac9e20ea349d13a'
RUNTIME='ce3912489999927d05c491e2bb48ff34c6383fe5996dcfc5edcc6e3bca470bec'
STAGED='4b6ceb269f179232db7f70dbb2d4fd1de626d4219bbb860240d623d35a49722f'
BASE={
    'watch.so':'20be5679da6417312bf01155bb3d8ee5bcc264910b054ec06d71ce11b4e4d0de',
    'guarded.py':'36cccc3c9fc3ce2d78881dcb9db0d3a80a8ca8112fc9a0b532b72323a2ef6253',
    'hy41_serve.py':'f211b81d4ae9b70ff0989e5c3c327c2d88917eb978bd9e33218c1c069a4d022e',
    'hy41_text.py':'94a90d3c2d2e116fc8c1b55b82fea9e2225b0a23a16fc4d8a72a119ca819d644',
    'hy41_messages.py':'722533639671afc029a7a5eba894b0011aa7310397ab65d92ce80def216947ec',
    'chat_normalize.so':'be289b3c2c01e575920773a0af1f6a846eac87de08e55c580699ab1749ffe634',
}
PROTOCOL={'hy41_messages.py','chat_normalize.so'}


def verify(root):
    entries={}
    for line in (root/'runtime.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        p=root/name
        require(re.fullmatch('[a-f0-9]{64}',h) and name not in entries and
                Path(name).as_posix()==name and not Path(name).is_absolute() and
                p.is_file() and p.resolve()==p and p.resolve().is_relative_to(root) and
                sha(p)==h,'runtime mismatch '+name)
        entries[name]=h
    return entries


def stage(project,base,host,output,openai_only=False):
    root=Path(os.environ['DEV_BULK']).resolve()/'builds'/'hy41'
    require(output!=root and output.is_relative_to(root) and not output.exists(),
            'fresh bulk build root required')
    require(sha(host/'build/hy41_flash')==HOST,'unverified G executable')
    source,=base.glob('source.*/core/heat_frame.hpp')
    require(sha(source)==sha(host/'source/core/heat_frame.hpp')==HEAT and
            sha(host/'staged.sha256')==STAGED,'raw5 heat or staged G source mismatch')
    subprocess.run(['sha256sum','-c','--quiet',host/'staged.sha256'],cwd=host/'source',check=True)
    require((base/'BUILT').is_file() and (base/'diagnostic').read_text().strip()=='1' and
            (base/'watch.uid').read_text().strip()=='a000000000000003','wrong base profile')
    require(sha(base/'runtime.sha256')==RUNTIME,'raw5 base manifest not pinned')
    entries=verify(base)
    require(all(entries.get(k)==v for k,v in BASE.items()) and
            {'watch.uid','hy41_flash','diagnostic'}<=entries.keys() and
            not {'g-ram','hy41_g_policy.py'}.intersection(entries),'unrecognized raw5 runtime')
    prototype=project/'spg/src/tools/hy41_live/hy41_sessions.py'
    require(sha(prototype)=='8114cb2df55f2ec504d4a95788d33566a8dee67b3e1e486862bcd0fa7f51f5e3',
            'unrecognized G policy')
    require(sha(HERE/'stage.py')=='8a78e947b66548e77bb5df2605a7100a4926c6f063cbc6b2afe130251e570ae3',
            'G adapter generator changed')
    policy=prototype.read_text()
    policy='# SPDX-License-Identifier: AGPL-3.0-only\nimport re\n'+policy[policy.index('def policy('):]
    compile(policy,'hy41_g_policy.py','exec')
    src=adapter((base/'hy41_serve.py').read_text())
    output.mkdir(mode=0o700)
    out=output/'build/engines/hy41'
    out.mkdir(parents=True)
    if openai_only:
        for name in PROTOCOL:
            del entries[name]
    for name in entries:
        p=out/name
        p.parent.mkdir(parents=True,exist_ok=True)
        if name=='hy41_serve.py':
            p.write_text(src)
            entries[name]=sha(p)
        elif name=='hy41_flash':
            binary=host/'build/hy41_flash'
            entries[name]=HOST
            shutil.copy2(binary,p)
        else:
            shutil.copy2(base/name,p)
    (out/'hy41_g_policy.py').write_text(policy)
    (out/'g-ram').write_text('1\n')
    for name in ('hy41_g_policy.py','g-ram'):
        entries[name]=sha(out/name)
    (out/'runtime.sha256').write_text(''.join(f'{entries[k]}  {k}\n' for k in sorted(entries)))
    require(verify(out)==entries,'output mismatch')
    subprocess.run(['sha256sum','-c','--quiet','runtime.sha256'],cwd=out,check=True)
    info=dict(base=sha(base/'runtime.sha256'),base_path=str(base),heat=HEAT,staged_host=STAGED,
              host=entries['hy41_flash'],runtime=sha(out/'runtime.sha256'),policy=sha(prototype),
              guard=entries['guarded.py'],watch=entries['watch.so'],adapter=entries['hy41_serve.py'],
              bridge={k:entries[k] for k in sorted(PROTOCOL) if k in entries},stager=sha(Path(__file__)))
    (output/'assembly.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,sort_keys=True))
    (out/'BUILT').write_text('ok\n')


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('project','base','host','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--openai-only',action='store_true')
    a=parser.parse_args()
    stage(a.project.resolve(),a.base.resolve(),a.host.resolve(),a.output.resolve(),a.openai_only)
