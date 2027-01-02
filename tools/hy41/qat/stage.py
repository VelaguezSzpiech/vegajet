# SPDX-License-Identifier: AGPL-3.0-only
"""Create a fresh private host overlay; never patch the supplied tree."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
hy = here.parent
control = sys.argv[-1] == '--control'
src, out = map(lambda x: Path(x).resolve(), sys.argv[1:-1] if control else sys.argv[1:])
if src in out.parents or out.parent != Path.cwd().resolve() or out.exists():
    raise SystemExit('stage in a new child of the bulk working directory')
# Pin the entire campaign source (including layout, loaders and build inputs).
# Copy independently: neither patch nor the compiler can write through to native.
def digest(root):
    h = hashlib.sha256()
    for path in sorted(root.rglob('*'), key=lambda p:p.as_posix()):
        if path.is_symlink():
            raise ValueError(path)
        if path.is_file():
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            h.update(f'{sha}  ./{path.relative_to(root)}\n'.encode())
    return h.hexdigest()


base = 'ce724da7aacef4a7ca10f0e776e85292623012348268a6abe749e87a9ae01101'
if digest(src) != base:
    raise ValueError('native source drift')
for name, expected in {
    'determinism/raw.patch':'01bc0a7c938f5a677cfc9c3013a2a1c91c2006a81c2d404e0aea3984e339e6b7',
    'patch_heat.py':'c73ba10296d010adf4e56fa568c695436880be28cea08296fb8f3b68ff0a4fbf',
    'heat_frame.hpp':'af252c76b456d1fb698de8b345866356ee57b13632375996a8894f9e2e53ab0e',
}.items():
    if hashlib.sha256((hy/name).read_bytes()).hexdigest() != expected:
        raise ValueError('dependency drift: '+name)
out.mkdir(mode=0o700)
shutil.copytree(src,out,dirs_exist_ok=True,symlinks=True)
out.chmod(0o700)
if digest(out) != base:
    raise ValueError('copy drift')
print('native',base)
subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',hy/'determinism/raw.patch'], cwd=out, check=True)
subprocess.run([sys.executable,'-B',hy/'patch_heat.py'],cwd=out,check=True)
baseline = digest(out)
if baseline != '9a0e34b27e7267efb6df1133171c94c0e6f8e3cf8744e5f8cbc0c7061b144dcc':
    raise ValueError('control staging drift')
print('control',baseline)
if control:
    sys.exit(0)
shutil.copyfile(here/'capture.hpp', out/'tools/hy41_q07.hpp')


def insert(name, anchor, code):
    path = out/'tools'/name
    text = path.read_text()
    if text.count(anchor) != 1:
        raise ValueError(f'host layout changed: {anchor}')
    path.write_text(text.replace(anchor,code+'\n'+anchor))


insert('hy41_engine.cpp', '#include "tools/hy41_determinism.hpp"', '#include "tools/hy41_q07.hpp"')
rows = 'hy41_engine_rows.inc'
insert(rows, '    const auto pass =', '    q07::Capture qat;')
insert(rows, '        const auto h0 = Clock::now();', '        if (qat.active) qat.pass(pos,k,made_here);')
insert(rows, '            const bool apart =', '''            if (qat.active) qat.tap(a.x.layer,a.x.what,a.row,[&](unsigned m,size_t off) {
                static_assert(kDumpBytes >= 20*q07::stride);
                const CopyKA copy{dump_va[0]+off,row_set[0][m].b.cur,kDim};
                guard.dispatch(0,"vj_hy41_copy",kDim/256,1,256,&copy,sizeof copy);
                launch(0,"vj_hy41_copy",kDim/256,1,256,&copy,sizeof copy,true);
            });''')
insert(rows, '    if (switched) {', '''    if (serve.on()) qat.begin(ask.id,cs.tokens,cs.gen,
        trace_v2.active && !trace_v2.details && !switched && !pos && !reused && ask.fresh && !ask.ram && !ask.drafts &&
        A.spec && !A.mri && !profile && layers==kLayers && !prompt_hash);''')
insert(rows, '        pos += k, from_prompt = k;', '''        if (qat.active) for (unsigned m=0;m<k;++m)
            qat.commit(pos+m,m,cs.tokens[pos+m],row_set[0][m].b,dump_va[0],download);''')
insert(rows, '            tokens.push_back(res[m].best), made.push_back(res[m].best), ++pos;', '''            if (qat.active) {
                q07::require(k==1 && !m && tokens.at(pos)==toks.at(m) && made.back()==toks[m]);
                qat.commit(pos,m,toks[m],row_set[0][m].b,dump_va[0],download);
            }''')
insert(rows, '        serve.held.assign(tokens.begin(), tokens.begin() + pos); char l[96];', '''        if (qat.active) qat.finish(cs.tokens,made,!offered && !taken && !vj_quiesce_requested() &&
            (halt || (pos==last_pos && made.size()==cs.gen)));''')
candidate = digest(out)
if candidate != '87c8c0801dc523f8f285759d7407f9bb8d7a23af73089b3c81acad8036b355d3':
    raise ValueError('capture staging drift')
print('capture',candidate)
