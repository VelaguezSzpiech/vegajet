#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Extend the isolated raw cancellation patch to the staged G5 source only."""
import difflib
import hashlib
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
SRC=Path.cwd()
OUT=SRC.parent


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f'G5 insertion mismatch {old!r}')
    return text.replace(old,new)


def verify(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('unexpected source '+str(path))


def patch(path,old,new):
    lines=difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                               fromfile='a/'+path,tofile='b/'+path)
    return ''.join(lines)


def prepare():
    if SRC.name!='src' or not (OUT/'input.sha256').is_file() or OUT.name[:9]!='g-cancel.':
        raise ValueError('require fresh isolated copy')
    verify(HERE.parent/'prefill.patch','5961d63671d9544720037964a0fff94866dd878303cd03b86fbc0e18c310e539')
    verify(HERE.parent/'parser.patch','6925e9f7a9bd980ebeb7c0c5d50142e6ce2ce7265ec5b2237c48fba589386122')
    verify(SRC/'tools/hy41_engine_rows.inc','49bdc4547b8cd5254330bebdafbb8326f7ac90644f17656ea51fd5c5d7cb20f8')
    verify(SRC/'tools/hy41_determinism.hpp','10d3def7ae754e74c46eb0f57c69da5ad6ed3f3267f2dbe42297b7f3e5a877cd')
    verify(SRC/'compare.py','e1be038eb197d657b0fd985e6901b931622d341a3812f8eb1ac14d98a765f2a6')
    # Preserve the G5 callback, with the same post-fence capture and checks.
    adaptation=once((HERE.parent/'prefill.patch').read_text(),
        'cool(false); if (!serve.cancelled()) return true; pos = n; return false;',
        'cool(false); session_capture(n); if (!session_stop()) return true; pos = n; return false;')
    files=['tools/hy41_engine_rows.inc','tools/hy41_determinism.hpp','compare.py']
    before={n:Path(n).read_text() for n in files}
    subprocess.run(['patch','--batch','--no-backup-if-mismatch','--fuzz=0','-p1'],
                   input=adaptation,text=True,check=True)
    subprocess.run(['patch','--batch','--no-backup-if-mismatch','--fuzz=0','-p1'],
                   input=(HERE.parent/'parser.patch').read_text(),text=True,check=True)
    rows,hpp,parser=[Path(p).read_text() for p in files]
    # The RAM upload occurs before the normal BEGIN. On abort, start and
    # close a zero-commit trace here. hit.rows is either the fully restored
    # cut or zero. Physical bytes (including a partial upload) remain logged
    # separately by GBridge and must never count as a hit on a retry.
    abort='''            if (session_stop()) {
                diagnostic::Trace aborted(cs.name.c_str(), cs.tokens, serve.on());
                aborted.begin(cs.tokens, context, cs.gen, context <= 262144u ? 8u : 5u,
                              ask.drafts, hit.rows, hit.source, "multi");
                if (!diagnostic::cancel_prefill(serve, ask.id, aborted, diagnostic::CancelSite::restore,
                                                hit.rows, made.size()))
                    die("committed trace: G restore cancellation");
                continue;
            }'''
    rows=once(rows,'''            if (session_stop()) {
                serve.held.clear(); serve.snap=0;
                serve.say("END " + ask.id + " cancelled 0 0 0 0"); continue;
            }''',abort)
    hpp=once(hpp,'enum class CancelSite { reader, groups, recompute };',
             'enum class CancelSite { reader, groups, recompute, restore };')
    hpp=once(hpp,'site == CancelSite::groups ? "groups" : "recompute";',
             'site == CancelSite::groups ? "groups" :\n                            site == CancelSite::restore ? "restore" : "recompute";')
    parser=once(parser,"('off','live','ram')","('off','live','ram','multi')")
    parser=once(parser,"('miss','live','ram','snapshot')","('miss','live','ram','snapshot','session-ram')")
    parser=once(parser,"                require((b['source'] == 'miss')",'''                require(b['source'] != 'session-ram' or b['cache'] == 'multi', 'unrequested G restore')
                if b['cache']=='multi':
                    require(b['source'] in ('miss','session-ram') and b['reset']==1 and
                            (not b['reused'] or b['reused']>=512 and b['reused']%128==0),
                            'wrong G origin or alignment')
                require((b['source'] == 'miss')''')
    parser=once(parser,"phase in ('reader','groups','recompute')",
                "phase in ('reader','groups','recompute','restore')")
    parser=once(parser,"                record['cancel'] = fields",'''                if phase=='restore':
                    require(b['cache']=='multi' and pos==b['reused'],'wrong restore progress')
                record['cancel'] = fields''')
    for path,text in zip(files,(rows,hpp,parser),strict=True):
        Path(path).write_text(text)
    (OUT/'staged.patch').write_text(''.join(patch(p,before[p],Path(p).read_text()) for p in files))
    for basename,guard in [('reader.inc','best == UINT32_MAX'), ('groups.inc','pos < cs.tokens.size()')]:
        start='        if ('+guard+') {\n'
        if rows.count(start)!=1:
            raise ValueError('ambiguous cancel branch')
        (OUT/basename).write_text(rows[rows.index(start):].split('\n        }\n',1)[0]+'\n        }\n')
    if rows.count(abort)!=1:
        raise ValueError('ambiguous restore branch')
    (OUT/'restore.inc').write_text(abort+'\n')


if __name__=='__main__':
    prepare()
