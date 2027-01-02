#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the actual rename and rollback in private temporary fixture trees."""
from pathlib import Path
import tempfile
import hashlib
import json
from unittest.mock import patch
from types import SimpleNamespace
import activate as a

def fake(folder,body):
    folder.mkdir(mode=0o700,parents=True)
    (folder/'info').write_bytes(body)
    (folder/'live.sha256').write_text(hashlib.sha256(body).hexdigest()+'  info\n')
    return a.digest(folder)

def main():
    if not __debug__:raise SystemExit('assertions required')
    base=a.ROOT/'cert-1229-1229'
    for family,label in (('quiet-builds','raw6u-a'),('ras-builds','raw6r-a')):
        try:a.exchangeable(base/family/label)
        except ValueError:pass
        else:raise AssertionError('registered archive exposed')
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        root=Path(tmp)
        stage=root/'prod/live'
        work=root/'cert-1229-1229'
        src=work/'fixture-candidate'
        p=fake(stage,b'original')
        q=fake(src,b'candidate')
        def check(argv,**options):
            if argv[0]=='gpuq':
                assert argv==['gpuq','explain','--cards','0,1,2']
                return SimpleNamespace(returncode=0,stdout=b'{"jobs":[],"result":"preflight_passed"}')
            assert argv[0].name=='serve.sh' and argv[1:]==['check']
            if bad and argv[0].parent==stage and a.digest(stage)==q:
                raise RuntimeError('failed post-exchange check')
            folder=argv[0].parent
            assert hashlib.sha256((folder/'info').read_bytes()).hexdigest()==(folder/'live.sha256').read_text()[:64]
        bad=False
        with patch.object(a,'ROOT',root),patch.object(a,'STAGE',stage),patch.object(a.subprocess,'run',check):
            for folder in (stage,src):
                for mode in (0o500,0o555,0o600,0o755,0o770,0o777):
                    folder.chmod(mode)
                    try:a.select(src,p,q,work/'never.jsonl')
                    except ValueError:pass
                    else:raise AssertionError('unsafe exchange')
                    finally:folder.chmod(0o700)
                    assert not (work/'never.jsonl').exists() and a.digest(stage)==p and a.digest(src)==q
            link=root/'alias'
            link.symlink_to(src,target_is_directory=True)
            for path in (link,root,stage.parent):
                try:a.exchangeable(path)
                except ValueError:pass
                else:raise AssertionError('alias/parent exposed')
            for archive in ('live5-readonly','live6n-readonly','ras-builds/raw6r-a','quiet-builds/raw6u-a',
                            'dseal6/nested-candidate','raw/boot1511/channels5-a/replay',
                            'quiet-builds/other-candidate','bad_new-candidate','prod/live'):
                other=work/archive
                assert fake(other,b'candidate')==q
                try:a.select(other,p,q,work/'never.jsonl')
                except ValueError:pass
                else:raise AssertionError('writable inventory displacement '+archive)
                assert not (work/'never.jsonl').exists() and a.digest(stage)==p and a.digest(other)==q
            for log in (stage/'never.jsonl',src/'never.jsonl',work/'live5-readonly/never.jsonl',work/'not-a-log'):
                try:a.select(src,p,q,log)
                except ValueError:pass
                else:raise AssertionError('unsafe log target')
                assert not log.exists()
            marker='shutdown.'+'a'*32
            (stage/marker).write_bytes(b'prior drain')
            bad=True
            try:a.select(src,p,q,work/'failed.jsonl')
            except RuntimeError as err:assert str(err)=='failed post-exchange check'
            else:raise AssertionError('rollback not exercised')
            assert a.digest(stage)==p and a.digest(src)==q
            assert json.loads((work/'failed.jsonl').read_text().splitlines()[-1])==dict(restored=True,stage=p,rollback=q)
            bad=False
            a.select(src,p,q,work/'forward.jsonl')
            assert a.digest(stage)==q and a.digest(src)==p
            assert (src/marker).read_bytes()==b'prior drain' and not (stage/marker).exists()
            a.select(src,q,p,work/'back.jsonl')
            assert a.digest(stage)==p and a.digest(src)==q
            assert (stage/marker).read_bytes()==b'prior drain' and not (src/marker).exists()
    print('PASS 30 archive, log, permission and alias refusals, verified rollback, marker preservation and roundtrip. No actual staging or device.')
if __name__=='__main__':main()
