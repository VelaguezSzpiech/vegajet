#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Challenge only the live RAS admission check. No launcher, sockets or devices."""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import live

def digest(data):
    return hashlib.sha256(data).hexdigest()

def forbidden(*args,**kwargs):
    raise AssertionError('attempted child process, network or device use')

def exercise(root):
    root=Path(root)
    checks=[]
    def reject(name,fn,*args):
        try:fn(*args)
        except ValueError as exc:
            live.require('observer' in str(exc),'wrong rejection '+repr(exc))
            checks.append(name)
        else:raise AssertionError('accepted '+name)
    with tempfile.TemporaryDirectory(dir=root) as work:
        d=Path(work)
        pack=d/'fixture'
        pack.mkdir()
        t=pack/'telemetry.py'
        index=pack/'live.sha256'
        expected=Path(__file__).with_name('telemetry.py').read_bytes()
        live.require(digest(expected)==live.slot_policy.TELEMETRY,'current test source is unpinned')
        t.write_bytes(expected)
        row=live.slot_policy.TELEMETRY.encode()+b'  telemetry.py\n'
        alternate=b'0'*64+b'  telemetry.py\n'
        guard=pack/'build/engines/hy41/guarded.py'
        guard.parent.mkdir(parents=True)
        reference=live.ROOT/'cert-1229-1229/live6n-readonly/build/engines/hy41/guarded.py'
        guard.write_bytes(reference.read_bytes())
        other=live.attest.PAIRED_GUARD.encode()+b'  build/engines/hy41/guarded.py\n'
        data=other+row
        pin=digest(data)
        index.write_bytes(data)
        live.live_observers(pack,pin)
        reject('wrong pin',live.live_observers,pack,'0'*64)
        for label,lines in {
                'missing':other,'missing guard':row,'wrong digest':other+alternate,
                'duplicate':data+row,'duplicate guard':data+other,
                'guard mismatch':row+b'0'*64+other[64:],
                'alias guard':data+other.replace(b'build/',b'build/./'),
                'trailing duplicate':data+alternate,'leading duplicate':alternate+data,
                'basename only':row.replace(b'  ',b'  dir/'),
                'dot alias':data+row.replace(b'  ',b'  ./'),
                'traversal':data+row.replace(b'  ',b'  dir/../'),
                'absolute':data+row.replace(b'  ',b'  /'),
                'separators':row+other.replace(b'build/',b'build//'),
                'carriage return':data[:-1]+b'\r\n','unterminated':data[:-1],
                'tab':row.replace(b'  ',b'\t'),'separator':row+other.replace(b'\n',b'\v\n'),
                'blank':data+b'\n','non-ascii':data+b'0'*64+b'  \xff\n'}.items():
            index.write_bytes(lines)
            reject(label,live.live_observers,pack,digest(lines))
        index.write_bytes(data)
        for path in (t,index,guard,guard.parent,pack):
            alias=path.with_name(path.name+'.saved')
            path.rename(alias)
            reject('missing '+path.name,live.live_observers,pack,pin)
            path.symlink_to(alias)
            reject('link '+path.name,live.live_observers,pack,pin)
            path.unlink()
            path.mkdir()
            reject('wrong type '+path.name,live.live_observers,pack,pin)
            path.rmdir()
            alias.rename(path)
        guard.write_bytes(guard.read_bytes()+b'\n')
        reject('guard content',live.live_observers,pack,pin)
        guard.write_bytes(reference.read_bytes())
        t.write_bytes(expected+b'\n')
        reject('observer content',live.live_observers,pack,pin)
        a=SimpleNamespace(pin=pin)
        with patch.object(live,'PACK',pack),patch.object(subprocess,'Popen',forbidden),\
                patch.object(socket.socket,'bind',forbidden),patch.object(socket.socket,'connect',forbidden):
            reject('preflight',live.preflight,a)
            def open_client():
                with live.Client.opened(SimpleNamespace(a=a)):
                    forbidden()
            reject('stale client',open_client)
        t.write_bytes(expected)
        live.live_observers(pack,pin)
    return dict(status='PASS',scope='CPU-only RAS admission checks',rejected=len(checks),
                observer=live.slot_policy.TELEMETRY,devices=False,live=False,model_measurements=0)

if __name__=='__main__':
    print(json.dumps(exercise(Path(sys.argv[1]))))
