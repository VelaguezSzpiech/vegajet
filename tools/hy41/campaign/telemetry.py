#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Capture passive sysfs evidence during a foreground vj job, never open KFD."""
import json
from pathlib import Path
import re
import sys
import subprocess
import time

DEVICES = (('pci-card-1','a000000000000001'), ('pci-card-2','a000000000000002'),
           ('pci-card-3','a000000000000003'))
BLOCKS = ('umc','gfx','sdma','mmhub')

def valid_counts(block, fields):
    expected = {'ue','ce','de'} if block=='umc' else {'ue','ce'}
    return (block in BLOCKS and type(fields) is dict and set(fields)==expected
            and all(type(n) is int and 0<=n<1<<64 for n in fields.values()))

def ras(text, block):
    """Parse each kernel counter exactly once, before converting to a mapping."""
    if not text.isascii() or not 1<=len(text)<=4096:
        raise ValueError('bad RAS record size or encoding')
    fields = {}
    for line in text.removesuffix('\n').split('\n'):
        hit = re.fullmatch(r'(ue|ce|de):[ \t]*([0-9]{1,20})[ \t]*',line)
        if not hit or hit[1] in fields:
            raise ValueError('duplicate or malformed RAS counter '+block)
        fields[hit[1]] = int(hit[2])
    if not valid_counts(block,fields):
        raise ValueError('invalid RAS counters '+block)
    return fields

def clock(path):
    hits = re.findall(r':\s*(\d+)Mhz\s*\*',path.read_text())
    return int(hits[0]) if len(hits)==1 else None

def rank(root):
    hw, = (root/'hwmon').glob('hwmon*')
    temps = {}
    for p in hw.glob('temp*_label'):
        name=p.read_text().strip()
        if not name or name in temps:
            raise ValueError('invalid temperature label')
        temps[name]=int(p.with_name(p.name.replace('_label','_input')).read_text())
    errors = {}
    for block in BLOCKS:
        errors[block] = ras((root/'ras'/f'{block}_err_count').read_bytes().decode('ascii'),block)
    return dict(uid=(root/'unique_id').read_text().strip(),sclk=clock(root/'pp_dpm_sclk'),
                mclk=clock(root/'pp_dpm_mclk'),watts=int((hw/'power1_cap').read_text())/1e6,
                mem_mC=temps['mem'],junction_mC=temps['junction'],errors=errors)

def read():
    roots=[f.parent for f in sorted(Path('/sys/bus/pci/drivers/amdgpu').glob('*/unique_id'))
           if (f.parent/'device').read_text().strip() in ('0x66a0','0x66a1')]
    cards=[rank(p) for p in roots]
    if tuple((p.name,c['uid']) for p,c in zip(roots,cards))!=DEVICES:
        raise ValueError('wrong TP3 cards or locations')
    return dict(epoch=time.time(),monotonic_ns=time.monotonic_ns(),cards=cards)

def clean(frame):
    cards=frame['cards']
    if type(cards) is not list or len(cards)!=len(DEVICES):
        return False
    for card,(_,uid) in zip(cards,DEVICES):
        if type(card) is not dict or card.get('uid')!=uid:
            return False
        errors=card.get('errors')
        if type(errors) is not dict or set(errors)!=set(BLOCKS):
            return False
        for b,v in errors.items():
            if not valid_counts(b,v) or v['ue'] or v.get('de',0):
                return False
    return True

def observe(outfile,command):
    with open(outfile,'x') as out:
        def save(row):
            print(json.dumps(row), file=out, flush=True)
        first=read()
        save(first)
        if not clean(first): return 75
        if not command: return 0
        if command[:3]!=['vj','run','hy41']: raise ValueError('expected vj run hy41')
        fault=False
        with subprocess.Popen(command) as proc:
            while proc.poll() is None:
                try:
                    row=read()
                    save(row)
                    fault |= not clean(row)
                except (OSError,ValueError,KeyError) as exc:
                    save(dict(epoch=time.time(),error=str(exc)))
                    fault=True
                # Independent GPUQ/engine guards own shutdown. This observer
                # never detaches a process or manipulates the lease.
                try: proc.wait(timeout=1)
                except subprocess.TimeoutExpired: pass
        last=read()
        save(last)
        changed=any(a['errors']!=b['errors'] for a,b in zip(first['cards'],last['cards']))
        return proc.returncode or (75 if fault or changed or not clean(last) else 0)

if __name__=='__main__':
    sys.exit(observe(sys.argv[1],sys.argv[2:]))
