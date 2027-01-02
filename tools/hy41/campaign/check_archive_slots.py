#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Replay the retained pair and test both widths entirely in memory. No accelerator use."""
from contextlib import contextmanager,redirect_stdout
from copy import deepcopy
from io import BytesIO,StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import stat
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
import archive_slots as archive
import check_slots_collection as pair
import check_stripes_collection as four

collector=pair.s
ROOT=collector.ROOT
PAIR_PIN='ec8a61fbda81e1ea84ba3441f40555ea26cf1a76d0c3a04d3f774abc18f0842d'
PAIR_RECEIPT='4b8fcfe5e41b2a2ad0ba85396aaa4f8b4e68d8f7960fb8f2e053e3c9bc868144'

def rejects(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,KeyError,OSError):return 1
    raise AssertionError('unsafe archive accepted')

def original():
    folder=ROOT/'slots2a1-proof1'
    doc=archive.validate(folder,PAIR_PIN)
    assert doc['receipt']==PAIR_RECEIPT and len(doc['files'])==57 and doc['slug']=='slots2a1'
    assert doc['job']=='24806ec7bcae4c339234ed543b570b00' and doc['diagnostic_only'] is True
    print('PASS retained pair',len(doc['files']),'identities, original pinned index and receipt')
    return rejects(archive.validate,folder,'0'*64)

def filesystem(scratch):
    # Only inert test bytes touch disk. All virtual run evidence stays in memory.
    count=0
    with tempfile.TemporaryDirectory(dir=scratch) as name:
        tmp=Path(name)
        payload=tmp/'inert'
        payload.write_bytes(b'no job\n')
        payload.chmod(0o400)
        assert archive.regular(payload,sealed=True)==b'no job\n'
        link=tmp/'redirect'
        link.symlink_to(payload)
        count+=rejects(archive.regular,link,True)
        hard=tmp/'other'
        hard.hardlink_to(payload)
        count+=rejects(archive.regular,hard,True)
        alias=tmp/'alias'
        alias.symlink_to(ROOT/'slots2a1-proof1')
        count+=rejects(archive.validate,alias,PAIR_PIN)
        holder=tmp/'archive'
        holder.mkdir()
        (holder/'index.json').symlink_to(ROOT/'slots2a1-proof1/index.json')
        holder.chmod(0o500)
        try:count+=rejects(archive.validate,holder,PAIR_PIN)
        finally:holder.chmod(0o700)
        other=tmp/'mutable'
        other.write_bytes(b'no job\n')
        other.chmod(0o600)
        count+=rejects(archive.regular,other,True)
        count+=rejects(archive.regular,tmp)
    return count

class MemoryFile:
    def __init__(self,parent,name):self.parent=parent;self.name=name
    def open(self,mode):
        assert mode=='xb'
        if self.exists():raise FileExistsError(self.name)
        parent,name=self.parent,self.name
        class Keep(BytesIO):
            def close(self):
                if not self.closed:parent.items[name]=self.getvalue()
                super().close()
        return Keep()
    def exists(self):return self.name in self.parent.items
    def chmod(self,mode):
        assert self.exists()
        self.parent.modes[self.name]=mode
    def __str__(self):return '<memory only>/'+self.name

class MemoryFolder:
    def __init__(self):
        self.items={};self.modes={};self.mode=None
    def __truediv__(self,key):return MemoryFile(self,key)
    def mkdir(self,mode,parents,exist_ok):
        if self.mode is not None:raise FileExistsError('memory only')
        assert mode==0o700 and not parents and not exist_ok
        self.mode=mode
    def chmod(self,v):self.mode=v
    def iterdir(self):return (self/name for name in self.items)
    def lstat(self):return SimpleNamespace(st_mode=stat.S_IFDIR|self.mode,st_dev=1,st_ino=2,st_ctime_ns=3)

def archive_cases(files,slug,report):
    assert report['status']=='BOUNDED_RAW_MATCH' and report['device_certification'] is False
    check=ROOT/(slug+'.receipt.json')
    files[check]=pair.encode(report)
    trusted=archive.sha(files[check])
    safety=ROOT/(slug+'.safety.json')
    first=json.loads(files[ROOT/(slug+'.hw.jsonl')].splitlines()[0])
    snapshot=deepcopy(first)
    del snapshot['clock']
    snapshot['epoch']-=1.0
    snapshot['monotonic_ns']-=collector.NS
    files[safety]=pair.encode(snapshot)
    card=collector.PROJECT/'CARD-LOG.tsv'
    old_read=archive.regular
    def reader(path,sealed=False):
        if isinstance(path,MemoryFile):
            assert sealed and path.parent.modes[path.name]==0o400
            return path.parent.items[path.name]
        if path in files:
            assert not sealed
            return files[path]
        return old_read(path,sealed)
    def capture(folder,pin=trusted):
        with redirect_stdout(StringIO()):
            archive.capture(ROOT,slug,pin,folder)
        digest=archive.sha(folder.items['index.json'])
        return digest,archive.validate(folder,digest)

    with patch.object(archive,'regular',reader):
        a=MemoryFolder()
        digest,index=capture(a)
        assert a.mode==0o500 and set(a.modes)==set(a.items) and set(a.modes.values())=={0o400}
        assert index['job']==report['job'] and index['slug']==slug and index['diagnostic_only'] is True
        assert index['files'][str(check)]==trusted and index['receipt']==trusted
        assert all(index['files'][k]==v for k,v in {**report['files'],**report['sources']}.items())
        assert all(index['files'][str(ROOT/slug/(label+'.ids'))]==archive.sha(files[ROOT/slug/(label+'.ids')])
                   for label in collector.variant_for(slug).CASES)
        count=rejects(capture,a)+rejects(capture,MemoryFolder(),'0'*64)+rejects(archive.validate,a,'0'*64)
        a.items['extra']=b''
        count+=rejects(archive.validate,a,digest)
        del a.items['extra']
        old=a.items.pop(trusted)
        count+=rejects(archive.validate,a,digest)
        a.items[trusted]=old+b'\n'
        count+=rejects(archive.validate,a,digest)
        a.items[trusted]=old
        assert archive.validate(a,digest)==index
        for key,value in (('slug','slots4wrong'),('job','1'*32),('diagnostic_only',False),
                          ('receipt_path',str(check)+'.other'),('receipt','0'*64)):
            changed=deepcopy(index)
            changed[key]=value
            a.items['index.json']=pair.encode(changed)
            count+=rejects(archive.validate,a,archive.sha(a.items['index.json']))
        a.items['index.json']=pair.encode(index)
        refreshed=archive.sha(a.items['index.json'])
        assert archive.validate(a,refreshed)==index

        def reject_input(path,raw):
            before=files[path]
            assert raw!=before
            target=MemoryFolder()
            files[path]=raw
            try:
                result=rejects(capture,target)
                assert target.mode is None and not target.items
                return result
            finally:files[path]=before
        stream=ROOT/slug/'server.log'
        count+=reject_input(stream,files[stream]+b'\n')
        for raw in (b'{}\n',b'{"epoch":1,"epoch":2}\n'):
            count+=reject_input(safety,raw)
        for key,value in (('epoch',first['epoch']),('epoch',snapshot['epoch']-5.0),
                          ('monotonic_ns',first['monotonic_ns']),('monotonic_ns',True),
                          ('cards',snapshot['cards'][:-1]),('cards',snapshot['cards'][::-1])):
            count+=reject_input(safety,pair.encode(dict(snapshot,**{key:value})))
        for key,value in (('uid','wrong'),('sclk',1710),('mclk',1139),('watts',199.0),
                          ('mem_mC',56001),('junction_mC',78000),('mem_mC',True)):
            changed=deepcopy(snapshot)
            changed['cards'][-1][key]=value
            count+=reject_input(safety,pair.encode(changed))
        for key in ('ce','de','ue'):
            changed=deepcopy(snapshot)
            changed['cards'][-1]['errors']['umc'][key]+=1
            count+=reject_input(safety,pair.encode(changed))
        fields=files[card].decode().rstrip('\n').split('\t')
        assert len(fields)==9
        for i,bad in enumerate(('bad date','other','slots4wrong','cards=0','rc=1','x','peak missing',
                                '/wrong.log','sec=999999')):
            edited=fields.copy()
            edited[i]=bad
            count+=reject_input(card,('\t'.join(edited)+'\n').encode())
        count+=reject_input(card,files[card]*2)
        for sep in (b'',b'\r',b'\r\n',b'\v',b'\f',b'\xe2\x80\xa8'):
            count+=reject_input(card,files[card][:-1]+sep)
        count+=reject_input(card,files[card]+files[card][:-1])
        assert capture(MemoryFolder())==(digest,index)
        print('PASS',slug,'archive',len(index['files']),'identities,',count,'corruptions rejected')
        return count

def fixtures():
    class Complete(Exception):pass
    base=pair.virtual
    oldcollect=collector.collect
    results=[]
    @contextmanager
    def observe(files,job,out=pair.OUT):
        # The existing collection fixtures supply a simulated grant and virtual files.
        # Intercept the first successful result only. Never invoke a live launcher.
        with base(files,job,out):
            def checked(slug,*args,**kw):
                report=oldcollect(slug,*args,**kw)
                results.append(archive_cases(files,slug,report))
                raise Complete
            with patch.object(collector,'collect',checked):
                yield
    for trigger in (pair.main,four.main):
        with patch.object(pair,'virtual',observe):
            try:trigger()
            except Complete:pass
            else:raise AssertionError('missing archive hook')
    assert len(results)==2
    return sum(results)

def main():
    if not __debug__:raise SystemExit('assertions required')
    count=original()+filesystem(Path(os.environ.get('TMPDIR') or ROOT))+fixtures()
    print('PASS',count,'negative archive checks. No device, queue or persisted synthetic observations.')

if __name__=='__main__':main()
