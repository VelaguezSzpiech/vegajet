#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Stage two pinned source shards for independent Q08 tensor digests.

The public revision, content ranges, and complete LFS objects are authenticated
separately. Only complete, re-read objects receive final filenames. A partial
transfer is resumable and cannot be consumed as a model.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import stat
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'overlay'))
import fetch

SOURCE=fetch.WORK/('hy41-q08-sources-'+fetch.REV)
CHUNK=32<<20

def safe_file(path):
    s=path.lstat()
    fetch.require(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.getuid()
                  and not s.st_mode&0o077,'untrusted download file')
    return s.st_size

def transfer(shard,folder,read,chunk=CHUNK):
    name=Path(shard['path']).name
    final=folder/name
    partial=folder/(name+'.partial')
    total=shard['size']
    start=time.monotonic()
    if os.path.lexists(final):
        fetch.require(safe_file(final)==total and fetch.file_sha(final)==shard['sha256'],
                      'existing source does not match pin')
        return
    if os.path.lexists(partial):
        fetch.require(safe_file(partial)<=total,'oversize partial file')
    with open(partial,'ab',buffering=0,opener=lambda p,f:os.open(p,f|os.O_NOFOLLOW,0o600)) as stream:
        at=stream.tell()
        while at<total:
            count=min(total-at,chunk)
            body=read(shard,at,count)
            fetch.require(len(body)==count and stream.write(body)==count,'short transfer')
            at+=count
            if at//(512<<20)!=(at-count)//(512<<20) or at==total or at==count:
                os.fsync(stream.fileno())
                print(name,at,total,round(time.monotonic()-start,1),flush=True)
            del body
        os.fsync(stream.fileno())
    fetch.require(safe_file(partial)==total and fetch.file_sha(partial)==shard['sha256'],
                  'LFS object hash mismatch')
    os.link(partial,final,follow_symlinks=False)
    partial.unlink()
    fetch.syncdir(folder)
    print('VERIFIED',name,shard['sha256'],flush=True)

def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--metadata',type=Path,required=True)
    parser.add_argument('--fetch',choices=[fetch.REV],required=True)
    a=parser.parse_args()
    fetch.sources(fetch.strict_json(a.metadata.read_bytes()))
    os.umask(0o077)
    fetch.require(fetch.WORK.resolve(strict=True)==fetch.WORK,'unsafe work root')
    SOURCE.mkdir(exist_ok=True,mode=0o700)
    fetch.private(SOURCE,directory=True)
    with open(SOURCE/'.lock','ab',opener=lambda p,f:os.open(p,f|os.O_NOFOLLOW,0o600)) as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        needed=0
        for shard in fetch.SHARDS:
            name=Path(shard['path']).name
            remaining=shard['size']
            for p in (SOURCE/name,SOURCE/(name+'.partial')):
                if os.path.lexists(p):
                    remaining-=safe_file(p)
                    break
            needed+=max(remaining,0)
        fetch.require(shutil.disk_usage(SOURCE).free>=needed+(20<<30),'insufficient scratch space')
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(transfer,s,SOURCE,fetch.get) for s in fetch.SHARDS]
            for job in jobs:job.result()
        print('VERIFIED two source shards',SOURCE)
if __name__=='__main__':main()
