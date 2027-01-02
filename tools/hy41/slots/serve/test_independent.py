#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only native pipe contract. These tests never launch a service or model."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import sys
import time
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import independent as engine

class Host:
    def __init__(self):
        self.signals = []
    def poll(self):
        return None
    def send_signal(self, sig):
        self.signals.append(sig)

class ClientFrames:
    """CPU peer records only the tags delivered on complete commands."""
    def __init__(self, src, dst):
        self.src, self.dst=src, dst
        self.tags={}
        self.prefix=b''
    def fileno(self):
        return self.src.fileno()
    def read(self,n):
        data=self.src.read(n)
        self.prefix+=data
        return data
    def readline(self):
        data=self.prefix+self.src.readline()
        self.prefix=b''
        line,tag=data.removesuffix(b'\n').rsplit(b' ',1)
        if not engine.re.fullmatch(rb'[a-f0-9]{32}',tag) or not data.endswith(b'\n'):
            raise RuntimeError('missing atomic command receipt')
        verb,key=line.decode().split(' ',2)[:2]
        self.tags[verb,key]=tag.decode()
        return line+b'\n'
    def reply(self, msg):
        def append(line):
            w=line.split()
            return (line+' '+self.tags.get(('GEN',w[1]),'0'*32)+
                    (' '+self.tags['STOP',w[1]] if w[0]=='END' and w[2]=='cancelled' else ''))
        return ''.join(append(line)+'\n' for line in msg.splitlines()).encode()

@contextmanager
def pair(width, ready=True):
    ci,co = os.pipe()
    si,so = os.pipe()
    mux = engine.IndependentPipe(width, 8099)
    with os.fdopen(ci,'rb') as commands, os.fdopen(co,'wb',0) as writer, \
         os.fdopen(si,'rb') as reader, os.fdopen(so,'wb',0) as responses:
        mux.attach(Host(),writer,reader)
        try:
            if ready:
                responses.write(f'READY 262144 {width}\n'.encode())
                deadline = time.monotonic()+3
                while not mux.context and time.monotonic()<deadline:
                    time.sleep(.001)
                if mux.context != engine.CONTEXT:
                    raise RuntimeError('failed mock readiness')
            peer=ClientFrames(commands,responses)
            responses.frames=peer
            yield mux,peer,responses
        finally:
            responses.close()
            mux._listener.join(3)
            if mux._listener.is_alive():
                raise RuntimeError('reader did not drain')

def consume(mux, n, token, info):
    frames=list(mux.ask([token]*n,12,False,' off',timings=info))
    return [w for w in frames if w[0]!='WAIT']

def respond(dst, msg):
    dst.write(dst.frames.reply(msg))

def reads(key, n=2049):
    return [f'READ {key} {min(i,n)} {n} 1.314' for i in range(128,n+128,128)]

def begin(key, n=2049, ms=32):
    return '\n'.join(reads(key,n)+[f'START {key} 0 {ms} miss'])

class PipeTests(unittest.TestCase):
    def test_interleave(self):
        for width,n in ((2,2049),(4,258048)):
            with self.subTest(width=width), pair(width) as (mux,source,sink), ThreadPoolExecutor(width) as pool:
                info=[{} for _ in range(width)]
                tasks=[pool.submit(consume,mux,n,120800+i,info[i]) for i in range(width)]
                keys={}
                for i in range(width):
                    values=source.readline().decode('ascii').rstrip('\n').split(' ')
                    self.assertEqual(values[:6],['GEN',str(engine.FIRST+i),'12','0','120025,120000',str(n)])
                    self.assertEqual(len(values),n+7)
                    t=values[6]
                    self.assertEqual(set(values[6:-1]),{t})
                    self.assertEqual(values[-1],'off')
                    keys[values[1]]=int(t)-120800
                self.assertEqual(mux.inflight(),width)
                for k in reversed(keys):
                    respond(sink, begin(k,n,4314))
                for t in range(12):
                    for k,i in reversed(keys.items()):
                        respond(sink, f'TOK {k} {100*i+t}')
                for k in keys:
                    respond(sink, f'END {k} length 11 0 0 149.521')
                for i,future in enumerate(tasks):
                    rows=future.result(timeout=3)
                    self.assertEqual(len(rows),(n+127)//128+14)
                    self.assertTrue(all(w[1]==info[i]['native_request'] for w in rows))
                    self.assertEqual([int(w[2]) for w in rows if w[0]=='TOK'],list(range(100*i,100*i+12)))
                    self.assertGreaterEqual(info[i]['queue_ms'],0)
                self.assertFalse(mux._jobs or mux.waiting or mux.inflight() or mux.p.signals)

    def test_cancel_drain_and_reuse(self):
        def client(mux):
            it=mux.ask([31]*2049,12,False,' off')
            for row in it:
                if row[0]=='TOK':
                    it.close()
                    return row
        with pair(2) as (mux,source,sink), ThreadPoolExecutor(2) as pool:
            abandoned=pool.submit(client,mux)
            k=source.readline().decode().split()[1]
            respond(sink,begin(k,ms=291))
            respond(sink,f'TOK {k} 18')
            self.assertEqual(source.readline().decode(),f'STOP {k}\n')
            clean=pool.submit(consume,mux,2049,32,{})
            k2=source.readline().decode().split()[1]
            self.assertEqual(int(k2),int(k)+1)
            respond(sink,begin(k2,ms=190))
            respond(sink,f'TOK {k2} 19')
            respond(sink,f'END {k} cancelled 0 0 0 0')
            respond(sink,f'TOK {k2} 120025')
            respond(sink,f'END {k2} stop 1 0 0 10.1')
            self.assertEqual(abandoned.result(timeout=3)[2],'18')
            self.assertEqual([w[2] for w in clean.result(timeout=3) if w[0]!='READ'],['0','19','120025','stop'])
            self.assertFalse(mux._jobs or mux.waiting or mux.gone.is_set() or mux.p.signals)

    def test_invalid_frame_poisons_all(self):
        for bad in (b'\n',b'READY 262144 4\n',b'TOK 1 19\n',b'?\n',b'x'*514+b'\n',
                    b'END 100000000000 stop 0 0 0 0\n',b'READ 100000000000 4 2049 1\n'):
            with self.subTest(bad=bad[:20]),pair(2) as (mux,source,sink),ThreadPoolExecutor(2) as pool:
                tasks=[pool.submit(consume,mux,2049,k,{}) for k in (21,22)]
                for _ in tasks:self.assertTrue(source.readline().startswith(b'GEN '))
                sink.write(bad)
                for t in tasks:
                    self.assertEqual(t.result(timeout=3)[-1][2],'gone')
                mux._listener.join(1)
                self.assertEqual(mux.p.signals,[signal.SIGINT])
                self.assertFalse(mux._jobs or mux.waiting)
                with self.assertRaises(RuntimeError):consume(mux,2049,50,{})
                self.assertEqual(mux.waiting,0)

    def test_no_submission(self):
        with pair(2) as (mux,source,sink):
            for ids,budget,drafts,policy in (([0]*2048,12,False,' off'),([1]*258049,12,False,' off'),
                ([1]*3000,13,False,' off'),([1]*3000,12,True,' off'),([1]*3000,12,False,' ram:30'),
                ([False]*3000,12,False,' off'),([120832]*2049,12,False,' off')):
                with self.assertRaises(RuntimeError):list(mux.ask(ids,budget,drafts,policy))
            def disconnect():
                raise BrokenPipeError()
            with self.assertRaises(BrokenPipeError):
                list(mux.ask([100]*2050,12,False,' off',disconnect))
            self.assertFalse(mux.waiting or mux._jobs)
            self.assertEqual(mux._next,engine.FIRST)
            self.assertFalse(engine.select.select([source],[],[],0)[0])

    def test_pipe_timeout(self):
        with pair(2) as (mux,source,sink),patch.object(engine,'SEND_TIMEOUT',.04):
            with self.assertRaisesRegex(RuntimeError,'timeout'):consume(mux,258048,110110,{})
            self.assertTrue(mux.gone.is_set())
            self.assertFalse(mux._jobs or mux.waiting)
            self.assertEqual(mux.p.signals,[signal.SIGINT])

    def test_terminal_validation(self):
        k=str(engine.FIRST)
        start=f'START {k} 0 421 miss'
        token=f'TOK {k} 18'
        stop=f'TOK {k} 120000'
        read=f'READ {k} 128 2049 1'
        for legal,bad in [
            ([],token), ([],f'READ {k} 128 2048 1'),([read],read),
            ([],start),([read],start),([],f'READ {k} 256 2049 1'),
            (reads(k),f'START {k} 0 0 miss'),
            ([start,stop],f'END {k} stop 0 0 0 31'),
            ([read],f'READ {k} 256 2049 0'),([start],read),([start],start),
            ([start],f'TOK {k} 120832'),([start],f'TOK {k} 1 2'),([start,stop],token),
            ([start,token],f'END {k} length 0 0 0 0'),([start,token],f'END {k} stop 0 0 0 0'),
            ([start,token,stop],f'END {k} stop 1 0 0 nan'),
            ([start,token,stop],f'END {k} stop 1 0 0 0'),
            ([start,stop],f'END {k} stop 1 0 0 1'),([start,stop],f'END {k} stop 0 2 0 1'),
            ([],f'END {k} cancelled 0 0 0 0'),([start],f'END {k} rejected 0 0 0 0'),
            ([],f'START {k} 0 4 live'),([],f'START {k} 128 4 miss'),
            ([start]+[token]*12,token),([start,stop,f'END {k} stop 0 0 0 0'],token)
        ]:
            with self.subTest(line=bad):
                job=engine.Mailbox(k,2049,12)
                if legal and legal[0] == start:
                    for line in reads(k):job.receive(line.split())
                for line in legal:job.receive(line.split())
                with self.assertRaises(RuntimeError):job.receive(bad.split())

    def test_premature_reply_poison(self):
        with pair(2) as (mux,source,sink),ThreadPoolExecutor(1) as pool:
            fcntl.fcntl(source,fcntl.F_SETPIPE_SZ,4096)
            job=pool.submit(consume,mux,258048,120831,{})
            k=source.read(64).decode().split()[1]
            respond(sink,f'START {k} 0 1 miss')
            self.assertTrue(mux.gone.wait(1))
            with self.assertRaises(RuntimeError):job.result(timeout=2)
            self.assertFalse(mux._jobs)

    def test_terminal_does_not_wait_for_another_writer(self):
        with pair(2) as (mux,source,sink),ThreadPoolExecutor(3) as pool:
            info={}
            first=mux.ask([42]*2049,12,False,' off',timings=info)
            waiting=pool.submit(next,first)
            k=source.readline().decode().split()[1]
            respond(sink,begin(k,ms=2)+f'\nTOK {k} 93\nTOK {k} 120025\nEND {k} stop 1 0 0 8')
            self.assertEqual(waiting.result(timeout=2)[0],'READ')
            fcntl.fcntl(source,fcntl.F_SETPIPE_SZ,4096)
            blocked=pool.submit(consume,mux,258048,120831,{})
            k2=source.read(64).decode().split()[1]
            try:
                self.assertTrue(mux._write.locked())
                pool.submit(first.close).result(timeout=.35)
                self.assertEqual(info['discarded'],2)
                self.assertFalse(blocked.done())
            finally:
                source.readline()
                respond(sink,begin(k2,258048,43)+f'\nTOK {k2} 120025\nEND {k2} stop 0 0 0 0')
            self.assertEqual(blocked.result(timeout=2)[-1][2],'stop')

    def test_fragment_before_submission(self):
        # A partial record belongs to the command epoch at its first byte,
        # even if the rest arrives after the next job was completely sent.
        with pair(2) as (mux,source,sink), ThreadPoolExecutor(2) as pool:
            a=pool.submit(consume,mux,2049,43,{})
            ka=source.readline().decode().split()[1]
            sink.write(source.reply(begin(ka)+f'\nTOK {ka} 120025\nEND {ka} stop 0 0 0 0')+b'REA')
            self.assertEqual(a.result(timeout=2)[-1][2],'stop')
            b=pool.submit(consume,mux,2049,44,{})
            kb=source.readline().decode().split()[1]
            sink.write(source.reply(begin(kb)+f'\nTOK {kb} 120025\nEND {kb} stop 0 0 0 0')[3:])
            self.assertEqual(b.result(timeout=2)[-1][2],'gone')
            self.assertTrue(mux.gone.is_set())

    def test_coalesced_before_submission(self):
        with pair(2) as (mux,source,sink), ThreadPoolExecutor(2) as pool:
            fcntl.fcntl(source,fcntl.F_SETPIPE_SZ,4096)
            a=pool.submit(consume,mux,2049,14,{})
            ka=source.readline().decode().split()[1]
            b=pool.submit(consume,mux,258048,120831,{})
            kb=source.read(64).decode().split()[1]
            respond(sink,begin(ka)+f'\nTOK {ka} 120025\nEND {ka} stop 0 0 0 0\nREAD {kb} 128 258048 1')
            self.assertTrue(mux.gone.wait(1))
            self.assertEqual(a.result(timeout=2)[-1][2],'stop')
            with self.assertRaises(RuntimeError): b.result(timeout=2)

    def test_terminal_while_stop_waits_for_space(self):
        with pair(2) as (mux,source,sink), ThreadPoolExecutor(3) as pool, \
             patch.object(engine,'SEND_TIMEOUT',.90):
            fcntl.fcntl(source,fcntl.F_SETPIPE_SZ,8192)
            first=mux.ask([42]*2049,12,False,' off')
            waiting=pool.submit(next,first)
            k=source.readline().decode().split()[1]
            respond(sink,begin(k))
            self.assertEqual(waiting.result(timeout=2)[0],'READ')
            info={}
            b=pool.submit(consume,mux,2049,2,info)
            due=time.monotonic()+1
            while not info and time.monotonic()<due: time.sleep(.002)
            self.assertIn('native_request',info)
            self.assertFalse(engine.select.select([],[mux.to],[],0)[1])
            cancel=pool.submit(first.close)
            try:
                due=time.monotonic()+.2
                while not mux._write.locked() and time.monotonic()<due: time.sleep(.002)
                self.assertTrue(mux._write.locked())
                respond(sink,f'TOK {k} 120025\nEND {k} stop 0 0 0 0')
                cancel.result(timeout=.35)
                self.assertFalse(mux.p.signals or mux.gone.is_set())
            finally:
                k2=source.readline().decode().split()[1]
                respond(sink,begin(k2)+f'\nTOK {k2} 120025\nEND {k2} stop 0 0 0 0')
            self.assertEqual(b.result(timeout=2)[-1][2],'stop')

    def test_cancel_after_final(self):
        for n,t in ((1,120025),(12,17)):
            job=engine.Mailbox(str(engine.FIRST),2049,12,started=True,stopping=True)
            for _ in range(n):job.receive(['TOK',job.key,str(t)])
            with self.assertRaises(RuntimeError):
                job.receive(['END',job.key,'cancelled',str(n-1),'0','0','1'])

    def test_bad_receipts(self):
        for field in ('GEN','STOP'):
            with self.subTest(field=field), pair(2) as (mux,source,sink), ThreadPoolExecutor(1) as pool:
                it=mux.ask([42]*2049,12,False,' off')
                pending=pool.submit(next,it)
                k=source.readline().decode().split()[1]
                if field=='GEN':
                    source.tags[field,k]='0'*32
                    respond(sink,begin(k))
                    self.assertEqual(pending.result(timeout=2)[2],'gone')
                    it.close()
                else:
                    respond(sink,begin(k))
                    self.assertEqual(pending.result(timeout=2)[0],'READ')
                    close=pool.submit(it.close)
                    self.assertEqual(source.readline().decode(),f'STOP {k}\n')
                    self.assertNotEqual(source.tags[field,k],source.tags['GEN',k])
                    source.tags[field,k]=source.tags['GEN',k]
                    respond(sink,f'END {k} cancelled 0 0 0 0')
                    close.result(timeout=2)
                self.assertTrue(mux.gone.wait(1))

    def test_wrong_reply_during_atomic_trailer(self):
        # A faulty reader has the command prefix, including the real ID,
        # before the write carrying the last prompt fields and receipt key.
        with pair(2) as (mux,source,sink), ThreadPoolExecutor(1) as pool:
            real=engine.os.write
            observed=[]
            def at_write(fd,data):
                if fd==mux.to.fileno() and bytes(data).endswith(b'\n'):
                    prefix=source.read(64).decode().split()
                    key=prefix[1]
                    observed.append(len(data))
                    respond(sink,begin(key)+f'\nTOK {key} 120025\nEND {key} stop 0 0 0 0')
                return real(fd,data)
            with patch.object(engine.os,'write',side_effect=at_write):
                result=pool.submit(consume,mux,2049,3,{}).result(timeout=2)
            self.assertEqual(observed,[os.fpathconf(mux.to.fileno(),'PC_PIPE_BUF')])
            self.assertEqual(result[-1][2],'gone')
            self.assertTrue(mux.gone.is_set())

if __name__=='__main__':unittest.main()
