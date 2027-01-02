"""Run from the isolated campaign overlay build directory; no sockets or real weights."""
from email.message import Message
from io import BytesIO, StringIO
from contextlib import ExitStack
from copy import deepcopy
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request
import fetch as f


class Body(BytesIO):
    def __init__(self, data=b'abc'):
        super().__init__(data)
        self.status = 206
        self.headers = Message()
        self.headers['Content-Length'] = '3'
        self.headers['Content-Range'] = 'bytes 4-6/7'


class Controls(unittest.TestCase):
    def test_source_pins(self):
        data = (Path.cwd().parent/'upstream/overlay.json').read_bytes()
        m = f.strict_json(data)
        f.sources(m)
        for path in f.SHARDS:
            for field in ('size','sha256','lfs_size','duplicate','removed'):
                bad = deepcopy(m)
                item, = (x for x in bad['siblings'] if x['rfilename']==path['path'])
                if field=='size':
                    item['size'] = float(item['size'])
                elif field=='sha256':
                    item['lfs']['sha256'] = '0'*64
                elif field=='lfs_size':
                    item['lfs']['size'] += 1
                elif field=='duplicate':
                    bad['siblings'].append(item)
                else:
                    bad['siblings'].remove(item)
                with self.assertRaises(ValueError):
                    f.sources(bad)
        for key in ('id','modelId','sha'):
            with self.assertRaises(ValueError):
                f.sources({**m,key:'main'})
        with self.assertRaises(ValueError):
            f.strict_json(b'{"sha":"bad","sha":"ok"}')

    def test_http(self):
        self.assertEqual(f.response(Body(),4,3,7),b'abc')
        for k, v in [('Content-Length','4'),('Content-Range','bytes 3-5/7'),
                     ('Content-Range','bytes 4-6/9'),('Content-Encoding','gzip'),
                     ('Transfer-Encoding','chunked')]:
            b = Body()
            del b.headers[k]
            b.headers[k] = v
            with self.assertRaises(ValueError):
                f.response(b,4,3,7)
        b = Body()
        b.headers['Content-Length'] = '3'
        with self.assertRaises(ValueError):
            f.response(b,4,3,7)
        for status in (200, 416):
            b = Body()
            b.status = status
            with self.assertRaises(ValueError):
                f.response(b,4,3,7)
        with self.assertRaises(f.http.client.IncompleteRead):
            f.response(Body(b'a'),4,3,7)
        with self.assertRaises(ValueError):
            f.response(Body(b'abcd'),4,3,7)

    def test_redirect(self):
        s = f.SHARDS[0]
        req = Request('https://huggingface.co/test',headers={'Range':'bytes=1-2'})
        def redirect(url, **changes):
            h = Message()
            for k,v in {'X-Linked-Size':str(s['size']), 'X-Linked-Etag':s['sha256'],
                        'X-Repo-Commit':f.REV, **changes}.items():
                h[k] = v
            return f.Linked(s).redirect_request(req,None,302,'',h,url)
        url = 'https://cas-bridge.xethub.hf.co/data'
        self.assertEqual(redirect(url).get_header('Range'),'bytes=1-2')
        for k in ('X-Linked-Size','X-Linked-Etag','X-Repo-Commit'):
            with self.assertRaises(ValueError):
                redirect(url,**{k:'old'})
        for bad in ['http://cdn.hf.co/a','https://bad.example/a','https://cdn.hf.co:445/a',
                    'https://:password@cdn.hf.co/a','https://cdn.hf.co.example/a']:
            with self.assertRaises(ValueError):
                redirect(bad)

    def test_pinned_request(self):
        s = dict(f.SHARDS[0],size=7)
        with patch.object(f.request,'build_opener') as builder:
            def open_mock(req,timeout):
                self.assertEqual(req.full_url,f'https://huggingface.co/{f.REPO}/resolve/{f.REV}/{s["path"]}')
                self.assertEqual(req.get_header('Range'),'bytes=4-6')
                self.assertEqual(req.get_header('Accept-encoding'),'identity')
                return Body()
            builder.return_value.open.side_effect = open_mock
            with self.assertRaisesRegex(ValueError,'missing pinned'):
                f.get(s,4,3)
            def linked(req,timeout):
                builder.call_args.args[0].checked = True
                return open_mock(req,timeout)
            builder.return_value.open.side_effect = linked
            self.assertEqual(f.get(s,4,3),b'abc')
        for start,count in [(-1,1),(0,0),(0,True),(0,1.0),(7,1),(0,(32<<20)+1)]:
            with self.assertRaises(ValueError):
                f.get({'size':7},start,count,lambda *_: self.fail('unexpected transport'))
        for body in (b'ab',b'abcd'):
            with self.assertRaises(ValueError):
                f.get(s,4,3,lambda *_:body)

    def test_retries(self):
        delays = []
        def flaky(*args):
            if len(delays)<2:
                raise TimeoutError()
            return b'abc'
        self.assertEqual(f.get({'size':7},4,3,flaky,delays.append),b'abc')
        self.assertEqual(delays,[1,2])
        delays.clear()
        with self.assertRaises(TimeoutError):
            f.get({'size':7},4,3,lambda *_: (_ for _ in ()).throw(TimeoutError()),delays.append)
        self.assertEqual(delays,[1,2,4,8])
        with self.assertRaises(ValueError):
            f.get({'size':7},5,3,flaky,delays.append)

    def test_resume_and_disk(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            d = Path(tmp)
            old = d/'historical'
            old.write_bytes(b'AB')
            rows = [dict(name='a',base=100,offset=0,size=1,prefix=1,legacy=0,prefix_sha256=f.sha(b'A'),source=9,shard=1),
                    dict(name='b',base=200,offset=1,size=3,prefix=1,legacy=1,prefix_sha256=f.sha(b'B'),source=30,shard=2)]
            pins = {'a':f.sha(b'A'),'b':f.sha(b'BCD')}
            data = f.canonical(dict(revision=f.REV,shards=f.SHARDS,tensors=pins))
            self.assertEqual(f.read_pins(data,f.sha(data),rows),pins)
            for bad in (data.replace(f.REV.encode(),b'main'),data.replace(b'"a":',b'"z":')):
                with self.assertRaises(ValueError):
                    f.read_pins(bad,f.sha(bad),rows)
            with self.assertRaises(ValueError):
                f.read_pins(data,'0'*64,rows)
            def fetch(s,start,count):
                self.assertEqual((s,start,count),(f.SHARDS[1],31,2))
                return b'CD'
            b = d/'overlay.bin'
            b.write_bytes(b'ABx')
            b.chmod(0o600)
            with self.assertRaises(ValueError):
                f.assemble(d,rows,pins,old,lambda *_: b'CC')
            self.assertEqual(b.read_bytes(),b'A')
            table,digest = f.assemble(d,rows,pins,old,fetch)
            self.assertEqual((table,digest),f.assemble(d,rows,pins,old,None))
            self.assertEqual(digest,f.sha(b'ABCD'))
            for bad in (b'ABCDx',b'ABCC',b'Z'):
                b.write_bytes(bad)
                with self.assertRaises(ValueError):
                    f.assemble(d,rows,pins,old,fetch)
            b.unlink()
            b.symlink_to(old.resolve())
            with self.assertRaises(ValueError):
                f.assemble(d,rows,pins,old,fetch)
            self.assertEqual(old.read_bytes(),b'AB')
            a,c = d/'a', d/'c'
            a.mkdir()
            c.mkdir()
            with self.assertRaises(FileExistsError):
                f.publish(a,c)
            c.rmdir()
            f.publish(a,c)
            self.assertTrue(c.is_dir())

    def test_local_shard_binding(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            p = Path(tmp)/'fake'
            p.write_bytes(b'xxABCDzzz')
            r = dict(name='a',shard=1,source=2,size=4,prefix=1,prefix_sha256=f.sha(b'A'))
            with patch.object(f,'SHARDS',[dict(path='fake',size=9,sha256=f.file_sha(p))]):
                data = f.local_pins(p.parent,[r])
                self.assertEqual(f.read_pins(data,f.sha(data),[r]),{'a':f.sha(b'ABCD')})
                with f.verified_inputs(p.parent,[r]) as (_,read,stable):
                    with patch.object(os,'pread',return_value=b''):
                        with self.assertRaisesRegex(ValueError,'short local slice'):
                            read(f.SHARDS[0],2,4)
                    replacement = p.parent/'replacement'
                    replacement.write_bytes(p.read_bytes())
                    replacement.replace(p)
                    with self.assertRaisesRegex(ValueError,'source changed'):
                        stable()
                for bad in (dict(r,prefix_sha256='0'*64),dict(r,source=6),dict(r,shard=2)):
                    with self.assertRaises(ValueError):
                        f.local_pins(p.parent,[bad])
                p.write_bytes(b'xxABCDzzy')
                with self.assertRaises(ValueError):
                    f.local_pins(p.parent,[r])

    def test_local_assembly(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir='.'))).resolve()
            src, old, base = root/'sources', root/'historical', root/'base'
            src.mkdir()
            old.mkdir()
            base.write_bytes(b'base')
            (src/'.lock').touch()
            paths = [src/'one.gguf', src/'two.gguf']
            header = bytes(24 << 20)
            payloads = [bytearray(b'gap'), bytearray(b'gap')]
            rows, legacy, expected = [], bytearray(), bytearray()
            # 84 multi-plane rows with scaled-down planes, interleaved by source,
            # plus one already complete row. Include authenticated non-tensor bytes.
            for i in range(85):
                j = i % 2
                heads = 1 if i == 84 else 32 if i < 24 else 64
                data = b''.join(bytes([i, k]) for k in range(heads))
                rows.append(dict(name=str(i), base=100+len(expected), offset=len(expected),
                                 size=len(data), prefix=2, legacy=len(legacy), shard=j+1,
                                 prefix_sha256=f.sha(data[:2]), source=len(header)+len(payloads[j])))
                payloads[j].extend(data+b'gap')
                legacy.extend(data[:2])
                expected.extend(data)
            (old/'overlay.bin').write_bytes(legacy)
            shards = []
            for path, body in zip(paths, payloads):
                with path.open('wb') as out:
                    out.seek(len(header))
                    out.write(body)
                shards.append(dict(path='pack/'+path.name, size=path.stat().st_size,
                                   header_sha256=f.sha(header), sha256=f.file_sha(path)))
            stack.enter_context(patch.multiple(f, WORK=root, OLD=old, BASE=base, BASE_SHA=f.file_sha(base),
                                               SHARDS=shards, layout=lambda:rows, verify_old=lambda _:None))
            http = stack.enter_context(patch.object(f, 'get', side_effect=AssertionError('HTTP')))
            meta = '../upstream/overlay.json'
            local = [meta,'--assemble-local',str(src)]
            args = local+['--revision',f.REV]
            manifest = f.main([meta,'--local-shards',str(src)])
            pinfile = root/'pins'
            pinfile.write_bytes(manifest)
            opts = ['--pins',str(pinfile),'--pins-sha256',f.sha(manifest)]
            final, part = root/f.DEST, root/('.'+f.DEST+'.partial')
            for bad in (local, local+['--revision','main'], args+['--download-revision',f.REV],
                        args+['--verify-staged'], [meta,'--verify-staged','--revision',f.REV]):
                with patch('sys.stderr',StringIO()), self.assertRaises(SystemExit):
                    f.main(bad+opts)
            for bad in ([],opts[:2],opts[:-1]+['0'*64]):
                with self.assertRaises(ValueError):
                    f.main(args+bad)
            doc = f.strict_json(manifest)
            doc['tensors']['0'] = '0'*64
            pinfile.write_bytes(f.canonical(doc))
            with self.assertRaisesRegex(ValueError,'local tensor manifest mismatch'):
                f.main(args+opts[:-1]+[f.file_sha(pinfile)])
            pinfile.write_bytes(manifest)
            with (src/'.lock').open('rb') as lock:
                f.fcntl.flock(lock,f.fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    f.main(args+opts)
            path = paths[1]
            partial = path.rename(src/(path.name+'.partial'))
            with self.assertRaisesRegex(ValueError,'unfinished'):
                f.main(args+opts)
            saved = partial.rename(src/'saved')
            with self.assertRaises(FileNotFoundError):
                f.main(args+opts)
            path.symlink_to(saved)
            with self.assertRaises(OSError):
                f.main(args+opts)
            path.unlink()
            path.hardlink_to(saved)
            with self.assertRaisesRegex(ValueError,'unsafe source'):
                f.main(args+opts)
            path.unlink()
            saved.rename(path)
            with path.open('ab') as out:
                out.write(b'!')
            with self.assertRaisesRegex(ValueError,'extent'):
                f.main(args+opts)
            with path.open('r+b') as out:
                out.truncate(shards[1]['size'])
                out.seek(-1,2)
                out.write(b'!')
            with self.assertRaisesRegex(ValueError,'source SHA-256'):
                f.main(args+opts)
            with path.open('r+b') as out:
                out.seek(-1,2)
                out.write(b'p')
            self.assertFalse(part.exists())
            before = {p:p.stat().st_mtime_ns for p in src.iterdir()}
            with patch.object(os,'pread',return_value=bytes([1])*len(header)), self.assertRaisesRegex(
                    ValueError,'local header mismatch'):
                f.main(args+opts)
            pread = os.pread
            def corrupt(fd,n,at):
                return pread(fd,n,at) if not at else bytes(n)
            with patch.object(os,'pread',side_effect=corrupt), self.assertRaisesRegex(ValueError,'payload mismatch'):
                f.main(args+opts)
            self.assertFalse(final.exists())
            with patch.object(os,'pread',wraps=pread) as reads:
                receipt = f.main(args+opts)
                self.assertEqual([(a.args[2],a.args[1]) for a in reads.call_args_list],
                                 [(0,len(header))]*2+[(r['source']+2,r['size']-2) for r in rows[:-1]])
            self.assertEqual((final/'overlay.bin').read_bytes(), expected)
            self.assertEqual(f.main([meta,'--verify-staged']+opts),receipt)
            self.assertFalse(f.strict_json(receipt)['promoted'])
            self.assertEqual({p:p.stat().st_mtime_ns for p in src.iterdir()},before)
            self.assertEqual([f.file_sha(p) for p in paths],[s['sha256'] for s in shards])
            http.assert_not_called()
            print('local: 2 sparse fixtures, 84 suffixes, 4608 scaled heads + 1 complete row, no HTTP')

    def test_publication_and_restore(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir='.'))).resolve()
            old = root/'historical'
            old.mkdir()
            (old/'overlay.bin').write_bytes(b'A')
            base = root/'base'
            base.write_bytes(b'base')
            header = b'h'*(24<<20)
            (root/'test').write_bytes(header+b'ABCD')
            shard = dict(path='test',size=len(header)+4,header_sha256=f.sha(header),sha256=f.file_sha(root/'test'))
            rows = [dict(name='a',base=100,offset=0,size=4,prefix=1,legacy=0,
                         prefix_sha256=f.sha(b'A'),source=len(header),shard=1)]
            pins = {'a':f.sha(b'ABCD')}
            stack.enter_context(patch.multiple(f,WORK=root,OLD=old,BASE=base,BASE_SHA=f.file_sha(base),
                                               SHARDS=[shard],layout=lambda:rows,verify_old=lambda _:None))
            get = stack.enter_context(patch.object(f,'get'))
            meta = '../upstream/overlay.json'
            manifest = f.main([meta,'--local-shards',str(root)])
            digest = f.sha(manifest)
            (root/'pins').write_bytes(manifest)
            options = ['--pins',str(root/'pins'),'--pins-sha256',digest]
            download = [meta,'--download-revision',f.REV]
            with self.assertRaisesRegex(ValueError,'independent tensor hashes'):
                f.main(download)
            with self.assertRaisesRegex(ValueError,'untrusted tensor manifest'):
                f.main(download+options[:-1]+['0'*64])
            get.assert_not_called()
            final = root/f.DEST
            part = root/('.'+f.DEST+'.partial')
            get.return_value = b'wrong header'
            with self.assertRaisesRegex(ValueError,'remote header'):
                f.repair(rows,pins,digest)
            self.assertFalse(final.exists())
            with self.assertRaisesRegex(ValueError,'stale resume'):
                f.repair(rows,pins,'0'*64)
            get.side_effect = [header,b'BAD']
            with self.assertRaisesRegex(ValueError,'payload mismatch'):
                f.repair(rows,pins,digest)
            self.assertFalse(final.exists())
            self.assertEqual((part/'overlay.bin').stat().st_size,0)
            get.side_effect = [header,b'BCD']
            receipt = f.main(download+options)
            get.assert_called_with(shard,len(header)+1,3)
            self.assertFalse(part.exists())
            self.assertEqual(f.main([meta,'--verify-staged']+options),receipt)
            with self.assertRaisesRegex(ValueError,'destination exists'):
                f.repair(rows,pins,digest)
            for name in ('overlay.bin','overlay.tsv','receipt.json','identity.json'):
                path = final/name
                good = path.read_bytes()
                path.write_bytes(good[:-1])
                with self.assertRaises(ValueError):
                    f.verify_staged(rows,pins,digest)
                self.assertEqual(path.read_bytes(),good[:-1])
                path.write_bytes(good)
            self.assertEqual((old/'overlay.bin').read_bytes(),b'A')
            self.assertEqual(base.read_bytes(),b'base')

    def test_all_head_ranges(self):
        # Replay every real suffix address, with deterministic non-model bytes.
        # Rebase destinations into small independent files for the fixture-only loader.
        audit = f.strict_json(Path('verified.json').read_bytes())
        self.assertTrue(audit['historical_bytes_verified'])
        rows = [r for r in audit['rows'] if r['size'] != r['prefix']]
        expected_ranges = {}
        for h in audit['heads']:
            if not h['historical']:
                expected_ranges.setdefault(h['name'],[]).append(h)
        seen = transferred = 0
        for i in range(0,len(rows),4):
            with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
                d = Path(tmp)
                base,old = d/'base',d/'old'
                plans,pins,bodies,expected = [],{},{},[]
                offset = 0
                with old.open('wb') as out:
                    for row in rows[i:i+4]:
                        name = row['name']
                        heads = expected_ranges[name]
                        unit = row['prefix']
                        planes = []
                        for j in range(row['shape'][2]):
                            tag = bytes.fromhex(f.sha(f'{name}:{j}'.encode()))
                            plane = tag*(unit//len(tag))
                            expected.append(f.sha(plane))
                            planes.append(plane)
                        self.assertEqual(len(heads),len(planes)-1)
                        for j,h in enumerate(heads,1):
                            self.assertEqual((h['head'],h['source'],h['shard'],h['size']),
                                             (j,row['source']+j*unit,row['shard'],unit))
                        plans.append(dict(row,base=offset+4128,offset=offset,legacy=out.tell(),
                                          prefix_sha256=f.sha(planes[0])))
                        out.write(planes[0])
                        pins[name] = f.sha(b''.join(planes))
                        bodies[heads[0]['shard'],heads[0]['source']] = b''.join(planes[1:])
                        offset += row['size']
                with base.open('wb') as out:
                    out.truncate(offset+8192)
                (d/'overlay.bin').touch(mode=0o600)
                def transport(s,start,count):
                    nonlocal transferred
                    body = bodies.pop((f.SHARDS.index(s)+1,start))
                    self.assertEqual(len(body),count)
                    transferred += count
                    return body
                table,binary = f.assemble(d,plans,pins,old,lambda *a: f.get(*a,transport=transport))
                self.assertFalse(bodies)
                (d/'overlay.tsv').write_bytes(table)
                env = dict(LD_PRELOAD=str(Path.cwd()/'fixture.so'),HY41_OVERLAY_DIR=tmp,
                           HY41_OVERLAY_BASE=str(base),HY41_FIXTURE_SHA256=f.file_sha(base),
                           HY41_OVERLAY_TSV_SHA256=f.sha(table),HY41_OVERLAY_BIN_SHA256=binary)
                spans = ''.join(f"{r['base']} {r['size']} {r['shape'][0]//32*34} {r['prefix']}\n" for r in plans)
                proc = subprocess.run(['./consumer','probe',base,'-'],input=spans,env=env,
                                      text=True,capture_output=True,timeout=30)
                self.assertEqual(proc.returncode,0,proc.stderr)
                self.assertIn(f'{offset} of {offset} bytes, COMPLETE',proc.stderr)
                self.assertEqual(proc.stdout.splitlines(),expected)
                seen += len(expected)
        self.assertEqual((len(rows),seen,transferred),(84,4608,551276544))
        print(f'{len(rows)} simulated suffixes, {transferred} bytes; {seen} head digests verified',flush=True)

    def test_preload(self):
        here = Path.cwd()
        legacy = (here/'../base/build/engines/hy41/overlay.so').resolve()
        self.assertEqual(f.file_sha(legacy),'405e2f8280f2a14b504e340be4fa08d0e519563a5a727eb4cae781782ed4d2ba')
        with tempfile.TemporaryDirectory(dir=here) as tmp:
            d = Path(tmp)
            base, binary, table, ref = [d/n for n in ('base','overlay.bin','overlay.tsv','reference')]
            at = 4096+32
            text = ''
            with binary.open('wb') as b, ref.open('wb') as out:
                out.write(bytes(at))
                for l,h in [(0,32),(2,64)]:
                    for field,unit in [('k',104448),('v',139264)]:
                        # Unique head patterns; never read or synthesize model parameters.
                        data = b''.join(bytes([1+i+l*32+(field=='v')*h])*unit for i in range(h))
                        text += f'{at}\t{len(data)}\t{b.tell()}\t{f.sha(data)}\tblk.{l}.attn_{field}_b.weight\n'
                        b.write(data)
                        out.write(data)
                        at += len(data)
                out.write(bytes(4096))
            table.write_text(text)
            with base.open('wb') as b:
                b.truncate(at+4096)
            env = dict(HY41_OVERLAY_DIR=tmp,HY41_OVERLAY_BASE=str(base),HY41_OVERLAY_NEED='1',
                       HY41_OVERLAY_TSV_SHA256=f.file_sha(table),HY41_OVERLAY_BIN_SHA256=f.file_sha(binary),
                       HY41_FIXTURE_SHA256=f.file_sha(base))
            def run(lib,mode,code,needle,**changes):
                proc = subprocess.run([here/'consumer',mode,base,ref],env={**env,'LD_PRELOAD':str(lib),**changes},
                                      capture_output=True,text=True,timeout=20)
                print(lib.name,mode,proc.returncode,proc.stdout.strip(),proc.stderr.strip(),flush=True)
                self.assertEqual(proc.returncode,code,proc.stderr)
                self.assertIn(needle,proc.stderr)
            exact = here/'fixture.so'
            run(legacy,'direct',0,', COMPLETE')
            run(legacy,'split',97,', INCOMPLETE')
            for mode in ('direct','parallel','split'):
                run(exact,mode,0,'23396352 of 23396352 bytes, COMPLETE')
            run(exact,'hole',97,'23396351 of 23396352 bytes, INCOMPLETE')
            for mode in ('mmap','stream','read'):
                run(exact,mode,97,'bypass')
            run(here/'exact.so','direct',97,'not full Q08')
            for key in ('HY41_OVERLAY_TSV_SHA256','HY41_OVERLAY_BIN_SHA256','HY41_FIXTURE_SHA256'):
                run(exact,'direct',97,'SHA-256 mismatch',**{key:'0'*64})
            lines = text.splitlines(keepends=True)
            for col,value,why in [(0,'04128','integer'),(0,'0','layout'),(1,'33','layout'),
                                  (2,'4096','layout'),(4,lines[0].split()[4],'layout')]:
                fields = lines[1].split('\t')
                fields[col] = value + ('\n' if col==4 else '')
                table.write_text(lines[0]+'\t'.join(fields)+''.join(lines[2:]))
                run(exact,'direct',97,why,HY41_OVERLAY_TSV_SHA256=f.file_sha(table))
            table.write_text(text)
            with binary.open('r+b') as out:
                out.write(b'X')
            run(exact,'direct',97,'SHA-256 mismatch',HY41_OVERLAY_BIN_SHA256=f.file_sha(binary))


if __name__ == '__main__':
    with patch.object(socket,'socket',side_effect=AssertionError('network disabled')):
        unittest.main(verbosity=2)
