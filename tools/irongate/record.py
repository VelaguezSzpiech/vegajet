#!/usr/bin/env python3
"""record.py [--summary FILE.json] [--out FILE.jsonl] [--exec N] [--limit N] -- PROGRAM ARGS...
Runs a program built on core/kfd_runtime.cpp without a card and forecasts every launch it makes (timing.py). Kernels with at most N work
groups (default: all) are really executed, so that flags and small results are right; larger ones only get their time.
The program sees the forecast as the time stamps of its launches. Environment variables for the program: as usual before the command."""
import json
import mmap
import os
import socket
import struct
import subprocess
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isa      # noqa: E402
import card     # noqa: E402

WORKERS = int(os.environ.get('SIM_WORKERS', 12))
PARAMS = json.loads(os.environ.get('SIM_PAR', '{}'))
HERE = os.path.dirname(os.path.abspath(__file__))


class Bank(isa.Memory):
    """The program's memory: every allocation mapped from its file descriptor, host memory through /proc/PID/mem."""
    def __init__(self, pid):
        self.warned = {}
        self.pid, self.seg, self.host, self.handle, self.big = pid, [], [], {}, []
        self.pm, self.seen = None, set()                  # seen: allocations the program itself can read and write
        self.later, self.did = [], {}
        self.used, self.gap = {}, None                    # allocation -> parts that the program asked for, where known

    def part(self, va, n):
        """the program asked for n bytes at va, inside a larger allocation"""
        h = next((h for h, x in reversed(self.handle.items()) if x[1] <= va < x[1]+(len(x[2]) if x[0] == 'm' else x[2])), None)
        if h is not None:
            self.used.setdefault(h, []).append((va, va+n))
            self.gap = None

    def gaps(self):
        """live memory that belongs to no buffer: the rest of last pages, free parts of arenas"""
        if self.gap is None:
            self.gap = []
            for h, r in self.used.items():
                x = self.handle.get(h)
                if x is None:
                    continue
                at, end = x[1], x[1]+(len(x[2]) if x[0] == 'm' else x[2])
                for a, b in sorted(r):
                    if a > at:
                        self.gap.append((at, a))
                    at = max(at, b)
                if at < end:
                    self.gap.append((at, end))
        return self.gap

    def warn(self, name, soft):
        n, at, size, write = soft
        if not n:
            return
        at = int(at)
        h = max((b for r in self.used.values() for a, b in r if b <= at+size), default=0)
        t = f'{name} {"writes" if write else "reads"} behind the end of a buffer: {size} bytes at 0x{at:x}, buffer ends at 0x{h:x}'
        if t not in self.warned:
            print('SIMULATOR WARNING:', t, f'({n} such accesses; the card does not fault here, the memory belongs to nobody or to another buffer)', file=sys.stderr)
        self.warned[t] = self.warned.get(t, 0)+int(n)

    def alloc(self, handle, va, size, fd, hostptr, flags=0, asked=0):
        self.gap = None
        if asked and asked < size:
            self.used[handle] = [(va, va+asked)]
        if flags & 6 or fd == 0xffffffff:                  # host memory
            self.seen.add(handle)
        if fd != 0xffffffff:
            f = os.open(f'/proc/{self.pid}/fd/{fd}', os.O_RDWR)
            m = np.frombuffer(mmap.mmap(f, size), np.uint8)
            os.close(f)
            self.handle[handle] = ('m', va, m)
        else:
            self.handle[handle] = ('h', va, size, hostptr)

    def shared(self, key, ka_at, ka_len):
        """does this launch touch memory that the program itself can see (its own arguments do not count)?"""
        rd, wr = self.did[key]
        for h in self.seen:
            x = self.handle.get(h)
            if x is None:
                continue
            a, b = x[1], x[1]+(len(x[2]) if x[0] == 'm' else x[2])
            p = rd[np.searchsorted(rd, a >> 12):np.searchsorted(rd, (b+4095) >> 12)]
            if len(p) and not (ka_at >> 12 <= p[0] and p[-1] <= (ka_at+ka_len+511) >> 12):
                return True
            if np.searchsorted(wr, (b+63) >> 6) > np.searchsorted(wr, a >> 6):
                return True
        return False

    def settle(self):
        """Run the launches that were put off, except those whose result a later one replaces before anything reads it."""
        todo, self.later = self.later, []
        keep = []
        for key, same, run in reversed(todo):
            wr = self.did[key][1]
            dead = False
            for k2, s2, _ in reversed(keep):               # nearest later launch first
                rd2, wr2 = self.did[k2]
                if len(np.intersect1d(np.unique(wr >> np.uint64(6)), rd2, assume_unique=True)):
                    break
                if s2 == same and np.array_equal(wr, wr2):
                    dead = True
                    break
            if not dead:
                keep.append((key, same, run))
        for _, _, run in reversed(keep):
            run()

    def free(self, handle):
        self.seen.discard(handle)
        self.handle.pop(handle, None)
        self.used.pop(handle, None)
        self.gap = None

    def segments(self):
        return [(x[1], x[2]) for x in self.handle.values() if x[0] == 'm']

    def find(self, va):
        for x in reversed(self.handle.values()):
            n = len(x[2]) if x[0] == 'm' else x[2]
            if x[1] <= va < x[1]+n:
                return x
        return None

    def bytes(self, va, n):
        x = self.find(va)
        if x is None:
            return bytes(n)
        if x[0] == 'm':
            return x[2][va-x[1]:va-x[1]+n].tobytes()
        if self.pm is None:
            self.pm = os.open(f'/proc/{self.pid}/mem', os.O_RDWR)
        return os.pread(self.pm, n, x[3]+va-x[1])

    def _parts(self, addr):
        """index of the allocation of each address"""
        left = np.ones(len(addr), bool)
        for x in reversed(list(self.handle.values())):
            n = len(x[2]) if x[0] == 'm' else x[2]
            ok = left & (addr >= x[1]) & (addr < x[1]+n)
            if ok.any():
                left &= ~ok
                yield x, np.flatnonzero(ok)
            if not left.any():
                return

    def read(self, addr, n):
        out = np.zeros((len(addr), n), np.uint8)
        for base, d in self.seg:
            ok = (addr >= base) & (addr+n <= base+len(d))
            if ok.any():
                out[ok] = d[(addr[ok]-base).astype(np.int64)[:, None]+np.arange(n)]
                if ok.all():
                    return out
        for x, i in self._parts(addr):
            if x[0] == 'm':
                p = (addr[i]-x[1]).astype(np.int64)
                p = np.minimum(p, len(x[2])-n)
                out[i] = x[2][p[:, None]+np.arange(n)]
            else:
                for k in i:
                    b = self.bytes(int(addr[k]), n)
                    out[k, :len(b)] = np.frombuffer(b, np.uint8)
        return out

    dry = True

    def write(self, addr, b):
        if self.dry:
            return
        n = b.shape[1]
        for x, i in self._parts(addr):
            if x[0] == 'm':
                x[2][(addr[i]-x[1]).astype(np.int64)[:, None]+np.arange(n)] = b[i]
            else:
                self.bytes(int(addr[i[0]]), 1)
                for k in i:
                    os.pwrite(self.pm, b[k].tobytes(), x[3]+int(addr[k])-x[1])


def build_fake():
    src, so = f'{HERE}/fakekfd.cpp', f'{HERE}/fakekfd.so'
    if not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(src), os.path.getmtime(f'{HERE}/fakehip.inc')):
        subprocess.run(['g++', '-O2', '-std=c++20', '-shared', '-fPIC', '-o', so+'.new', src, '-ldl', '-lpthread'], check=True)
        os.replace(so+'.new', so)


def main():
    a = sys.argv[1:]
    cut = a.index('--')
    opt, cmd = a[:cut], a[cut+1:]
    get = lambda k, d: opt[opt.index(k)+1] if k in opt else d
    small, limit = int(get('--exec', 10**9)), int(get('--limit', 10**9))
    out = open(get('--out', os.devnull), 'w')
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    os.set_inheritable(theirs.fileno(), True)
    build_fake()
    env = dict(os.environ, LD_PRELOAD=f'{HERE}/fakekfd.so', FAKEKFD_FD=str(theirs.fileno()), FAKEKFD_ZERO=f'{HERE}/zero')
    p = subprocess.Popen(cmd, env=env, close_fds=False)
    theirs.close()
    bank, codes, known, launches, table, failed = None, {}, {}, 0, {}, {}

    def recv(n):
        b = b''
        while len(b) < n:
            x = ours.recv(n-len(b))
            if not x:
                return None
            b += x
        return b
    while True:
        m = recv(80)
        if m is None:
            break
        if bank is None:
            bank = Bank(p.pid)
        if m[:1] == b'A':
            gpu, fd, flags = struct.unpack_from('<III', m, 4)
            va, size, host, handle = struct.unpack_from('<QQQQ', m, 16)
            bank.alloc(handle, va, size, fd, host, flags, struct.unpack_from('<Q', m, 48)[0])
        elif m[:1] == b'N':
            bank.part(*struct.unpack_from('<QQ', m, 16))
        elif m[:1] == b'W':
            va, n, write = struct.unpack_from('<QQQ', m, 16)
            bank.warn('a copy', (1, va, n, write))
        elif m[:1] == b'F':
            bank.settle()
            bank.free(struct.unpack_from('<Q', m, 40)[0])
        elif m[:1] == b'C':
            pass
        elif m[:1] == b'V':
            bank.seen.add(struct.unpack_from('<Q', m, 40)[0])
        elif m[:1] == b'S':
            try:
                bank.settle()
            except NotImplementedError as e:
                failed[str(e)] = failed.get(str(e), 0)+1
            ours.sendall(bytes(8))
        elif m[:1] == b'Q':
            va, = struct.unpack_from('<Q', m, 16)
            name = recv(int(m[24:32].split(b'\0')[0])).decode()
            c = code_at(bank, codes, known, bank.find(va))
            if name not in c.kd:
                ours.sendall(struct.pack('<qq', -1, 0))
            else:
                a = [x for x in c.meta()[name] if not x['.value_kind'].startswith('hidden')]
                at = next(v for v, n in c.kd_at.items() if n == name)
                ours.sendall(struct.pack('<qq', at, len(a))+b''.join(struct.pack('<II', x['.offset'], x['.size']) for x in a))
        elif m[:1] == b'D':
            t = time.time()
            try:
                r = launch(m, bank, codes, known, small)
            except NotImplementedError as e:
                r = dict(error=str(e), us=0.)
            r['seconds'] = round(time.time()-t, 2)
            if not r.pop('again', False) or 'error' in r:
                out.write(json.dumps(r)+'\n')
                out.flush()
            launches += 1
            k = (r.get('name', '?')+(f' [{r["module"]}]' if r.get('module') else ''), r.get('groups', 0))
            q = table.setdefault(k, dict(n=0, us=0., **{x: 0. for x in COLS}))
            q['n'] += 1
            q['us'] += r['us']
            for x in COLS:
                q[x] += r.get(x, 0) or 0
            if 'error' in r:
                failed[r['error']] = failed.get(r['error'], 0)+1
            try:
                ours.sendall(struct.pack('<d', r['us']))
            except BrokenPipeError:
                break
            if launches >= limit:
                p.kill()
                break
    p.wait()
    report(table)
    if '--summary' in opt:
        stop = launches >= limit
        with open(get('--summary', ''), 'w') as f:
            json.dump(dict(tool='irongate-sim', model=card.version(), parameters=PARAMS, command=cmd, rc=p.returncode, stopped=stop, failed=failed, warnings=bank.warned if bank else {},
                           kernels={f'{n}@{g}': dict(runs=q['n'], us=round(q['us']/q['n'], 3)) for (n, g), q in table.items()}), f, indent=1)
    for e, n in failed.items():
        print(f'SIMULATOR FAILED {n}x: {e}. The program saw 0 us and wrong data: its numbers are not valid.', file=sys.stderr)
    sys.exit(70 if failed else p.returncode if launches < limit else 0)


COLS = ['alu', 'lds', 'ta', 'dram_b', 'stall_mem', 'stall_lds', 'at_once']


def report(table):
    """how busy each part of the card is: the largest number is what limits the kernel"""
    d = dict(card.DEFAULT, **PARAMS)
    print(f'{"FORECAST kernel":44}{"groups":>7}{"runs":>6}{"us":>9}  busy: {"arithm":>7}{"local":>7}{"loads":>7}{"memory":>7}  groups per unit', file=sys.stderr)
    for (name, g), q in sorted(table.items(), key=lambda x: -x[1]['us'])[:40]:
        cyc = q['us']*d['clock'] or 1
        busy = (q['alu']*d['valu_cost']/60, q['lds']/60, q['ta']/60, q['dram_b']/d['dram'])
        print(f'{name[-43:]:44}{g:7}{q["n"]:6}{q["us"]/q["n"]:9.2f}        '+''.join(f'{100*b/cyc:6.0f}%' for b in busy)+f'  {q["at_once"]/q["n"]:5.1f}', file=sys.stderr)


def code_at(bank, codes, known, x):
    """the module at this address; another module may have been loaded there since the last launch"""
    crc = zlib.crc32(x[2])
    if codes.get(x[1], (None,))[0] != crc:
        if x[1] in codes:
            bank.settle()
            known.clear()
            bank.did.clear()
        codes[x[1]] = (crc, isa.Code(image=x[2].tobytes()))
    return codes[x[1]][1]


def launch(m, bank, codes, known, small):
    gpu, = struct.unpack_from('<I', m, 4)
    k = m[16:]
    wx, wy, wz, _, gx, gy, gz, priv, seg = struct.unpack_from('<HHHHIIIII', k, 4)
    kobj, karg = struct.unpack_from('<QQ', k, 32)
    x = bank.find(kobj)
    if x is None:
        raise NotImplementedError('kernel outside memory')
    c = code_at(bank, codes, known, x)
    name = c.kd_at[kobj-x[1]]
    size = struct.unpack_from('<I', c.kd[name], 8)[0]
    ka = bank.bytes(karg, max(size, 8))
    ng = (-(-gx//wx), -(-gy//wy), -(-gz//wz))
    n = ng[0]*ng[1]*ng[2]
    same = [a for a in codes if name in codes[a][1].kd]
    r = dict(name=name, module=same.index(x[1])+1 if len(same) > 1 else None, gpu=gpu, grid=[gx, gy, gz], block=[wx, wy, wz], groups=n, args=ka.hex())
    if name.startswith('kfd_memcpy_u32'):
        d, s, w = struct.unpack_from('<QQQ', ka)
        q, e = bank.find(d), bank.find(s)
        done = 0
        bank.settle()
        for at, write in ((s, 0), (d, 1)):
            hit = [g for g in bank.gaps() if g[0] < at+4*w and at < g[1]]
            if hit:
                bank.warn(name, (1, max(at, hit[0][0]), min(at+4*w, hit[0][1])-max(at, hit[0][0]), write))
        while done < 4*w:                          # may cross allocations
            q, e = bank.find(d+done), bank.find(s+done)
            lim = min(4*w-done, 1 << 26, *(y[1]+(len(y[2]) if y[0] == 'm' else y[2])-(o+done) for y, o in ((q, d), (e, s))))
            b = bank.bytes(s+done, lim)
            if q[0] == 'm':
                q[2][d+done-q[1]:d+done-q[1]+lim] = np.frombuffer(b, np.uint8)
            else:
                bank.bytes(d+done, 1)
                os.pwrite(bank.pm, b, q[3]+d+done-q[1])
            done += lim
        r.update(us=card.DEFAULT['launch']+8*w/card.DEFAULT['dram']/card.DEFAULT['clock'], again=True)
        return r
    segs = [(x[1], x[2]) if x[0] == 'm' else (x[1], x[2], x[3]) for x in bank.handle.values()]
    key = (x[1], codes[x[1]][0], name, gx, gy, gz, wx, wy, wz, ka)
    def go(timed):
        return card.launch(c, name, ka, (gx, gy, gz), (wx, wy, wz), segs, pid=bank.pid, dry=n > small, timed=timed, threads=WORKERS, lds_extra=seg, par=PARAMS, base=x[1], gaps=bank.gaps(),
                           save=trace_file(r, ka, segs, codes[x[1]][0]) if timed else None)
    if key in known:
        r.update(known[key], again=True)
        if n > small:
            return r
        if bank.shared(key, karg, len(ka)):              # the program may look at the result, or have changed the input, without telling us
            bank.settle()
            go(False)
        else:
            bank.later.append((key, (x[1], name, gx, gy, gz, wx, wy, wz), lambda: go(False)))
        return r
    bank.settle()
    f = go(True)
    bank.warn(name, card.soft.last)
    bank.did[key] = card.footprint()
    known[key] = {k: round(v, 3) for k, v in f.items()}
    r.update(known[key], again=False)
    return r


stored = {}


def trace_file(r, ka, segs, crc):
    """store one trace per kernel, grid and shape: addresses do not count"""
    d = os.environ.get('SIM_TRACES')
    if not d:
        return None
    where = sorted((x[0], x[0]+(len(x[1]) if len(x) == 2 else x[1])) for x in segs)
    shape = tuple('p' if any(a <= q < b for a, b in where) else q for q, in struct.iter_unpack('<Q', ka.ljust(-(-len(ka)//8)*8, b'\0')))
    key = (r['name'], crc, str(r['grid']), str(r['block']), shape)
    new = key not in stored
    if new:
        os.makedirs(d, exist_ok=True)
        stored[key] = f'{d}/{len(stored):04d}-{r["name"]}.trc'
    r['trace'] = stored[key]
    return r['trace'] if new else None


if __name__ == '__main__':
    main()
