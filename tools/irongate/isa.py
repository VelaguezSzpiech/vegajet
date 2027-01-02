"""Runs a gfx906 kernel (wave64) from its code object, instruction by instruction, for chosen work groups. Integer and FP32 results are real,
memory that nobody defined reads as zero. Output: per wave the list of issued instructions with their memory lines, for timing.py.
Unknown instructions stop with an error: nothing is guessed."""
import glob
import os
import re
import shutil
import struct
import subprocess
import tempfile
import warnings

import numpy as np

warnings.filterwarnings('ignore')


def find_objdump():
    """LLVM disassembler: IRONGATE_OBJDUMP, ROCm, then any LLVM of the system."""
    rocm = os.environ.get('ROCM_PATH', '/opt/rocm')
    for p in (os.environ.get('IRONGATE_OBJDUMP'), f'{rocm}/llvm/bin/llvm-objdump', shutil.which('llvm-objdump'),
              *sorted(glob.glob('/usr/lib/llvm-*/bin/llvm-objdump'), key=lambda q: -int(re.search(r'llvm-(\d+)', q)[1]))):
        if p and os.access(p, os.X_OK):
            return p
    raise SystemExit('irongate: llvm-objdump not found. Install it (Ubuntu: sudo apt-get install llvm) or set IRONGATE_OBJDUMP.')


OBJDUMP = find_objdump()
U, I, F = np.uint32, np.int32, np.float32
LANES = np.arange(64)
M32 = 0xffffffff
INLINE = {'0.5': .5, '-0.5': -.5, '1.0': 1., '-1.0': -1., '2.0': 2., '-2.0': -2., '4.0': 4., '-4.0': -4., '0.15915494': .15915494, '0.15915494309189532': .15915494}
SPECIAL = {'vcc_lo': 106, 'vcc_hi': 107, 'm0': 124, 'exec_lo': 126, 'exec_hi': 127, 'vcc': 106, 'exec': 126, 'flat_scratch': 102, 'flat_scratch_lo': 102, 'flat_scratch_hi': 103, 'xnack_mask': 104}


class Code:
    """From a .hsaco file or from the loaded image of one (bytes at their addresses, as in card memory)."""
    def __init__(self, path=None, image=None):
        if image is not None:
            raw = bytearray(image)
            phoff, = struct.unpack_from('<Q', raw, 32)
            size, n = struct.unpack_from('<HH', raw, 54)
            for i in range(n):                      # file offset = address, no section table
                raw[phoff+i*size+8:phoff+i*size+16] = raw[phoff+i*size+16:phoff+i*size+24]
            raw[40:48] = bytes(8)
            raw[60:64] = bytes(4)
            tmp = tempfile.NamedTemporaryFile(suffix='.hsaco')
            tmp.write(raw)
            tmp.flush()
            path = tmp.name
        self.path, self.raw = path, open(path, 'rb').read()
        if self.raw[:24] == b'__CLANG_OFFLOAD_BUNDLE__':
            q = 32
            for _ in range(struct.unpack_from('<Q', self.raw, 24)[0]):
                off, size, t = struct.unpack_from('<QQQ', self.raw, q)
                if b'gfx906' in self.raw[q+24:q+24+t] and size:
                    tmp = tempfile.NamedTemporaryFile(suffix='.hsaco')
                    tmp.write(self.raw[off:off+size])
                    tmp.flush()
                    path = tmp.name
                q += 24+t
            self.raw = open(path, 'rb').read()
        self.symbols()
        text = subprocess.run([OBJDUMP, '-d', '--mcpu=gfx906', path], capture_output=True, text=True, check=True).stdout
        self.ins, self.at = [], {}
        for line in text.splitlines():
            m = re.match(r'^\s+(\S+)\s*(.*?)\s*//\s*([0-9A-F]+):((?:\s[0-9A-F]{8})+)', line)
            if m:
                pc, size = int(m[3], 16), 4*len(m[4].split())
                self.at[pc] = len(self.ins)
                self.ins.append(parse(m[1], m[2], pc, size))

    def symbols(self):
        phoff, = struct.unpack_from('<Q', self.raw, 32)
        size, n = struct.unpack_from('<HH', self.raw, 54)
        dyn = {}
        for i in range(n):
            t, _, off, v, _, fs = struct.unpack_from('<IIQQQQ', self.raw, phoff+i*size)
            if t == 2:
                for k in range(0, fs, 16):
                    tag, val = struct.unpack_from('<QQ', self.raw, off+k)
                    dyn.setdefault(tag, val)
        sym, strs = self.offset(dyn[6]), self.offset(dyn[5])
        count = struct.unpack_from('<I', self.raw, self.offset(dyn[4])+4)[0] if 4 in dyn else (strs-sym)//24
        self.kd, self.kd_at = {}, {}
        for i in range(count):
            nm, _, _, _, val, _ = struct.unpack_from('<IBBHQQ', self.raw, sym+24*i)
            e = self.raw.index(b'\0', strs+nm)
            name = self.raw[strs+nm:e].decode('latin1')
            if name.endswith('.kd'):
                self.kd[name[:-3]] = self.raw[self.offset(val):][:64]
                self.kd_at[val] = name[:-3]
        self.start = {self.kd_at[v]: v+struct.unpack_from('<q', self.kd[self.kd_at[v]], 16)[0] for v in self.kd_at}

    def image(self):
        if not hasattr(self, '_image'):
            phoff, = struct.unpack_from('<Q', self.raw, 32)
            size, n = struct.unpack_from('<HH', self.raw, 54)
            load = [struct.unpack_from('<IIQQQQQ', self.raw, phoff+i*size) for i in range(n)]
            self._image = np.zeros(max(v+ms for t, _, _, v, _, _, ms in load if t == 1), np.uint8)
            for t, _, off, v, _, fs, _ in load:
                if t == 1:
                    self._image[v:v+fs] = np.frombuffer(self.raw[off:off+fs], np.uint8)
        return self._image

    def meta(self):
        """name -> arguments from the metadata note"""
        if not hasattr(self, '_meta'):
            import msgpack
            self._meta = {}
            phoff, = struct.unpack_from('<Q', self.raw, 32)
            size, n = struct.unpack_from('<HH', self.raw, 54)
            for i in range(n):
                t, _, off, _, _, fs = struct.unpack_from('<IIQQQQ', self.raw, phoff+i*size)
                p = off
                while t == 4 and p+12 <= off+fs:
                    a, b, kind = struct.unpack_from('<III', self.raw, p)
                    d = p+12+(a+3 & ~3)
                    if kind == 32 and self.raw[p+12:p+18] == b'AMDGPU':
                        for k in msgpack.unpackb(self.raw[d:d+b], strict_map_key=False)['amdhsa.kernels']:
                            self._meta[k['.name']] = k.get('.args', [])
                    p = d+(b+3 & ~3)
        return self._meta

    def hidden(self, name):
        """offset of the block counts behind the arguments, None when the kernel has none"""
        return next((a['.offset'] for a in self.meta().get(name, []) if a['.value_kind'] == 'hidden_block_count_x'), None)

    def offset(self, va):
        phoff, = struct.unpack_from('<Q', self.raw, 32)
        size, n = struct.unpack_from('<HH', self.raw, 54)
        for i in range(n):
            t, _, off, v, _, fs = struct.unpack_from('<IIQQQQ', self.raw, phoff+i*size)
            if t == 1 and v <= va < v+fs:
                return off+va-v
        raise ValueError('address outside the file')


class Ins:
    __slots__ = 'op', 'base', 'a', 'mods', 'pc', 'size', 'text'


def parse(op, rest, pc, size):
    x = Ins()
    x.op, x.pc, x.size, x.text = op, pc, size, rest
    x.base = re.sub(r'_(e32|e64|sdwa|dpp)$', '', op)
    # operands are separated by commas; modifiers follow the last operand with blanks
    parts, depth, cur = [], 0, ''
    for ch in rest:
        depth += (ch in '[(')-(ch in '])')
        if ch == ',' and not depth:
            parts.append(cur.strip())
            cur = ''
        else:
            cur += ch
    parts.append(cur.strip())
    x.mods = {}
    if parts and parts[-1]:
        last = parts[-1].split()
        if op == 's_waitcnt':
            last = []
            parts = [rest]
        if last:
            parts[-1] = last[0]
            for w in last[1:]:
                k, _, v = w.partition(':')
                x.mods[k] = v or True
    x.a = [operand(p) for p in parts if p] if op != 's_waitcnt' else rest
    return x


def operand(p):
    neg = absv = False
    if p.startswith('-') and re.match(r'-[|vs(a]', p):
        neg, p = True, p[1:]
    if p.startswith('neg('):
        neg, p = True, p[4:-1]
    if p.startswith('|'):
        absv, p = True, p.strip('|')
    if p.startswith('sext('):
        return operand(p[5:-1])[:3]+(neg, 'sext')
    m = re.match(r'^([vs])\[(\d+):(\d+)\]$', p) or re.match(r'^([vs])(\d+)$', p)
    if m:
        lo = int(m[2])
        return m[1], lo, (int(m[3])-lo+1 if m.lastindex == 3 else 1), neg, absv
    if p in SPECIAL:
        return 's', SPECIAL[p], 2 if p in ('vcc', 'exec', 'flat_scratch', 'xnack_mask') else 1, neg, absv
    if p in INLINE:
        return 'f', INLINE[p], 1, neg, absv
    if re.match(r'^-?(0x[0-9a-f]+|\d+)$', p):
        return 'i', int(p, 0), 1, neg, absv
    return 'x', p, 0, neg, absv


class Memory:
    def __init__(self):
        self.seg = []

    def add(self, base, data):
        self.seg.append((base, np.frombuffer(bytes(data), np.uint8).copy()))

    def share(self, base, array):
        self.seg.append((base, array))

    def read(self, addr, n):
        """addr: array of addresses, n bytes each -> uint8 array [len, n]; zero outside the defined segments."""
        out = np.zeros((len(addr), n), np.uint8)
        for base, d in self.seg:
            ok = (addr >= base) & (addr+n <= base+len(d))
            if ok.any():
                out[ok] = d[(addr[ok]-base).astype(np.int64)[:, None]+np.arange(n)]
        return out

    def write(self, addr, b):
        for base, d in self.seg:
            ok = (addr >= base) & (addr+b.shape[1] <= base+len(d))
            if ok.any():
                d[(addr[ok]-base).astype(np.int64)[:, None]+np.arange(b.shape[1])] = b[ok]


def bits(mask):
    return (np.uint64(mask) >> LANES.astype(np.uint64) & np.uint64(1)).astype(bool)


def pack(b):
    return int((b.astype(np.uint64) << LANES.astype(np.uint64)).sum())


def f16(x):
    return (x & U(0xffff)).astype(np.uint16).view(np.float16).astype(F)


def signed(x, n):
    return ((x & (1 << n)-1) ^ (1 << n-1))-(1 << n-1)


class Wave:
    def __init__(self, code, entry, sgpr, vgpr, mem, lds):
        self.c, self.i, self.mem, self.lds = code, code.at[entry], mem, lds
        self.s, self.scc = [0]*128, 0
        self.s[:len(sgpr)] = sgpr
        self.v = np.zeros((256, 64), U)
        for k, x in enumerate(vgpr):
            self.v[k] = x
        self.s[126] = self.s[127] = M32
        self.trace, self.done = [], False

    # scalars
    def gs(self, o, n=1):
        k, x = o[0], o[1]
        if k == 's':
            return self.s[x] if n == 1 else self.s[x] | self.s[x+1] << 32
        if k == 'i':
            return x & (M32 if n == 1 else 0xffffffffffffffff)
        if k == 'f':
            return struct.unpack('<I', struct.pack('<f', x))[0]
        if o[1] == 'scc':
            return self.scc
        if o[1] in ('vccz', 'execz'):
            return int(not self.gs(('s', 106 if o[1] == 'vccz' else 126), 2))
        if o[1] == 'src_shared_base':
            return 1 << 60
        if o[1] == 'src_private_base':
            return 2 << 60
        raise NotImplementedError(f'operand {o}')

    def ss(self, o, x, n=1):
        self.s[o[1]] = x & M32
        if n == 2:
            self.s[o[1]+1] = x >> 32 & M32

    @property
    def exec(self):
        return self.s[126] | self.s[127] << 32

    # vectors
    def gu(self, o, k=0):
        if o[0] == 'v':
            return self.v[o[1]+k]
        if k and o[0] == 'i':
            return np.full(64, M32 if o[1] < 0 else 0, U)
        return np.full(64, self.gs((o[0], o[1]+k) if o[0] == 's' else o), U)

    def gf(self, o, x=None):
        y = (self.gu(o) if x is None else x).view(F)
        y = np.abs(y) if o[4] is True else y
        return -y if o[3] else y

    def put(self, o, x, k=0):
        x = x.view(U) if x.dtype == F else x.astype(U)
        e = self.ex
        r = self.v[o[1]+k]
        r[e] = x[e]

    def step(self):
        """Run one instruction. Returns 'barrier', 'end' or None."""
        c = self.c.ins[self.i]
        self.i += 1
        op, a = c.base, c.a
        if op[0] == 's':
            return self.scalar(c, op, a)
        self.ex = bits(self.exec)
        if op[0] == 'v':
            self.trace.append(('v', op, c.mods, None))
            self.vector(c, op, a)
        else:
            self.memory(c, op, a)

    def scalar(self, c, op, a):
        t = self.trace.append
        if op == 's_waitcnt':
            w = {k: int(n) for k, n in re.findall(r'(\w+)cnt\((\d+)\)', c.a)}
            t(('w', w.get('vm', 63), w.get('lgkm', 15), None))
            return
        if op == 's_endpgm':
            self.done = True
            return 'end'
        if op == 's_barrier':
            t(('b', None, None, None))
            return 'barrier'
        if op == 's_nop':
            t(('s', op, None, None))
            return
        if op.startswith('s_load') or op.startswith('s_buffer_load'):
            n = {'dword': 1, 'dwordx2': 2, 'dwordx4': 4, 'dwordx8': 8, 'dwordx16': 16}[op.split('_')[-1]]
            base = self.gs(a[1], 2)
            if 'buffer' in op:
                base &= (1 << 48)-1
            addr = (base+self.gs(a[2])) & ~3
            b = self.mem.read(np.array([addr], np.uint64), 4*n)[0].view(U)
            for k in range(n):
                self.s[a[0][1]+k] = int(b[k])
            t(('sm', addr >> 6, None, None))
            return
        if op.startswith('s_cbranch') or op == 's_branch':
            z = {'s_branch': True, 's_cbranch_scc1': self.scc, 's_cbranch_scc0': not self.scc, 's_cbranch_vccz': not self.gs(('s', 106), 2),
                 's_cbranch_vccnz': self.gs(('s', 106), 2), 's_cbranch_execz': not self.exec, 's_cbranch_execnz': self.exec}[op]
            if z:
                self.i = self.c.at[c.pc+4+4*signed(a[0][1], 16)]
            t(('j', bool(z), None, None))
            return
        t(('s', op, None, None))
        wide = op.endswith(('_b64', '_u64', '_i64')) and not op.startswith(('s_bfe', 's_bitcmp'))
        g = lambda k: self.gs(a[k], 2 if wide else 1)
        i = lambda k: signed(self.gs(a[k]), 32)
        mask = 0xffffffffffffffff if wide else M32
        if op.startswith(('s_cmp_', 's_cmpk_')):
            _, _, rel, ty = op.split('_')
            x, y = (i(0), i(1)) if ty == 'i32' else (g(0), g(1))
            if op.startswith('s_cmpk') and ty == 'u32':
                y &= 0xffff
            self.scc = int({'eq': x == y, 'lg': x != y, 'gt': x > y, 'ge': x >= y, 'lt': x < y, 'le': x <= y}[rel])
            return
        if op in ('s_bitcmp1_b32', 's_bitcmp0_b32'):
            self.scc = int((g(0) >> (g(1) & 31) & 1) == int(op[8]))
            return
        if op.endswith('_saveexec_b64'):
            x, e = self.gs(a[1], 2), self.exec
            self.ss(a[0], e, 2)
            kind = op[2:-13]
            e = {'and': x & e, 'or': x | e, 'xor': x ^ e, 'andn2': x & ~e, 'orn2': x | ~e & mask}[kind]
            self.ss(('s', 126), e, 2)
            self.scc = int(e != 0)
            return
        n = 2 if wide else 1
        if op in ('s_mov_b32', 's_mov_b64'):
            return self.ss(a[0], g(1), n)
        if op == 's_movk_i32':
            return self.ss(a[0], signed(g(1), 16))
        if op in ('s_cselect_b32', 's_cselect_b64'):
            return self.ss(a[0], g(1) if self.scc else g(2), n)
        if op == 's_cmov_b32':
            return self.ss(a[0], g(1)) if self.scc else None
        if op == 's_getpc_b64':
            return self.ss(a[0], c.pc+4, 2)
        if op in ('s_mul_i32', 's_mulk_i32'):
            return self.ss(a[0], i(0)*signed(g(1), 16) if 'k' in op else g(1)*g(2))
        if op == 's_mul_hi_u32':
            return self.ss(a[0], g(1)*g(2) >> 32)
        if op == 's_mul_hi_i32':
            return self.ss(a[0], i(1)*i(2) >> 32)
        if op.startswith('s_pack_'):
            lo, hi = g(1), g(2)
            return self.ss(a[0], (lo >> 16 if op[7] == 'h' else lo & 65535) | (hi >> 16 if op[8:10] == 'h_' or op[8] == 'h' else hi & 65535) << 16)
        if op == 's_addk_i32':
            r = signed(self.s[a[0][1]], 32)+signed(a[1][1], 16)
            self.scc = int(not -2**31 <= r < 2**31)
            return self.ss(a[0], r)
        if op in ('s_add_u32', 's_addc_u32', 's_sub_u32', 's_subb_u32'):
            r = g(1)+g(2)+(self.scc if 'addc' in op else 0) if 'add' in op else g(1)-g(2)-(self.scc if 'subb' in op else 0)
            self.scc = int(r > M32 or r < 0)
            return self.ss(a[0], r)
        if op in ('s_add_i32', 's_sub_i32'):
            r = i(1)+i(2) if 'add' in op else i(1)-i(2)
            self.scc = int(not -2**31 <= r < 2**31)
            return self.ss(a[0], r)
        if op[:5] in ('s_min', 's_max'):
            x, y = (i(1), i(2)) if op.endswith('i32') else (g(1), g(2))
            self.scc = int(x < y if 'min' in op else x > y)
            return self.ss(a[0], x if self.scc else y)
        if op in ('s_bfe_u32', 's_bfe_i32'):
            o, w = g(2) & 31, g(2) >> 16 & 127
            r = g(1) >> o & (1 << w)-1
            r = signed(r, w) if op.endswith('i32') and w else r
        elif op == 's_abs_i32':
            r = abs(i(1))
        elif re.match(r's_lshl\d_add_u32', op):
            r = (g(1) << int(op[6]))+g(2)
            self.scc = int(r > M32)
            return self.ss(a[0], r)
        elif op in ('s_bfm_b32', 's_bfm_b64'):
            return self.ss(a[0], (1 << (self.gs(a[1]) & 63))-1 << (self.gs(a[2]) & 63), n)
        elif op in ('s_ff1_i32_b32', 's_ff1_i32_b64', 's_flbit_i32_b32', 's_bcnt1_i32_b32', 's_bcnt1_i32_b64'):
            x = self.gs(a[1], 2 if op.endswith('b64') else 1)
            if 'bcnt' in op:
                r = bin(x).count('1')
                self.scc = int(r != 0)
            else:
                r = -1 if not x else (x & -x).bit_length()-1 if 'ff1' in op else 32-x.bit_length()
            return self.ss(a[0], r)
        elif op in ('s_sext_i32_i16', 's_sext_i32_i8'):
            return self.ss(a[0], signed(g(1), int(op.split('_i')[-1])))
        elif op in ('s_brev_b32',):
            return self.ss(a[0], int(f'{g(1):032b}'[::-1], 2))
        else:
            k = op[2:op.rindex('_')]
            sh = self.gs(a[2]) & (63 if wide else 31) if len(a) > 2 and 'sh' in k else 0
            y = g(2) if len(a) > 2 and not sh and 'sh' not in k else 0
            x = g(1)
            table = {'and': lambda: x & y, 'or': lambda: x | y, 'xor': lambda: x ^ y, 'andn2': lambda: x & ~y, 'orn2': lambda: x | ~y, 'nand': lambda: ~(x & y),
                     'nor': lambda: ~(x | y), 'xnor': lambda: ~(x ^ y), 'not': lambda: ~x, 'lshl': lambda: x << sh, 'lshr': lambda: x >> sh, 'ashr': lambda: signed(x, 64 if wide else 32) >> sh}
            if k not in table:
                raise NotImplementedError(op)
            r = table[k]()
        r &= mask
        self.scc = int(r != 0)
        self.ss(a[0], r, n)

    def vector(self, c, op, a):
        m = c.mods
        if op == 'v_nop':
            return
        if op == 'v_readfirstlane_b32':
            e = np.flatnonzero(self.ex)
            return self.ss(a[0], int(self.gu(a[1])[e[0] if len(e) else 0]))
        if op == 'v_readlane_b32':
            return self.ss(a[0], int(self.v[a[1][1]][self.gs(a[2]) & 63]))
        if op == 'v_writelane_b32':
            self.v[a[0][1]][self.gs(a[2]) & 63] = self.gs(a[1])
            return
        src = a[1:]
        first = None
        if 'dpp' in c.op:
            x = self.gu(src[0])
            if 'quad_perm' in m:
                q = [int(t) for t in m['quad_perm'].strip('[]').split(',')]
                idx, ok = LANES//4*4+np.array(q)[LANES % 4], np.ones(64, bool)
            else:
                row, n = LANES//16*16, 0
                k = next(k for k in m if k.startswith(('row_', 'wave_')))
                n = int(m[k]) if m[k] is not True else 0
                p = LANES % 16
                idx, ok = {'row_shr': (row+p-n, p >= n), 'row_shl': (row+p+n, p+n < 16), 'row_ror': (row+(p-n) % 16, p >= 0), 'row_mirror': (row+15-p, p >= 0), 'row_half_mirror': (LANES ^ 7, p >= 0),
                           'row_bcast': (np.maximum(row-1, 0), row > 0)}[k]
            first = np.where(ok, x[np.clip(idx, 0, 63)], 0).astype(U)
        sel = lambda x, k: x if k in (None, 'DWORD') else (x >> U(8*int(k[-1])) & U(255) if k.startswith('BYTE') else x >> U(16*int(k[-1])) & U(65535))

        def u(k, part=0):
            x = first if first is not None and k == 0 else self.gu(src[k], part)
            if 'sdwa' not in c.op:
                return x
            x = sel(x, m.get(f'src{k}_sel'))
            if src[k][4] == 'sext':
                n = {'B': 8, 'W': 16}.get(m.get(f'src{k}_sel', 'D')[0], 32)
                x = ((x.astype(np.int64) ^ (1 << n-1))-(1 << n-1)).astype(I).view(U)
            return x
        i = lambda k: u(k).view(I)
        f = lambda k: self.gf(src[k], u(k))

        def out(x):
            x = x.view(U) if x.dtype == F else x.astype(U)
            if m.get('clamp') and x.dtype == U and op.endswith('f32'):
                x = np.clip(x.view(F), 0, 1).view(U)
            d = m.get('dst_sel')
            if d not in (None, 'DWORD'):
                sh, w = (8*int(d[-1]), 255) if d.startswith('BYTE') else (16*int(d[-1]), 65535)
                keep = self.v[a[0][1]] if m.get('dst_unused') == 'UNUSED_PRESERVE' else np.zeros(64, U)
                x = keep & U(~(w << sh) & M32) | (x & U(w)) << U(sh)
            self.put(a[0], x)
        if op.startswith(('v_cmp_', 'v_cmpx_')):
            _, _, rel, ty = op.split('_')
            if ty == 'class':
                raise NotImplementedError(op)
            if ty in ('u64', 'i64'):
                x, y = (u(k).astype(np.uint64) | u(k, 1).astype(np.uint64) << np.uint64(32) for k in (0, 1))
                x, y = (x.view(np.int64), y.view(np.int64)) if ty == 'i64' else (x, y)
            elif ty in ('u16', 'i16'):
                x, y = ((u(k) & U(65535)).astype(np.uint16) for k in (0, 1))
                x, y = (x.view(np.int16), y.view(np.int16)) if ty == 'i16' else (x, y)
            else:
                x, y = {'u32': (u, u), 'i32': (i, i), 'f32': (f, f)}[ty][0](0), {'u32': u, 'i32': i, 'f32': f}[ty](1)
            r = {'eq': x == y, 'ne': x != y, 'lg': x != y, 'neq': x != y, 'gt': x > y, 'ge': x >= y, 'lt': x < y, 'le': x <= y,
                 'ngt': ~(x > y), 'nge': ~(x >= y), 'nlt': ~(x < y), 'nle': ~(x <= y), 'u': x != x, 'o': (x == x) & (y == y)}[rel]
            r = pack(np.asarray(r) & self.ex)
            self.ss(a[0], r, 2)
            if op.startswith('v_cmpx'):
                self.ss(('s', 126), r, 2)
            return
        if op == 'v_cndmask_b32':
            return out(np.where(bits(self.gs(src[2], 2)), u(1), u(0)))
        if op in ('v_add_co_u32', 'v_sub_co_u32', 'v_addc_co_u32', 'v_subb_co_u32', 'v_subrev_co_u32'):
            x, y = (self.gu(o).astype(np.int64) for o in a[2:4])
            x, y = (y, x) if 'rev' in op else (x, y)
            ci = bits(self.gs(a[4], 2)).astype(np.int64) if len(a) > 4 else 0
            r = x+y+ci if 'add' in op else x-y-ci
            self.put(a[0], (r & M32).astype(U))
            self.ss(a[1], pack(((r > M32) | (r < 0)) & self.ex), 2)
            return
        if op in ('v_lshlrev_b64', 'v_lshrrev_b64'):
            x = u(1).astype(np.uint64) | u(1, 1).astype(np.uint64) << np.uint64(32)
            sh = (u(0) & U(63)).astype(np.uint64)
            r = x << sh if 'lshl' in op else x >> sh
            self.put(a[0], (r & np.uint64(M32)).astype(U))
            return self.put(a[0], (r >> np.uint64(32)).astype(U), 1)
        if op == 'v_mad_u64_u32':
            s = a[2:]
            z = self.gu(s[2]).astype(np.uint64) | self.gu(s[2], 1).astype(np.uint64) << np.uint64(32)
            r = self.gu(s[0]).astype(np.uint64)*self.gu(s[1]).astype(np.uint64)+z
            self.put(a[0], (r & np.uint64(M32)).astype(U))
            return self.put(a[0], (r >> np.uint64(32)).astype(U), 1)
        if op == 'v_div_scale_f32':
            self.put(a[0], self.gu(a[2]))
            return self.ss(a[1], 0, 2)
        d = lambda: self.v[a[0][1]]
        u24 = lambda k: u(k) & U(0xffffff)
        i24 = lambda k: (i(k) << 8) >> 8

        def mix(k):
            hi, lo = (([int(t) for t in m.get(n, '[0,0,0]').strip('[]').split(',')]) for n in ('op_sel_hi', 'op_sel'))
            x = self.gu(src[k])
            y = f16(x >> U(16) if lo[k] else x) if hi[k] else x.view(F)
            y = np.abs(y) if src[k][4] else y
            return -y if src[k][3] else y

        def half(y):
            return y.astype(np.float16).view(np.uint16).astype(U)

        def dot(n, w, x, y):
            s = 0
            for k in range(n):
                p, q = ((t >> U(w*k) & U((1 << w)-1)).astype(I) for t in (x, y))
                s = s+((p ^ (1 << w-1))-(1 << w-1))*((q ^ (1 << w-1))-(1 << w-1))
            return s
        sh = lambda k: u(k) & U(31)
        table = {
            'v_mov_b32': lambda: u(0), 'v_not_b32': lambda: ~u(0), 'v_add_u32': lambda: u(0)+u(1), 'v_sub_u32': lambda: u(0)-u(1), 'v_subrev_u32': lambda: u(1)-u(0),
            'v_mul_lo_u32': lambda: u(0)*u(1), 'v_mul_hi_u32': lambda: (u(0).astype(np.uint64)*u(1).astype(np.uint64) >> np.uint64(32)).astype(U),
            'v_mul_u32_u24': lambda: u24(0)*u24(1), 'v_mul_i32_i24': lambda: (i24(0)*i24(1)).view(U), 'v_mad_u32_u24': lambda: u24(0)*u24(1)+u(2), 'v_mad_i32_i24': lambda: (i24(0)*i24(1)).view(U)+u(2),
            'v_and_b32': lambda: u(0) & u(1), 'v_or_b32': lambda: u(0) | u(1), 'v_xor_b32': lambda: u(0) ^ u(1), 'v_or3_b32': lambda: u(0) | u(1) | u(2), 'v_and_or_b32': lambda: u(0) & u(1) | u(2),
            'v_lshlrev_b32': lambda: u(1) << sh(0), 'v_lshrrev_b32': lambda: u(1) >> sh(0), 'v_ashrrev_i32': lambda: (i(1) >> sh(0).astype(I)).view(U), 'v_lshl_or_b32': lambda: u(0) << sh(1) | u(2),
            'v_lshl_add_u32': lambda: (u(0) << sh(1))+u(2), 'v_add_lshl_u32': lambda: u(0)+u(1) << sh(2), 'v_add3_u32': lambda: u(0)+u(1)+u(2), 'v_xad_u32': lambda: (u(0) ^ u(1))+u(2),
            'v_bfe_u32': lambda: u(0) >> sh(1) & (U(1) << sh(2))-U(1), 'v_bfe_i32': lambda: ((i(0) << (32-sh(1).astype(I)-sh(2).astype(I))) >> (32-sh(2).astype(I))).view(U),
            'v_bfi_b32': lambda: u(0) & u(1) | ~u(0) & u(2), 'v_alignbit_b32': lambda: ((u(0).astype(np.uint64) << np.uint64(32) | u(1).astype(np.uint64)) >> sh(2).astype(np.uint64)).astype(U),
            'v_alignbyte_b32': lambda: ((u(0).astype(np.uint64) << np.uint64(32) | u(1).astype(np.uint64)) >> (U(8)*(u(2) & U(3))).astype(np.uint64)).astype(U),
            'v_min_u32': lambda: np.minimum(u(0), u(1)), 'v_max_u32': lambda: np.maximum(u(0), u(1)), 'v_min_i32': lambda: np.minimum(i(0), i(1)), 'v_max_i32': lambda: np.maximum(i(0), i(1)),
            'v_max3_u32': lambda: np.maximum(np.maximum(u(0), u(1)), u(2)), 'v_min3_u32': lambda: np.minimum(np.minimum(u(0), u(1)), u(2)), 'v_med3_i32': lambda: np.maximum(np.minimum(i(0), i(1)), np.minimum(np.maximum(i(0), i(1)), i(2))),
            'v_add_u16': lambda: u(0)+u(1) & U(65535), 'v_sub_u16': lambda: u(0)-u(1) & U(65535), 'v_mul_lo_u16': lambda: (u(0) & U(65535))*(u(1) & U(65535)) & U(65535), 'v_lshrrev_b16': lambda: (u(1) & U(65535)) >> (u(0) & U(15)), 'v_lshlrev_b16': lambda: u(1) << (u(0) & U(15)) & U(65535),
            'v_mbcnt_lo_u32_b32': lambda: self.mbcnt(src[0], 0)+u(1), 'v_mbcnt_hi_u32_b32': lambda: self.mbcnt(src[0], 32)+u(1), 'v_bcnt_u32_b32': lambda: np.array([bin(int(t)).count('1') for t in u(0)], U)+u(1),
            'v_ffbl_b32': lambda: np.array([(int(t) & -int(t)).bit_length()-1 if t else M32 for t in u(0)], U), 'v_ffbh_u32': lambda: np.array([32-int(t).bit_length() if t else M32 for t in u(0)], U), 'v_bfrev_b32': lambda: np.array([int(f'{int(t):032b}'[::-1], 2) for t in u(0)], U),
            'v_bfm_b32': lambda: ((U(1) << sh(0))-U(1)) << sh(1), 'v_dot4_i32_i8': lambda: (dot(4, 8, u(0), u(1))+i(2)).view(U), 'v_dot8_i32_i4': lambda: (dot(8, 4, u(0), u(1))+i(2)).view(U), 'v_dot4c_i32_i8': lambda: (dot(4, 8, u(0), u(1))+d().view(I)).view(U),
            'v_add_f32': lambda: f(0)+f(1), 'v_sub_f32': lambda: f(0)-f(1), 'v_subrev_f32': lambda: f(1)-f(0), 'v_mul_f32': lambda: f(0)*f(1), 'v_mul_legacy_f32': lambda: f(0)*f(1), 'v_fma_f32': lambda: f(0)*f(1)+f(2), 'v_mad_f32': lambda: f(0)*f(1)+f(2),
            'v_fmac_f32': lambda: f(0)*f(1)+d().view(F), 'v_mac_f32': lambda: f(0)*f(1)+d().view(F), 'v_max_f32': lambda: np.fmax(f(0), f(1)), 'v_min_f32': lambda: np.fmin(f(0), f(1)), 'v_med3_f32': lambda: np.fmax(np.fmin(f(0), f(1)), np.fmin(np.fmax(f(0), f(1)), f(2))),
            'v_max3_f32': lambda: np.fmax(np.fmax(f(0), f(1)), f(2)), 'v_min3_f32': lambda: np.fmin(np.fmin(f(0), f(1)), f(2)),
            'v_fmaak_f32': lambda: f(0)*f(1)+f(2), 'v_fmamk_f32': lambda: f(0)*f(1)+f(2), 'v_madak_f32': lambda: f(0)*f(1)+f(2), 'v_madmk_f32': lambda: f(0)*f(1)+f(2),
            'v_rcp_f32': lambda: F(1)/f(0), 'v_rcp_iflag_f32': lambda: F(1)/f(0), 'v_sqrt_f32': lambda: np.sqrt(f(0)), 'v_rsq_f32': lambda: F(1)/np.sqrt(f(0)), 'v_exp_f32': lambda: np.exp2(f(0)), 'v_log_f32': lambda: np.log2(f(0)), 'v_rndne_f32': lambda: np.rint(f(0)), 'v_floor_f32': lambda: np.floor(f(0)), 'v_trunc_f32': lambda: np.trunc(f(0)), 'v_ceil_f32': lambda: np.ceil(f(0)), 'v_fract_f32': lambda: f(0)-np.floor(f(0)), 'v_ldexp_f32': lambda: np.ldexp(f(0), i(1)).astype(F),
            'v_sin_f32': lambda: np.sin(f(0)*F(2*np.pi)), 'v_cos_f32': lambda: np.cos(f(0)*F(2*np.pi)),
            'v_div_fmas_f32': lambda: f(0)*f(1)+f(2), 'v_div_fixup_f32': lambda: f(2)/f(1),
            'v_cvt_f32_u32': lambda: u(0).astype(F), 'v_cvt_f32_i32': lambda: self.sx(u(0), m).astype(F), 'v_cvt_u32_f32': lambda: np.clip(np.nan_to_num(f(0)), 0, 4294967040).astype(U), 'v_cvt_i32_f32': lambda: np.clip(np.nan_to_num(f(0)), -2147483648, 2147483520).astype(I), 'v_cvt_rpi_i32_f32': lambda: np.floor(np.nan_to_num(f(0))+F(.5)).astype(I), 'v_cvt_flr_i32_f32': lambda: np.floor(np.nan_to_num(f(0))).astype(I),
            'v_cvt_f32_f16': lambda: f16(u(0))*(F(-1) if src[0][3] else F(1)), 'v_cvt_f16_f32': lambda: half(f(0)),
            'v_fma_mix_f32': lambda: mix(0)*mix(1)+mix(2), 'v_fma_mixlo_f16': lambda: d() & U(0xffff0000) | half(mix(0)*mix(1)+mix(2)), 'v_fma_mixhi_f16': lambda: d() & U(0xffff) | half(mix(0)*mix(1)+mix(2)) << U(16),
            'v_perm_b32': lambda: self.perm(u(0), u(1), u(2)), 'v_dot2_f32_f16': lambda: f16(u(0))*f16(u(1))+f16(u(0) >> U(16))*f16(u(1) >> U(16))+f(2), 'v_dot2c_f32_f16': lambda: f16(u(0))*f16(u(1))+f16(u(0) >> U(16))*f16(u(1) >> U(16))+d().view(F),
            'v_pk_add_u16': lambda: (u(0)+u(1) & U(65535)) | ((u(0) >> U(16))+(u(1) >> U(16)) & U(65535)) << U(16),
        }
        for b in range(4):
            table[f'v_cvt_f32_ubyte{b}'] = lambda b=b: (u(0) >> U(8*b) & U(255)).astype(F)
        if op.startswith('v_pk_') and op not in table:
            table[op] = lambda: u(0)           # packed 16-bit data values, never addresses
        if op.endswith('_f16') and op not in table:
            table[op] = lambda: u(0) & U(65535)
        if op not in table:
            raise NotImplementedError(f'{c.op} {c.text}')
        out(np.asarray(table[op]()))

    def sx(self, x, m):
        return x.view(I)

    def mbcnt(self, o, lo):
        mask = self.gs(o)
        return np.array([bin(mask & ((1 << min(32, max(0, l-lo)))-1)).count('1') for l in range(64)], U)

    def perm(self, hi, lo, s):
        x = hi.astype(np.uint64) << np.uint64(32) | lo.astype(np.uint64)
        r = np.zeros(64, U)
        for b in range(4):
            k = s >> U(8*b) & U(255)
            y = np.where(k < 8, x >> (np.minimum(k, 7)*U(8)).astype(np.uint64) & np.uint64(255), np.where(k == 12, 0, 255)).astype(U)
            r |= y << U(8*b)
        return r

    def memory(self, c, op, a):
        e, m = np.flatnonzero(self.ex), c.mods
        if op.startswith('ds_'):
            return self.local(c, op, a, e)
        size = {'dwordx4': 16, 'dwordx3': 12, 'dwordx2': 8, 'dword': 4, 'ubyte': 1, 'sbyte': 1, 'ushort': 2, 'sshort': 2, 'short': 2, 'byte': 1}
        write, atomic = '_store_' in op, '_atomic_' in op
        kind = op.split('_')[2]
        d16 = 'd16' in op
        n = 4 if atomic else size.get(kind, 0)
        if atomic and op.endswith('_x2'):
            n = 8
        if not n:
            raise NotImplementedError(op)
        off = int(m.get('offset', 0))
        if op.startswith(('global_', 'flat_')):
            k = 1 if write or (atomic and 'glc' not in m) else 1
            addr_op, data_op, sbase = (a[0], a[1], a[2] if len(a) > 2 else None) if write or (atomic and len(a) <= 3 and 'glc' not in m) else (a[1], a[0], a[2] if len(a) > 2 else None)
            if atomic and 'glc' in m:
                addr_op, data_op, sbase = a[1], a[2], a[3] if len(a) > 3 else None
            if sbase is not None and sbase[0] == 's':
                ad = self.v[addr_op[1]].astype(np.uint64)+np.uint64(self.gs(sbase, 2))
            else:
                ad = self.v[addr_op[1]].astype(np.uint64) | self.v[addr_op[1]+1].astype(np.uint64) << np.uint64(32)
            ad = (ad.astype(np.int64)+off).astype(np.uint64)
        else:                                   # buffer, raw addressing without swizzle
            data_op, rs = a[0], a[2]
            base = self.gs(rs, 2)
            stride, base = base >> 48 & 0x3fff, base & (1 << 48)-1
            ad = np.full(64, base+off+self.gs(a[3]), np.uint64)
            v = a[1]
            if m.get('idxen'):
                ad = ad+self.v[v[1]].astype(np.uint64)*np.uint64(stride)
            if m.get('offen'):
                ad = ad+self.v[v[1]+(1 if m.get('idxen') else 0)].astype(np.uint64)
        ad = ad[e]
        lines = np.unique(np.concatenate([ad >> np.uint64(6), ad+np.uint64(n-1) >> np.uint64(6)])) if len(e) else ad
        self.trace.append(('st' if write else 'at' if atomic else 'ld', lines, n*len(e), None))
        if atomic:
            old = self.mem.read(ad, n)
            new = old.copy().view(U)[:, 0].astype(np.uint64)
            for q, l in enumerate(e):           # sequential, only 32-bit add/sub/or/swap
                x = int(self.v[data_op[1]][l])
                was = int(self.mem.read(ad[q:q+1], 4).view(U)[0, 0])
                r = {'add': was+x, 'sub': was-x, 'or': was | x, 'and': was & x, 'swap': x, 'umax': max(was, x)}.get(kind)
                if r is None:
                    raise NotImplementedError(op)
                self.mem.write(ad[q:q+1], np.array([r & M32], U).view(np.uint8)[None])
                new[q] = was
            if 'glc' in m:
                self.v[a[0][1]][e] = new.astype(U)
            return
        if write:
            w = self.v[data_op[1]:data_op[1]+(n+3)//4][:, e].T.copy()
            if d16 and 'hi' in op:
                w >>= U(16)
            return self.mem.write(ad, np.ascontiguousarray(w).view(np.uint8).reshape(len(e), -1)[:, :n])
        b = self.mem.read(ad, n)
        if n >= 4:
            w = b.view(U)
            for k in range(n//4):
                self.v[data_op[1]+k][e] = w[:, k]
        else:
            x = b[:, 0].astype(U) if n == 1 else b.view(np.uint16)[:, 0].astype(U)
            if kind[0] == 's' and kind != 'short':
                x = ((x.astype(I) ^ (1 << 8*n-1))-(1 << 8*n-1)).view(U)
            r = self.v[data_op[1]]
            r[e] = (r[e] & U(0xffff) | x << U(16) if 'hi' in op else r[e] & U(0xffff0000) | x & U(0xffff)) if d16 else x

    def local(self, c, op, a, e):
        m = c.mods
        if op in ('ds_swizzle_b32', 'ds_bpermute_b32', 'ds_permute_b32'):
            self.trace.append(('l', 'perm', None, None))
            if op == 'ds_bpermute_b32':
                x = self.gu(a[2])[(self.gu(a[1]) >> U(2) & U(63)).astype(np.int64)]
            elif op == 'ds_permute_b32':
                x = np.zeros(64, U)
                x[(self.gu(a[1])[e] >> U(2) & U(63)).astype(np.int64)] = self.gu(a[2])[e]
            else:
                t = re.search(r'offset:(.*)$', c.text)[1]
                q = re.findall(r'-?\d+', t)
                if t.startswith('swizzle(QUAD_PERM'):
                    idx = LANES//4*4+np.array([int(z) for z in q[:4]])[LANES % 4]
                elif t.startswith('swizzle(BITMASK_PERM'):
                    s = re.search(r'"(\w+)"', t)[1]
                    idx = LANES.copy()
                    for b, z in enumerate(reversed(s)):
                        idx = idx & ~(1 << b) if z == '0' else idx | 1 << b if z == '1' else idx ^ 1 << b if z == 'i' else idx
                elif t.startswith('swizzle(BROADCAST'):
                    idx = LANES//int(q[0])*int(q[0])+int(q[1])
                elif t.startswith('swizzle(SWAP'):
                    idx = LANES ^ int(q[0])
                elif t.startswith('swizzle(REVERSE'):
                    idx = LANES ^ int(q[0])-1
                else:
                    z = int(t, 0)
                    idx = LANES//4*4+np.array([z >> 2*b & 3 for b in range(4)])[LANES % 4] if z & 0x8000 else LANES & ~31 | ((LANES & (z & 31) | z >> 5 & 31) ^ z >> 10 & 31)
                x = self.gu(a[1])[idx]
            return self.put(a[0], x)
        write = 'write' in op
        t = re.match(r'ds_(?:read|write)(2?)(st64)?_([biu])(\d+)', op)
        if not t:
            raise NotImplementedError(op)
        two, st64, _, w = t[1], t[2], t[3], int(t[4])
        n = w//8
        addr_op = a[0] if write else a[1]
        ad = self.gu(addr_op).astype(np.int64)
        offs = [int(m.get('offset0', 0))*n*(64 if st64 else 1), int(m.get('offset1', 0))*n*(64 if st64 else 1)] if two else [int(m.get('offset', 0))]
        banks = np.concatenate([(ad[e]+o)//4+k for o in offs for k in range(max(1, n//4))]) if len(e) else np.zeros(1, np.int64)
        self.trace.append(('l', 'write' if write else 'read', n*len(offs), banks.astype(np.int32)))
        for q, o in enumerate(offs):
            p = ((ad[e]+o)[:, None]+np.arange(n)) % len(self.lds)
            if write:
                d = a[1+q]
                x = self.v[d[1]:d[1]+max(1, n//4)][:, e].T.copy()
                self.lds[p] = np.ascontiguousarray(x).view(np.uint8).reshape(len(e), -1)[:, :n]
            else:
                b = self.lds[p]
                if n >= 4:
                    x = b.view(U)
                    for k in range(n//4):
                        self.v[a[0][1]+q*(n//4)+k][e] = x[:, k]
                else:
                    x = b[:, 0].astype(U) if n == 1 else b.view(np.uint16)[:, 0].astype(U)
                    self.v[a[0][1]][e] = ((x.astype(I) ^ (1 << w-1))-(1 << w-1)).view(U) if t[3] == 'i' else x


def run_group(code, name, group, local, grid, kernarg, mem, limit=400000, lds_bytes=0):
    """One work group; local and grid in work items. Returns the instruction list of every wave."""
    kd = code.kd[name]
    lds, scratch = struct.unpack_from('<II', kd)
    lds = max(lds, lds_bytes)
    rsrc1, rsrc2, prop = struct.unpack_from('<IIH', kd, 48)
    if scratch:
        raise NotImplementedError('kernel with scratch memory')
    ka, dp = 0x7000_0000_0000, 0x7100_0000_0000
    mem.seg = [s for s in mem.seg if s[0] not in (ka, dp)]
    # hidden arguments: block counts and group sizes of code object version 5 follow the explicit ones when the caller adds them
    mem.add(ka, bytes(kernarg)+bytes(max(0, 512-len(kernarg))))
    mem.add(dp, struct.pack('<HHHHHHIIIIIQQQQ', 0, 3, *local, 0, *grid, 0, lds, 0, ka, 0, 0)+bytes(64))
    s = []
    for bit, val in ((0, [0, 0, 0, 0]), (1, [dp & M32, dp >> 32]), (2, [0, 0]), (3, [ka & M32, ka >> 32]), (4, [0, 0]), (5, [0, 0]), (6, [0])):
        if prop >> bit & 1:
            s += val
    s += [0]*(((rsrc2 >> 1) & 31)-len(s))
    for k in range(3):
        if rsrc2 >> 7+k & 1:
            s.append(group[k])
    if rsrc2 >> 10 & 1:
        s.append(0)
    items = local[0]*local[1]*local[2]
    sym = code.start[name]
    mem_lds = np.zeros(max(lds, 4), np.uint8)
    waves = []
    for w in range((items+63)//64):
        i = np.arange(64)+64*w
        x = Wave(code, sym, s, [i % local[0], i//local[0] % local[1], i//(local[0]*local[1])], mem, mem_lds)
        live = int((i < items).sum())
        x.s[126], x.s[127] = ((1 << live)-1) & M32, ((1 << live)-1) >> 32
        waves.append(x)
    while not all(w.done for w in waves):
        for w in waves:
            n = 0
            while not w.done and w.step() != 'barrier':
                n += 1
                if n > limit:
                    raise RuntimeError(f'{name}: no end after {limit} instructions, waiting for another group?')
    return [w.trace for w in waves], dict(lds=lds, vgpr=((rsrc1 & 63)+1)*4)
