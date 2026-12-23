# SPDX-License-Identifier: AGPL-3.0-only
"""Independent, bounded GGUF and Engram reads for the CPU T1 oracle."""
import ctypes as C
import json
from pathlib import Path
import struct
import zlib
import torch

BLOCK = {0:(1,4), 30:(1,2), 8:(32,34), 13:(256,176), 16:(256,66),
         17:(256,74), 19:(256,50), 22:(256,82), 29:(256,56)}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def header(f):
    def get(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))

    def string():
        size, = get('Q')
        require(size < 1<<24, 'string size')
        return f.read(size)

    def skip(t, n):
        if t == 8:
            for _ in range(n):
                f.seek(get('Q')[0], 1)
        elif t == 9:
            require(n == 1, 'nested array')
            skip(*get('IQ'))
        else:
            f.seek(n * (1,1,2,2,4,4,4,1,0,0,8,8,8)[t], 1)

    magic, version, nt, nk = get('4sIQQ')
    require(magic == b'GGUF' and version == 3, 'GGUF version')
    align = 32
    for _ in range(nk):
        name, t = string(), get('I')[0]
        if name == b'general.alignment':
            require(t == 4, 'alignment type')
            align, = get('I')
        else:
            skip(t, 1)
    ts = []
    for _ in range(nt):
        name, nd = string().decode(), get('I')[0]
        require(1 <= nd <= 3, name)
        shape = get('Q'*nd)[::-1]
        kind, offset = get('IQ')
        ts.append((name, shape, kind, offset))
    start = (f.tell()+align-1)//align*align
    for name, shape, kind, off in ts:
        yield name, (Path(f.name), shape, kind, start+off)


class Weights:
    def __init__(self, root, lib):
        root = Path(root).resolve()
        require((root/'VERIFIED').is_file() and not list(root.glob('*.aria2')), 'not VERIFIED or downloading')
        self.table = {}
        files = sorted(root.glob('*-of-00005.g' 'guf'))
        require(len(files) == 5, 'expected five shards')
        self.identity = [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in files]
        for path in files:
            with path.open('rb') as f:
                for name, t in header(f):
                    require(name not in self.table, name)
                    self.table[name] = t
        self.decode = C.CDLL(str(Path(lib).resolve())).t1_decode
        self.decode.argtypes = [C.c_int,C.c_void_p,C.c_void_p,C.c_int64,C.c_int64,C.c_int64]
        self.decode.restype = C.c_int

    def read(self, name, first=0, count=None):
        path, shape, kind, off = self.table[name]
        b, size = BLOCK[kind]
        cols = shape[-1] if len(shape)>1 else 1
        rows = shape[0] * (shape[1] if len(shape)==3 else 1)
        count = rows-first if count is None else count
        require(cols%b==0 and 0<=first<rows and 0<count<=rows-first and count*cols<=160000000, name)
        stride = cols//b*size
        data = bytearray(count*stride)
        with path.open('rb') as f:
            f.seek(off+first*stride)
            require(f.readinto(data)==len(data), name+' short read')
        if kind in (0,30):
            val = torch.frombuffer(data,dtype=torch.float32 if kind==0 else torch.bfloat16).float()
        else:
            val = torch.empty(count,cols)
            require(self.decode(kind,(C.c_char*len(data)).from_buffer(data),val.data_ptr(),count,cols,len(data)), name+' ggml')
        return val.view(shape if count==rows else (count,cols))


def hashes(tokens, path):
    # Same layout as core/vj_engram_iouring.cpp. 1214 text only, no mask.
    raw = Path(path).read_bytes()
    def u(i):
        return struct.unpack_from('<I',raw,i)[0]
    require([u(i) for i in (12,16,20,24,28,32,36,40,80,84,96,100)] ==
            [2048,129280,99092,4,2,8,256,24,1,14,384006168,384016682], 'hash layout')
    off, size, crc = struct.unpack_from('<QII',raw,2048-24)
    require(zlib.crc32(raw[off:off+size])==crc, 'token map crc')
    history = [u(52)]*3 + [u(off+4*t) for t in tokens]
    ids = []
    for pos in range(len(tokens)):
        for slot in (0,1):
            key = 0
            for lag in range(4):
                mul, = struct.unpack_from('<Q',raw,1136+8*(slot*8+lag))
                key ^= history[pos+3-lag]*mul
                if lag:
                    for h in range(8):
                        j = 4*(slot*32+8*(lag-1)+h)
                        ids.append(u(624+j)+key%u(112+j))
    return torch.tensor(ids).view(-1,2,24)


def features(root, ids, layer):
    slot = (1,14).index(layer)
    path = Path(root)/f'model-000{47+slot}-of-00048.safetensors'
    with path.open('rb', buffering=0) as f:
        n, = struct.unpack('<Q',f.read(8))
        require(n<1<<20, 'Engram header')
        desc = json.loads(f.read(n))
        def rows(suffix, width, dtype):
            meta = desc[f'layers.{layer}.engram.embed.{suffix}']
            require(meta['dtype']==dtype and meta['shape']==[(384006168,384016682)[slot],width], suffix)
            data = bytearray()
            for idx in ids[:,slot].flatten().tolist():
                require(0<=idx<meta['shape'][0], 'Engram index')
                f.seek(8+n+meta['data_offsets'][0]+idx*width)
                data.extend(f.read(width))
            require(len(data)==len(ids)*24*width, 'Engram short read')
            return torch.frombuffer(data,dtype=torch.uint8)
        w = rows('weight',256,'F8_E4M3').view(torch.float8_e4m3fn).float()
        s = rows('scale',8,'F8_E8M0').int()
        require(not (s==255).any(), 'NaN scale')
        return (w.view(-1,32)*torch.exp2((s-127).float())[:,None]).view(len(ids),6144)
