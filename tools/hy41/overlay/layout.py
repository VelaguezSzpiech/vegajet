"""Read-only Q08 layout audit. Never import or execute the legacy downloader."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gguf_slice import parse_gguf_header, align_up

WORK = Path('/srv/ai/work')  # Fixed staging boundary; never use an environment override.
OLD = WORK / 'hy4.1-flash-unbound-q8-overlay'
BASE = WORK / 'hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
BASE_SHA = '1f7946114c3d1c31c5fcee4c3c3d2e734ff3a6a1d3b7f3d1f77e110f901a95a3'
BIN_SHA = '8f1e5377c886b6f9927ed228b805f2a27ef6ed4cab001e08e3af9f45621ea5bf'
TSV_SHA = 'b6d09a756d40e3049fd282a84c45fea62a4122c8c044a78504814e4882667479'
REPO = 'nokeepai/Hy4.1-flash-Unbound-v1.0-GGUF'
REV = '8d96ace875b6aa88e6a5e63922361092b8b846f7'
SHARDS = [dict(path=f'NKQ-Q3_K_M/Hy4.1-flash-Unbound-v1.0-NKQ-Q3_K_M-{i:05}-of-00002.gguf',
               size=size, sha256=sha, header_sha256=header)
          for i, (size, sha, header) in enumerate([
              (44902461248, 'ac4026d5b833b753d9daebbb6574e0e663308c5f13cdf942eb37bb5684dc00c5',
               'c1f36d5ab599ea59c4ff6d39444b1be1233ae7e07f1de574d8d1bff84ea82953'),
              (33647571424, '98088ae7a5d3f12e24f494ebe77338cea18c088c684199aed1e4470a02cabc1e',
               'ba583d0b20d0db2972928a8cdfeca89b737742e80734a246acdd8778d87eba06')], 1)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def strict_json(data):
    def pairs(items):
        obj = dict(items)
        require(len(obj) == len(items), 'duplicate JSON key')
        return obj
    return json.loads(data, object_pairs_hook=pairs)


def sources(metadata):
    require(metadata['id'] == metadata['modelId'] == REPO and metadata['sha'] == REV,
            'foreign revision')
    for s in SHARDS:
        item, = (x for x in metadata['siblings'] if x['rfilename'] == s['path'])
        require(type(item['size']) is type(item['lfs']['size']) is int and
                item['size'] == item['lfs']['size'] == s['size'] and
                item['lfs']['sha256'] == s['sha256'], 'foreign source')


def directory(path, size):
    h = parse_gguf_header(path)
    require(h.version == 3 and h.alignment == 32, 'unsupported GGUF')
    end = 0
    out = {}
    for t in sorted(h.tensors, key=lambda x: x.offset):
        require(t.name not in out and end == t.offset and min(t.dims) > 0, t.name)
        out[t.name] = (t.dims, t.ggml_type, h.data_offset + end, t.nbytes)
        end = align_up(end + t.nbytes, h.alignment)
    require(h.data_offset + end == size, 'wrong shard extent')
    return out


def layout():
    with BASE.open('rb') as f:
        require(BASE.stat().st_size == 72238177280 and sha(f.read(5515968)) ==
                '7810981202db2973478096888428678dcfa034793b806bcf0d64c3029e1f861f', 'base header')
    base = directory(BASE, BASE.stat().st_size)
    src = {}
    for i, shard in enumerate(SHARDS):
        p = OLD / Path(shard['path']).with_suffix('.hdr').name
        require(file_sha(p) == shard['header_sha256'], 'stale local header')
        for name, spec in directory(p, shard['size']).items():
            require(name not in src, 'duplicate source')
            src[name] = (i, *spec)
    require(src.keys() == base.keys(), 'different tensor inventories')
    want = {f'blk.{l}.attn_{x}.weight' for l in range(42)
            for x in ('k_b', 'v_b', 'q_a', 'q_b', 'kv_a_mqa', 'output')}
    want.update(f'blk.{l}.ffn_{x}.weight' for l in range(12, 41)
                for x in ('down_shexp', 'routed_down', 'routed_up'))
    table = (OLD / 'overlay.tsv').read_bytes()
    require(sha(table) == TSV_SHA, 'legacy table')
    rows = []
    old = new = 0
    for line, name in zip(table.decode().splitlines(), sorted(want, key=lambda n: base[n][2]), strict=True):
        dst, length, offset, digest, label = line.split('\t')
        shape, kind, at, size = base[name]
        shard, dims, ty, start, n = src[name]
        x, y, heads, batch = shape
        unit = (x // 32) * 34 * y
        require(name == label and (shape, kind, size) == (dims, ty, n) and kind == 8
                and x % 32 == 0 and batch == 1 and size == heads * unit
                and (at, unit, old) == tuple(map(int, (dst, length, offset))), name)
        layer, field = name.split('.')[1:3]
        if field in ('attn_k_b', 'attn_v_b'):
            h = 32 if int(layer) in (0, *range(1, 42, 4)) else 64
            require(shape == ([192, 512, h, 1] if field == 'attn_k_b' else [512, 256, h, 1]), name)
        else:
            require(heads == 1, name)
        rows.append(dict(name=name, shape=shape, base=at, shard=shard + 1, source=start,
                         size=size, offset=new, legacy=old, prefix=unit, prefix_sha256=digest))
        old += align_up(unit, 4096)
        new += align_up(size, 4096)
    require(old == (OLD / 'overlay.bin').stat().st_size, 'legacy length')
    geometry = ''.join(f"{r['base']}\t{r['size']}\t{r['offset']}\t{r['name']}\n" for r in rows)
    require(sha(geometry.encode()) == '1aac3b0ecadfbd8c2e557b5b240fa0177515dcd8d8079288f81baef132f1ce94',
            'loader geometry mismatch')
    return rows


def verify_old(rows):
    h = hashlib.sha256()
    with (OLD / 'overlay.bin').open('rb') as f:
        for r in rows:
            pad = f.read(r['legacy'] - f.tell())
            data = f.read(r['prefix'])
            require(not any(pad) and sha(data) == r['prefix_sha256'] ==
                    (OLD / 'parts' / r['name']).read_text(), r['name'])
            h.update(pad)
            h.update(data)
        pad = f.read()
        h.update(pad)
        require(not any(pad) and h.hexdigest() == BIN_SHA, 'foreign legacy payload')


def audit(rows, ref):
    heads = []
    expected = []
    for r in rows:
        n = r['shape'][2]
        expected.append(dict(name=r['name'], shape=r['shape'], base_bytes=r['size'], overlay_bytes=r['prefix']))
        if n == 1:
            continue
        for i in range(n):
            delta = i * r['prefix']
            heads.append(dict(name=r['name'], head=i, size=r['prefix'], shard=r['shard'],
                              source=r['source'] + delta, base=r['base'] + delta,
                              offset=r['offset'] + delta, historical=i == 0))
    full = sum(r['size'] for r in rows)
    old = sum(r['prefix'] for r in rows)
    summary = dict(tensor_rows=len(rows), partial_rows=sum(r['size'] != r['prefix'] for r in rows),
                   overlay_bytes=old, base_bytes=full, missing_bytes=full-old,
                   missing_heads=sum(not h['historical'] for h in heads))
    require(all(ref[k] == v for k, v in summary.items()) and expected == ref['rows'], 'campaign mismatch')
    return dict(**summary, planned_bin_bytes=sum(align_up(r['size'], 4096) for r in rows),
                revision=REV, shards=SHARDS, rows=rows, heads=heads)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('metadata', type=Path)
    p.add_argument('reference', type=Path)
    p.add_argument('--verify-old', action='store_true')
    a = p.parse_args()
    sources(strict_json(a.metadata.read_bytes()))
    result = audit(layout(), strict_json(a.reference.read_bytes()))
    if a.verify_old:
        verify_old(result['rows'])
    print(json.dumps(dict(**result, historical_bytes_verified=a.verify_old), indent=2))
