"""Build a header-faithful probe checkpoint dir: real shards are symlinked (read-only), every shard that is not
downloaded yet is replaced by a stub safetensors file declaring each tensor name from the real index as F32[1].
Only tensor NAMES matter to desc::from_safetensors' per-layer classification; real shapes are kept where available."""
import json, os, struct, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
idx = json.load(open(f'{src}/model.safetensors.index.json'))
for f in ('config.json', 'model.safetensors.index.json'):  # config.json is used UNflattened (nested text_config)
    d = f'{dst}/{f}'
    if os.path.lexists(d): os.remove(d)
    os.symlink(f'{src}/{f}', d)
by_shard = {}
for name, shard in idx['weight_map'].items(): by_shard.setdefault(shard, []).append(name)
def complete(path):
    # a shard still being downloaded has a valid header but a short payload: treat it as missing
    try:
        sz = os.path.getsize(path)
        with open(path, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]; hdr = json.loads(fh.read(n))
        end = max([v['data_offsets'][1] for k, v in hdr.items() if k != '__metadata__'] + [0])
        return 8 + n + end <= sz
    except Exception:
        return False
real = stub = 0
for shard, names in sorted(by_shard.items()):
    d = f'{dst}/{shard}'
    if os.path.lexists(d): os.remove(d)
    if complete(f'{src}/{shard}'):
        os.symlink(f'{src}/{shard}', d); real += 1; continue
    hdr, off = {}, 0
    for n in names:
        hdr[n] = {'dtype': 'F32', 'shape': [1], 'data_offsets': [off, off + 4]}; off += 4
    h = json.dumps(hdr).encode(); h += b' ' * (-len(h) % 8)
    with open(d, 'wb') as fh: fh.write(struct.pack('<Q', len(h)) + h + b'\0' * off)
    stub += 1
print(f'probe ckpt: {real} real shards, {stub} stub shards -> {dst}')
