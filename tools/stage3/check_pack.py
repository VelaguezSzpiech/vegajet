"""Read-only DS41 runtime sidecars, Engram backing and single-shard checks."""
import json, sys, struct
from pathlib import Path

p, base, mirror, engram = map(Path, sys.argv[1:])
def need(ok, what):
    if not ok:
        raise SystemExit(f'STOP: {p}: {what}')
for f in ('config.json','tokenizer.json','tokenizer_config.json','encoding'):
    need((p/f).samefile(base/f),f)
need((p/'engram_hash_tables.bin').samefile(engram),'Engram sidecar')
external = json.loads((p/'pack.json').read_bytes())['external']
expected = {f'layers.{i}.engram.embed.{k}' for i in (1,14) for k in ('weight','scale')}
need(len(external)==4 and {r['name'] for r in external}==expected and
     sum(r['bytes'] for r in external)==202758032400,'external spans')
for r in external:
    f = mirror/r['shard']
    need(Path(r['mirror'])==mirror and f.samefile(base/r['shard']) and
         0 <= r['shard_offset'] < r['shard_offset']+r['bytes'] <= f.stat().st_size,r['name'])
with (p/'pack.idx').open('rb') as index:
    magic,v,count,size=struct.unpack('<8sIQQ',index.read(28))
need((magic,v)==(b'VJIDX001',1) and count>0 and size==(p/'pack-0000.vjdata').stat().st_size,'index extent')
print('DS41 sidecars, external spans and index extent OK:', p)
