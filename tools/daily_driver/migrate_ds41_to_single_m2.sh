#!/usr/bin/env bash
# Copy only. No mount, format, deletion, in-place link update or automatic cutover.
set -euo pipefail
umask 077
exec python3 -IB - "$0" "$@" <<'PY'
import argparse, ctypes, fcntl, hashlib, json, os, shlex, shutil, stat, struct, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve().parents[1]/'mri'))
from vj_paths import MODELS, ENGRAM, SOURCE, REPO
DATA = REPO/'tests/data'
NAMES = {'giga':'v4.1-flash-1214-giga-fitq','recipe-e':'v4.1-flash-1214-recipe-e'}
EXTERNAL = {47:1,48:14}
EXTERNAL_BYTES = 202758032400
ASSETS = {'engram_hash_tables.bin':'e938a7733e7757195f6be1384230c57fd0c599e61471aef906d4a0e034be5459',
          'dspark_shortlist_32k.bin':'9f593e907aa974106dd6b934c2c5d3f22c05c86e8a7ccf013c2a78ecac7bb01f'}
GIB = 1<<30
RESERVE = 4*GIB

def need(ok, what):
    if not ok: raise ValueError(what)

def unique(pairs):
    obj = dict(pairs)
    need(len(pairs)==len(obj),'duplicate JSON key')
    return obj

def stamp(path):
    s = path.stat()
    need(stat.S_ISREG(s.st_mode), f'not regular: {path}')
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def verified(pack):
    marker = pack/'PACK_VERIFIED'
    return marker.is_file() and not marker.is_symlink()

def inspect_mirror(meta):
    rows = {r['name']:r for r in meta['external']}
    need(len(meta['external'])==len(rows)==4, 'expected exactly four external Engram entries')
    for i,layer in EXTERNAL.items():
        name = f'model-{i:05d}-of-00048.safetensors'
        shard = ENGRAM/name
        need(not shard.is_symlink() and (SOURCE/name).samefile(shard), f'wrong source for {name}')
        with shard.open('rb') as f:
            hlen = int.from_bytes(f.read(8),'little')
            need(0<hlen<1048576, f'invalid header: {name}')
            header = json.loads(f.read(hlen),object_pairs_hook=unique)
        size = stamp(shard)[2]
        end = max(t['data_offsets'][1] for k,t in header.items() if k!='__metadata__')
        need(end+8+hlen==size, f'truncated/oversize Engram shard: {name}')
        for kind in ('weight','scale'):
            key = f'layers.{layer}.engram.embed.{kind}'
            r = rows[key]
            lo,hi = header[key]['data_offsets']
            need(r['shard']==name and Path(r['mirror'])==ENGRAM and 0<=lo<hi<=end and
                 r['shard_offset']==8+hlen+lo and r['bytes']==hi-lo, f'bad mirror or tensor span: {key}')
    need(sum(r['bytes'] for r in rows.values())==EXTERNAL_BYTES, 'unexpected external bytes')

class Plan:
    def __init__(self, pack, full):
        self.pack = pack
        self.full = full
        self.files = {}    # relative destination -> (resolved input, initial identity)
        self.links = {}    # relative destination -> link text (no blind link copying)
        self.original = pack/'pack.json'
        self.identity = stamp(self.original)
        self.raw = self.original.read_bytes()
        self.meta = json.loads(self.raw,object_pairs_hook=unique)
        need(self.meta['arch']=='deepseek_v41' and self.meta['format']=='vj-sub4-pack' and
             Path(self.meta['source']['dir'])==SOURCE and self.meta['source']['shards']==48,'unexpected architecture/source')
        need(not pack.is_symlink() and not self.original.is_symlink(), 'linked pack or manifest')
        sub = Path(pack.name)
        for name in ('pack.idx','pack-0000.vjdata','inputs.sha256'):
            self.add(pack/name,sub/name)
        extent = self.files[sub/'pack-0000.vjdata'][1][2]
        with (pack/'pack.idx').open('rb') as f:
            magic,version,count,size = struct.unpack('<8sIQQ',f.read(28))
        need((magic,version)==(b'VJIDX001',1) and count>0 and size==extent==self.meta['data']['bytes'] and
             self.meta['data']['shards']==['pack-0000.vjdata'], 'invalid pack index or payload extent')
        if verified(pack): self.add(pack/'PACK_VERIFIED',sub/'PACK_VERIFIED',empty=True)
        # Materialize known sidecars, accepting only the expected original link targets.
        for name in ('config.json','tokenizer.json','tokenizer_config.json','encoding'):
            need((pack/name).samefile(SOURCE/name), f'wrong sidecar: {name}')
            self.links[Path('source')/name] = f'../{pack.name}/{name}'
            if name!='encoding': self.add(SOURCE/name,sub/name)
        enc = SOURCE/'encoding'
        need(enc.is_dir() and not enc.is_symlink() and (enc/'encoding.py').is_file(), 'bad encoding directory')
        for item in enc.rglob('*'):
            need(not item.is_symlink(),f'unexpected nested link: {item}')
            if not item.is_dir(): self.add(item,sub/item.relative_to(SOURCE),empty=True)
        for name,digest in ASSETS.items():
            asset = pack/name
            if name.startswith('dspark') and not os.path.lexists(asset): asset = DATA/name
            if asset.is_symlink(): need(asset.samefile(DATA/name),f'unexpected asset link: {asset}')
            self.add(asset.resolve(strict=True),sub/name)
            need(sha(asset)==digest, f'wrong asset SHA256: {name}')
        # bringup opens the checkpoint set even with a complete pack. Never synthesize
        # zero-filled shards. Use local Engram links and keep the other 46 honest.
        idx = SOURCE/'model.safetensors.index.json'
        self.add(idx,Path('source')/idx.name)
        expected = {f'model-{i:05d}-of-00048.safetensors' for i in range(1,49)}
        need(set(json.loads(idx.read_bytes(),object_pairs_hook=unique)['weight_map'].values())==expected,'unexpected shard index')
        inspect_mirror(self.meta)
        for i in range(1,49):
            name = f'model-{i:05d}-of-00048.safetensors'
            rel = Path('source')/name
            if i in EXTERNAL:
                self.add(ENGRAM/name,Path('engram')/name)
                self.links[rel] = '../engram/'+name
                if os.path.lexists(pack/name):
                    need((pack/name).is_symlink() and (pack/name).samefile(ENGRAM/name),f'bad shard link: {name}')
                    self.links[sub/name] = '../engram/'+name
            elif full: self.add(SOURCE/name,rel)
            else:
                need(not (SOURCE/name).is_symlink() and stamp(SOURCE/name)[2]>0, f'bad checkpoint: {name}')
                self.links[rel] = str(SOURCE/name)
        for item in pack.iterdir():
            if item.is_symlink():
                need(sub/item.name in self.files or sub/item.name in self.links or item.name=='encoding',f'unhandled pack link: {item}')

    def add(self, src, dest, empty=False):
        need(not src.is_symlink() and not dest.is_absolute() and '..' not in dest.parts and
             not any(c in str(dest) for c in '\n\r\\') and dest not in self.files, f'unsafe copy: {src}')
        signature = stamp(src)
        need(empty or signature[2]>0, f'empty file: {src}')
        self.files[dest] = src,signature

    def unchanged(self):
        need(stamp(self.original)==self.identity and self.original.read_bytes()==self.raw, 'pack.json changed')
        for src,signature in self.files.values():
            need(stamp(src)==signature and not src.is_symlink(), f'source changed: {src}')
        if self.pack.name==NAMES['giga']: need(verified(self.pack),'GIGA marker withdrawn')

    def rewritten(self, final):
        meta = json.loads(self.raw)
        meta['source']['dir'] = str(final/'source')
        for row in meta['external']: row['mirror'] = str(final/'engram')
        return (json.dumps(meta,indent=2,allow_nan=False)+'\n').encode()

def copy_verified(src, sig, dest):
    need(stamp(src)==sig, f'changed before copy: {src}')
    digest = hashlib.sha256()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with src.open('rb') as inp, dest.open('xb') as out:
        while chunk := inp.read(8<<20):
            digest.update(chunk); out.write(chunk)
        out.flush(); os.fsync(out.fileno())
    need(stamp(src)==sig and stamp(dest)[2]==sig[2] and sha(dest)==digest.hexdigest(), f'SHA256/size mismatch: {src}')
    return digest.hexdigest()

def write_verified(path, raw):
    with path.open('xb') as f:
        f.write(raw); f.flush(); os.fsync(f.fileno())
    need(path.read_bytes()==raw, f'failed readback: {path}')
    return hashlib.sha256(raw).hexdigest()

def syncdir(path):
    fd = os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def publish(stage, final):
    # Linux RENAME_NOREPLACE: never replace even an empty directory racing us.
    rename = ctypes.CDLL(None,use_errno=True).renameat2
    if rename(-100,os.fsencode(stage),-100,os.fsencode(final),1):
        err = ctypes.get_errno(); raise OSError(err,os.strerror(err),str(final))
    syncdir(final.parent)

def stage_files(plan, stage, final):
    hashes = {}
    for rel,(src,sig) in plan.files.items():
        print(f'Copy + SHA256 readback: {rel} ({sig[2]} bytes)',flush=True)
        hashes[rel] = copy_verified(src,sig,stage/rel)
    for rel,value in plan.links.items():
        p = stage/rel
        p.symlink_to(value)
        need(p.exists() and (Path(value).is_absolute() or p.resolve().is_relative_to(stage.resolve())),f'bad staged link: {p}')
    meta = Path(plan.pack.name)/'pack.json'
    hashes[meta] = write_verified(stage/meta,plan.rewritten(final))
    hashes[Path('pack.json.original')] = write_verified(stage/'pack.json.original',plan.raw)
    receipt = dict(source_pack=str(plan.pack),full_source=plan.full,
                   bytes={str(k):stamp(stage/k)[2] for k in hashes},links={str(k):v for k,v in plan.links.items()})
    hashes[Path('MIGRATION.json')] = write_verified(stage/'MIGRATION.json',(json.dumps(receipt,indent=2)+'\n').encode())
    sums = ''.join(f'{digest}  {rel}\n' for rel,digest in sorted(hashes.items()))
    write_verified(stage/'SHA256SUMS',sums.encode())
    for folder,_,_ in os.walk(stage,topdown=False): syncdir(folder)
    plan.unchanged()

def target_check(target, final, required):
    need(target.is_mount() and target.stat().st_dev!=Path('/').stat().st_dev, 'not a separate mounted filesystem')
    need(target.stat().st_dev not in {p.stat().st_dev for p in (MODELS,SOURCE,ENGRAM)}, 'target shares a source filesystem')
    need(not os.path.lexists(final), f'already exists: {final}')
    need(os.access(target,os.W_OK|os.X_OK),'mount not writable')
    free = shutil.disk_usage(target).free
    need(free>=required, f'only {free/GIB:.2f} GiB free; need {required/GIB:.2f} GiB')

def main():
    p = argparse.ArgumentParser(prog='migrate_ds41_to_single_m2.sh',allow_abbrev=False,description='Stage and verify one DS41 runtime on an existing, separate mount. Originals never changed.')
    p.add_argument('--target',type=Path,required=True,help='absolute mountpoint; publishes TARGET/ds41')
    p.add_argument('--model',choices=['auto',*NAMES],default='auto')
    p.add_argument('--full-source',action='store_true',help='also copy checkpoint shards 1..46 instead of retaining read-only references (+~286 GiB)')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true',help='plan only (default)')
    mode.add_argument('--execute',action='store_true',help='copy and verify; stop the server, packer and all heavy I/O first')
    a = p.parse_args()
    target = a.target
    need(target.is_absolute() and target!=Path('/') and target.resolve()==target and not any(c in str(target) for c in '\r\n'), 'use a canonical, non-root mountpoint without symlinks')
    final = target/'ds41'
    model = a.model
    if model=='auto': model = 'giga' if verified(MODELS/NAMES['giga']) else 'recipe-e'
    pack = MODELS/NAMES[model]
    need(model!='giga' or verified(pack), 'GIGA requires regular PACK_VERIFIED')
    print(('EXECUTE' if a.execute else 'DRY RUN (no writes)')+f': {model} {pack} -> {final/pack.name}')
    plan = Plan(pack,a.full_source)
    total = sum(sig[2] for _,sig in plan.files.values())+len(plan.raw)+len(plan.rewritten(final))
    print(f'Engram: {ENGRAM} -> {final/"engram"} (rewrite 4 mirrors; relink shards 47/48)')
    print('Checkpoint 1..46:', 'copy locally' if a.full_source else f'retain links to {SOURCE}; use --full-source to detach')
    print(f'{total/GIB:.2f} GiB + 4 GiB reserve; SHA256 + sizes, fsync, atomic no-replace publish; originals untouched')
    if not a.execute:
        try: target_check(target,final,total+RESERVE)
        except (ValueError,OSError) as e: print(f'BLOCKED for --execute: {target}: {e}')
        else: print('Mount and capacity checks OK; rerun with --execute to copy.')
    else:
        mount = target.stat()
        target_check(target,final,total+RESERVE)
        runtime = Path.home()/'.local/state/vegajet-ds41'
        runtime.mkdir(mode=0o700,parents=True,exist_ok=True)
        lock = os.open(runtime,os.O_DIRECTORY|os.O_RDONLY|os.O_NOFOLLOW)
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError('another resident or migration is active')
        # Relative writes stay on the pinned mount even if a lazy unmount hides it.
        os.chdir(target)
        need(os.path.samestat(mount,os.stat('.')) and target.is_mount(), 'mount changed')
        stage = Path(Path(tempfile.mkdtemp(prefix='.ds41-staging-',dir='.')).name)
        try:
            info = stage.lstat()
            need(stat.S_ISDIR(info.st_mode) and info.st_dev==mount.st_dev and info.st_mode&0o077==0, 'need private POSIX staging directory')
            # Fail early on filesystems without links, directory fsync or no-replace rename.
            (stage/'probe').symlink_to('.')
            publish(stage/'probe',stage/'probe2')
            (stage/'probe2').unlink()
            stage_files(plan,stage,final)
            need(os.path.samestat(mount,target.stat()) and target.is_mount() and os.path.samestat(info,stage.lstat()), 'target mount or staging directory changed')
            publish(stage,Path(final.name))
        except BaseException:
            print(f'Interrupted: inspect {target/stage} and {final}; no automatic deletion or cutover.',file=sys.stderr)
            raise
        print(f'VERIFIED and published: {final}')
    print('After successful migration: '+shlex.join(['vegajet-ds41','--model-root',str(final),'--model',model]))

try: main()
except Exception as e:
    print('REFUSE:',e,file=sys.stderr); sys.exit(2)
PY
