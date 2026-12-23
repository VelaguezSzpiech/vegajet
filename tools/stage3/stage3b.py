"""Stage 3B for Recipe E Q3 or Phase 3.5 GIGA FITQ. One sealed run per workspace."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import healing as h
import kd
import capture as cap
from healing import torch, require, finite, sha, digest, Pack, HEAD, v, w4

import vj_paths
from vj_paths import SOURCE as BASE, ENGRAM as MIRROR, MASK as PINNED, MODELS, REPO, SWARM

W = h.ROOT
RECIPE_E = vj_paths.location('RECIPE_E', MODELS/'v4.1-flash-1214-recipe-e')
GIGA = vj_paths.location('GIGA_FITQ', MODELS/'v4.1-flash-1214-giga-fitq')
H = SWARM/'run_stage3_resumable'
UNIFORM = H/'model.reap_uniform_5440_pinned.vjscore'
PINNED_SHA = 'd7fb5ed9d07eef9c815ee55d9360a65988dc09db20bcbe61e4daf844c179f492'
MTP = SWARM/'mtp_keep44_optimal'
G = REPO/'tests/data/engram_hash_tables.bin'
SHORTLIST = G.with_name('dspark_shortlist_32k.bin')
RECIPES = {'q3': (RECIPE_E, UNIFORM, REPO/'build-gpu/vj_fp8_pack'),
           'fitq_t3': (GIGA, PINNED, REPO/'build-fitq-gpu/vj_fp8_pack')}
FMT = 'q3'
E, MASK, PACKER = RECIPES[FMT]
# Optional, separately approved checkpoint-capable packer.
RESUME_PACKER = os.environ.get('FITQ_RESUME_PACKER')
FIX = Path(__file__).resolve().parent
DATA = FIX/'windows.json'
RUN, PRE = W/'heal', W/'preKD'
INPUT = W/'inputs.json'
SIDE = ('config.json','tokenizer.json','tokenizer_config.json','encoding')
CAPS = ('cap1','cap2','cap3')


def read(path):
    return json.loads(path.read_bytes())


def seal(path, obj):
    require(not path.exists() and not path.is_symlink(), 'already sealed '+str(path))
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+'\n')
    os.replace(tmp,path)


def stamps(paths):
    result = {}
    for path in paths:
        f = path.stat()
        result[str(path)] = [str(path.resolve()), f.st_dev, f.st_ino, f.st_size, f.st_mtime_ns, f.st_ctime_ns]
    return result


def windows(data, bos, vocab):
    tasks, ids, count = {}, set(), 0
    for r in data:
        t, split, seq, mask = (r[k] for k in ('task_id','split','token_ids','assistant_mask'))
        require(isinstance(t,str) and t.strip() and split in ('train','heldout') and tasks.setdefault(t,split)==split,
                'train/heldout task leakage')
        require(1 < len(seq) <= 507 and seq[0] == bos and all(type(i)==int and 0<=i<vocab for i in seq)
                and tuple(seq) not in ids, 'duplicate, invalid or overlong token window')
        require(len(mask)==len(seq) and all(type(b)==bool for b in mask) and mask[-1],
                'mask rows predict next tokens; window must end inside assistant continuation')
        count += len(seq)
        ids.add(tuple(seq))
    require(set(tasks.values()) == {'train','heldout'} and count <= 4096 and len(data)<=32, 'need both splits; max 4096 tokens/32 windows')
    require(sum(r['split']=='train' for r in data)<=20, '20 native steps; use <=20 train windows')
    return data


def command(*args):
    subprocess.run(list(map(str,args)), check=True, cwd=W)


def backbone():
    doc = read(MASK)
    rows = doc['layers']
    ids = [r['keep'] for r in rows]
    widths = list(map(len, ids))
    require(doc['n_expert']==384 and [r['layer'] for r in rows]==list(range(40)), 'backbone layers')
    for r, keep in zip(rows, ids):
        require(len(set(keep))==len(keep) and all(type(x)==int and 0<=x<384 for x in keep)
                and set(r.get('pins',[]))<=set(keep), 'invalid backbone IDs or lost pins')
    if FMT == 'fitq_t3':
        require(sha(MASK)==PINNED_SHA and doc['mode']=='spare-hope-reap' and
                doc['kept_experts']==widths and sum(widths)==doc['budget']==6248 and
                all(96<=n<=224 and n%8==0 for n in widths) and
                sum(len(r['w2_pins']) for r in rows)==55 and
                all(set(r['w2_pins'])<=set(r['pins']) for r in rows), 'not the pinned GIGA 6248 mask')
    else:
        require(widths==[136]*40, 'not uniform Recipe E')
    return ids  # Never sort: dense slot k is source expert keep[k].


def check_banks(entries, masks, draft, fmt, d=5120, m=2304):
    expected = set()
    for i, ids in enumerate(masks):
        prefix = f'layers.{i}.ffn.'
        for suffix, cols in [('weight',d), ('bias',1)]:
            gate = entries[prefix+'gate.'+suffix]
            require((gate.rows,gate.cols,gate.fmt,gate.group,gate.flags)==(len(ids),cols,0xffffffff,0,0),
                    'invalid packed gate '+prefix+suffix)
        for slot in range(len(ids)):
            for j, shape in enumerate(((m,d),(d,m),(m,d)),1):
                k = prefix+f'experts.{slot}.w{j}.weight'
                cap.check_expert(entries[k], shape, fmt)
                expected.add(k)
    # MTP stores original IDs, not backbone slots. Its converted records stay Q3 g64.
    for i, ids in enumerate(draft):
        for e in ids:
            for j in (1,2,3):
                k = f'mtp.{i}.ffn.experts.{e}.w{j}.weight'
                t = entries[k]
                cap.check_expert(t,(t.rows,t.cols),'q3',draft=True)
                expected.add(k)
    require({k for k in entries if '.ffn.experts.' in k}==expected, 'wrong expert scope')


def check_pack(path):
    command(sys.executable,'-B',FIX/'check_pack.py',path,BASE,MIRROR,G)
    manifest = read(path/'pack.json')
    rotation = manifest['rotation']
    require(rotation['block']==0 and not rotation['scheme'],'rotated pack not supported')
    masks = backbone()
    prune = manifest['prune']
    require(prune['layers']==[[i,ids] for i,ids in enumerate(masks)] and prune['src_experts']==384
            and prune['kept_experts']==max(map(len,masks)), 'packed router order does not match mask')
    if path == E:
        require('overlay' not in manifest,'expected unhealed input')
    else:
        require(manifest['overlay']['dir']==str(RUN/'overlay'),'wrong preKD overlay')
    if FMT == 'fitq_t3':
        require(sha(path/SHORTLIST.name)==sha(SHORTLIST),'DSpark shortlist')
    entries = Pack(path).entries
    entries[HEAD].check_w4()
    check_banks(entries, masks, keeps(), FMT)


def sidecars(path):
    for name in SIDE:
        (path/name).symlink_to(BASE/name)
    (path/'engram_hash_tables.bin').symlink_to(G)
    if FMT == 'fitq_t3':
        shutil.copyfile(SHORTLIST,path/SHORTLIST.name)
    check_pack(path)


def preflight():
    # Validate the producer's uniform output here. The pinned FITQ mask comes
    # from a different solver and is checked separately in backbone().
    command(sys.executable,'-B',FIX/'preflight.py',H,BASE,MTP,UNIFORM,MIRROR,G)
    tail = (G,H/'done.json') if FMT=='fitq_t3' else (H/'done.json',G)
    expected = ''.join(f'{sha(f)}  {f}\n' for f in (PACKER,MASK,MTP.with_suffix('.vjscore'),*tail))
    require((E/'inputs.sha256').read_text()==expected, FMT+' inputs/binary mismatch')
    check_pack(E)


def sources():
    s = v.Source(BASE)
    names = sorted({*s.index.values(),v.INDEX,'config.json'})
    require(len(names)==50,'not 48 shards')
    code = [Path(m.__file__) for m in (h, kd, cap, cap.fitq_t3, cap.p, v, h.merge, h.ds, h.mtp, w4, w4._ref, h.lineage)]
    paths = [BASE/n for n in names] + [BASE/'tokenizer.json', DATA, MASK, MTP.with_suffix('.json'),
             MTP.with_suffix('.vjscore'), G, PACKER, H/'done.json', FIX/'stage3b.py', FIX/'run_stage3b_gpu.sh',
             Path(vj_paths.__file__), *code]
    paths += [E/n for n in ('pack.json','pack.idx','pack-0000.vjdata','inputs.sha256')]
    paths += [FIX/'preflight.py',FIX/'check_pack.py',*(H/f'layer_{i:02}_H.bin' for i in range(40))]
    if FMT=='fitq_t3':
        paths += [SHORTLIST,E/SHORTLIST.name]
        if RESUME_PACKER:
            exe = Path(RESUME_PACKER)
            require(exe.is_absolute() and sha(exe)==os.getenv('FITQ_RESUME_SHA256'), 'unapproved resume packer')
            paths.append(exe)
    return names, stamps(paths)


def full_hash(names):
    index = v.Source(BASE).index
    for name in set(index.values()):
        with h.safe_open(BASE/name,framework='pt',device='cpu') as f:
            require(set(f.keys()) == {k for k,s in index.items() if s==name}, 'base header '+name)
    return dict(format=FMT,base_id=digest({n:sha(BASE/n) for n in names}), e_sha=sha(E/'pack-0000.vjdata'),
                index_sha=sha(E/'pack.idx'), windows_sha=sha(DATA), tokenizer_sha=sha(BASE/'tokenizer.json'))


def inputs(full=False):
    z = read(INPUT)
    require(z['format']==FMT, 'different recipe already sealed in this workspace')
    names, current = sources()
    require(z['stamps']==current and z['windows_sha']==sha(DATA), 'input/code changed since prepare')
    if full:
        require(z==dict(stamps=current, **full_hash(names)) and current==sources()[1], 'full input hash mismatch')
    return z


def prepare():
    cert = 'GIGA_CERTIFIED' if FMT=='fitq_t3' else 'E_CERTIFIED'
    require(os.getenv(cert)=='1', 'coordinator must confirm live certification with '+cert+'=1')
    preflight()
    windows(read(DATA), read(BASE/'config.json')['bos_token_id'],129280)
    cap.p.validate_config(read(BASE/'config.json'), False)
    if INPUT.exists():
        inputs()
        return
    names, current = sources()
    hashes = full_hash(names)
    require(current==sources()[1], 'input changed during prepare')
    seal(INPUT,dict(stamps=current,**hashes))
    print('base-id', hashes['base_id'], FMT, hashes['e_sha'])


def keeps():
    return [sorted(a) for a in read(MTP.with_suffix('.json'))]


def verify_chain(n):
    z = inputs()
    if not n:
        return {}, z['base_id'], {}
    state, parent, native = h.verify(RUN, n, source=(BASE,z['base_id']))
    run_id = sha(INPUT)
    for name in h.STAGES[:n]:
        stage = read(RUN/(name+'.json'))
        require(stage['run_id']==run_id and stage['gemms'].get('torch.float16',0)>0 and
                set(stage['gemms'])<={'torch.float16','torch.float32'}, 'input or GEMM audit mismatch')
    if n>=2:
        d = read(RUN/'draft.json')
        require(d['keep']==keeps() and d['masters']==2475280, 'draft mismatch')
    return state, parent, native


def proof(parent, full=False):
    p = PRE/'pack_receipt.json'
    data = read(p)
    require(data['parent_sha256']==parent and data['format']==h.PACK_FORMAT[FMT] and
            read(PRE/'snapshot.json')=={'receipt':sha(p),'stamps':pack_stamps(PRE)},'stale pack receipt')
    if full:
        require(data==h.receipt(PRE,parent,FMT),'pack changed after repack')
    return sha(p)


def pack_stamps(root):
    return {k:next(iter(stamps([root/k]).values()))[1:] for k in (*h.PACK_FILES,'pack.json')}


def pack_args():
    exe = Path(RESUME_PACKER) if FMT=='fitq_t3' and RESUME_PACKER else PACKER
    return [exe,BASE,'--fmt',FMT,'--group','64','--no-fwht','--q3-refit','hybrid','--q3-qronos',H,
            '--trunk-w4','--head-w4','--q4-refit','--expert-keep-list',MASK,'--mtp-keep-list',MTP.with_suffix('.vjscore'),
            '--external-min-bytes','2000000000','--external-mirror',MIRROR,'--threads','12' if FMT=='fitq_t3' else '16',
            '--metrics','none','--overlay-dir',RUN/'overlay']


def convert(dest, args, parent, gpu):
    flags = ['--fitq-gpu'] if gpu else []
    if gpu and RESUME_PACKER:
        flags += ['--max-seconds','1500']
    job = dict(parent=parent, run=sha(INPUT), args=list(map(str,args+flags)))
    checkpoint = dest/'pack.resume'
    if checkpoint.exists():
        require(gpu and RESUME_PACKER and read(dest/'job.json')==job, 'stale or incompatible pack checkpoint')
        flags.append('--resume')
    else:
        if dest.exists():
            shutil.rmtree(dest)  # only an uncommitted attempt
        require(shutil.disk_usage(W).free>=192*kd.GIB, 'repack requires >=192 GiB free under WORK')
        command(*args,'--plan-only')
        dest.mkdir()
        seal(dest/'job.json', job)
    command(*args,'--out',dest,*flags)
    require(verify_chain(2)[1]==parent,'changed overlay')
    if checkpoint.exists():
        print('Pack checkpoint saved; re-admit and repeat repack --fitq-gpu.',file=sys.stderr)
        raise SystemExit(75)
    seal(dest/'converted.json',dict(job=job, stamps=stamps([dest/'pack.json',dest/'pack-0000.vjdata'])))


def repack(gpu=False, finish=False):
    if gpu:
        require(FMT=='fitq_t3' and os.getenv('VJ_ALLOW_GPU')=='1' and
                os.getenv('ROCR_VISIBLE_DEVICES')=='0,1,2', 'FITQ conversion requires three-card lease')
    preflight()
    _, parent, _ = verify_chain(2)
    if PRE.exists():
        if not gpu:
            proof(parent,True)
            check_pack(PRE)
        return
    dest = W/'.repack'
    args = pack_args()
    if not (dest/'converted.json').exists():
        require(not finish, 'GPU conversion not committed')
        convert(dest,args,parent,gpu)
    if gpu:
        return  # release the lease before index reconstruction and large host scans
    done = read(dest/'converted.json')
    require(done['job']['parent']==parent and done['job']['run']==sha(INPUT) and
            done['job']==read(dest/'job.json') and
            done['stamps']==stamps([dest/'pack.json',dest/'pack-0000.vjdata']), 'stale conversion')
    # Host finalization can be retried after interruption without repeating the conversion.
    for name in (*SIDE,G.name,SHORTLIST.name,'pack.idx','pack_lineage.json','pack_receipt.json','snapshot.json'):
        (dest/name).unlink(missing_ok=True)
    for flag in ('--write-index','--verify-index'):
        command(*args,'--out',dest,flag)
    sidecars(dest)
    pk = Pack(dest)
    pk.entries[HEAD].check_w4()
    pk.initialize()
    pk.verify()
    require(verify_chain(2)[1]==parent,'changed overlay')
    preflight()
    seal(dest/'pack_receipt.json',h.receipt(dest,parent,FMT))
    seal(dest/'snapshot.json',dict(receipt=sha(dest/'pack_receipt.json'),stamps=pack_stamps(dest)))
    dest.rename(PRE)


def capture_hashes(root):
    return {str(f.relative_to(root)):sha(f) for split in ('train','heldout') for f in (root/split).glob('*.safetensors')}


def check_capture(i, parent):
    root = W/CAPS[i]
    z = read(root/'done.json')
    require(z['run_id']==sha(INPUT) and z['parent']==parent and z['files']==capture_hashes(root), 'changed/stale '+CAPS[i])
    return z


def audit_result(audit):
    require(audit.devices[str(kd.DEVICE)+':torch.float16'] > 0, 'no FP16 projections on selected device')
    return dict(gemms=dict(audit.count), devices=dict(audit.devices), **kd.peak())


def identity(stage, parent, extra=None):
    return digest([stage,sha(INPUT),parent,str(kd.DEVICE),torch.__version__,extra])


def capture(i):
    role, stage = CAPS[i], h.STAGES[i]
    prior, parent, native = verify_chain(i)
    if i==2:
        parent = proof(parent)
    dest = W/role
    if dest.exists():
        check_capture(i,parent)
        return
    records = windows(read(DATA), read(BASE/'config.json')['bos_token_id'],129280)
    job = W/('.'+role)
    job.mkdir(exist_ok=True)
    masks = backbone()
    previous, patch = [], {}
    if i:
        require(check_capture(0,native['parent_sha256'])['files']==native['captures'],'wrong native replay')
        for j,r in enumerate(records):
            src = W/'cap1'/r['split']/f'{j:04}.safetensors'
            keys = ('hidden','pre_mix') if i==1 else ('top_ids','target_logits','mass256')
            with h.safe_open(src,framework='pt',device='cpu') as f:
                require(torch.equal(f.get_tensor('token_ids'),torch.tensor(r['token_ids'])), 'changed sequence')
                previous.append({k:f.get_tensor(k) for k in keys})
        patch = h.load_file(RUN/'native.safetensors')
    audit = h.Audit()
    with tempfile.TemporaryDirectory(dir=job) as tmp, audit, h.Projections():
        out = Path(tmp)/role
        out.mkdir()
        cap.generate(role,BASE,Pack(PRE if i==2 else E),masks,keeps(),records,parent,job,out,
                     identity(role,parent),previous,patch,fmt=FMT)
        sets, _, files = h.captures(out,stage,parent,129280,prior.get('tasks',{}))
        eligible = {k:sum(int(r['mask'].sum()) for r in rows) for k,rows in sets.items()}
        require(verify_chain(i)[1] == (read(PRE/'pack_receipt.json')['parent_sha256'] if i==2 else parent),'changed parent')
        if i==2:
            require(proof(sha(RUN/'draft.json'))==parent, 'changed pack')
        seal(out/'done.json',dict(parent=parent,run_id=sha(INPUT),files=files,eligible=eligible,**audit_result(audit)))
        out.rename(dest)
        print(role,eligible)
    shutil.rmtree(job)


def fit_head(pack, sets, path):
    pack.verify()
    pack.require_refit_allowed()
    layer = h.Head.from_pack(pack, HEAD, tile=2048).to(kd.DEVICE)
    def score():
        return h.evaluate(sets['heldout'], lambda r: layer(r['hidden']))
    before = score()
    keys = ('hidden','top_ids','target_logits')
    batch = kd.move({k:torch.cat([r[k][r['mask']] for r in sets['train']]) for k in keys})
    require(len(batch['hidden'])<=2048,'max 2048 eligible W4 training tokens')
    kd.fit_scale(layer,batch)
    active = score()
    layer.cpu()
    q, d = layer.planes()
    require(h.lineage.digest(d)!=layer.d_hash,'unchanged W4 plane')
    path.write_bytes(d)
    original = layer.d_hash
    layer = h.Head(q,path.read_bytes(),len(layer.d),layer.d.size(1)*32,tile=2048).to(kd.DEVICE)
    metrics = h.gate(before,active,score())
    return dict(metrics=metrics,keys=[HEAD],masters={HEAD:layer.d.numel()},codes_sha256={HEAD:layer.q_hash},
                before_d=original, plane_sha256=layer.d_hash)


def fit(i):
    stage = h.STAGES[i]
    RUN.mkdir(exist_ok=True)
    prior, parent, native = verify_chain(i)
    cap_parent = proof(parent) if i==2 else parent
    z = check_capture(i,cap_parent)
    marker = RUN/(stage+'.json' if i!=2 else 'scales.fit.json')
    if marker.exists():
        state = read(marker)
        if i!=2:
            verify_chain(i+1)
        else:
            require(sha(RUN/'head.d')==state['plane_sha256'] and state['receipt_sha256']==cap_parent, 'stale W4 fit')
        require(state['captures']==z['files'] and state['parent_sha256']==parent,'fit input mismatch')
        return
    sets, tasks, files = h.captures(W/CAPS[i],stage,cap_parent,129280,prior.get('tasks',{}))
    require(files==z['files'],'capture changed')
    ck = W/('.'+stage+'.pt')
    kd.CHECKPOINT = (ck,identity(stage,cap_parent,files))
    torch.default_generator.manual_seed(1214)
    audit = h.Audit()
    with tempfile.TemporaryDirectory(dir=RUN) as tmp, audit, h.Projections():
        tmp = Path(tmp)
        if i==2:
            pack = Pack(PRE)
            require((pack.entries[HEAD].rows,pack.entries[HEAD].cols)==(129280,5120),'W4 geometry')
            require(not any(k in pack.entries and pack.entries[k].fmt==1 for k in native['keys']), 'W4 overlap')
            result = fit_head(pack,sets,tmp/'head.d')
            require(proof(parent)==cap_parent, 'stale preKD')
            result.update(receipt_sha256=cap_parent)
            os.replace(tmp/'head.d', RUN/'head.d')
        else:
            frozen = cap.draft_bank(Pack(E)) if i==1 and FMT=='fitq_t3' else None
            result = h.prepack(stage,BASE,RUN,tmp,sets,keeps(),False,packed_expert=frozen)
            if not i:
                result.update(base=str(BASE),fixture=False)
                os.replace(tmp/'native.safetensors', RUN/'native.safetensors')
            else:
                result.update(keep=keeps())
                overlay = tmp/'overlay'
                overlay.mkdir()
                shutil.copyfile(RUN/'native.safetensors',overlay/'native.safetensors')
                require(sha(overlay/'native.safetensors')==native['patch_sha256'],'native copy')
                (tmp/'draft.safetensors').rename(overlay/'draft.safetensors')
                if (RUN/'overlay').exists():
                    shutil.rmtree(RUN/'overlay')  # uncommitted; draft.json absent
                overlay.rename(RUN/'overlay')
        require(check_capture(i,cap_parent)==z and verify_chain(i)[1]==parent,'fit inputs changed')
        result.update(stage=stage,run_id=sha(INPUT),tasks=tasks,captures=files,parent_sha256=parent,**audit_result(audit))
        seal(marker,result)
        print(stage,result['metrics'],result['devices'])
    ck.unlink(missing_ok=True)


def install(src, dest, result, plane):
    require(sha(plane)==result['plane_sha256'],'trained scale hash')
    src.verify()
    src.require_refit_allowed()
    dest.mkdir()
    for f in h.PACK_FILES:
        shutil.copyfile(src.root/f,dest/f)
    pack = Pack(dest)
    q, _ = pack.read_rows(HEAD)
    require(h.lineage.digest(q)==result['codes_sha256'][HEAD], 'W4 code hash')
    pack.commit(HEAD,q,plane.read_bytes(),before_sha256=result['before_d'])
    pack.verify()
    frozen = h.immutable(src,[HEAD])
    require(pack.idx_hash==src.idx_hash and h.immutable(pack,[HEAD])==frozen, 'non-scale bytes changed')
    require(pack.read_rows(HEAD)[1]==plane.read_bytes(), 'W4 reload differs from evaluated plane')
    return dict(immutable_sha256=frozen,files=h.files(dest,h.PACK_FILES))


def verify():
    _, parent, _ = verify_chain(2)
    result = read(RUN/'scales.fit.json')
    require(result['run_id']==sha(INPUT) and result['parent_sha256']==parent and
            result['receipt_sha256']==proof(parent,True),'stale fit')
    for i,name in enumerate(h.STAGES):
        state = read(RUN/(name+'.json')) if i!=2 else result
        z = check_capture(i, state['parent_sha256'] if i!=2 else result['receipt_sha256'])
        require(z['files']==state['captures'],'changed capture')
    marker = RUN/'scales.json'
    if not marker.exists():
        dest = RUN/'.pack'
        if dest.exists():
            shutil.rmtree(dest)
        pending = RUN/'install.json'
        if not (RUN/'pack').exists():
            require(shutil.disk_usage(W).free >= (PRE/'pack-0000.vjdata').stat().st_size+8*kd.GIB,'need space for private pack')
            output = install(Pack(PRE),dest,result,RUN/'head.d')
            shutil.copyfile(PRE/'pack.json',dest/'pack.json')
            sidecars(dest)
            pending.unlink(missing_ok=True)
            seal(pending,dict(fit=sha(RUN/'scales.fit.json'),output=output))
            dest.rename(RUN/'pack')
        # Never erase or reset a published pack, even if its marker is missing.
        transaction = read(pending)
        require(transaction['fit']==sha(RUN/'scales.fit.json') and
                transaction['output']['files']==h.files(RUN/'pack',h.PACK_FILES),'interrupted install mismatch')
        result.update(transaction['output'])
        seal(marker,result)
    final = RUN/'pack'
    state,_,_ = verify_chain(3)
    require(all(state[k]==v for k,v in result.items()), 'scale marker mismatch')
    check_pack(final)
    require(sha(PRE/'pack.json')==sha(final/'pack.json'),'pack manifest changed')
    require(h.immutable(Pack(PRE),[HEAD])==state['immutable_sha256']==h.immutable(Pack(final),[HEAD]),'protected bytes')
    require(h.lineage.digest(Pack(final).read_rows(HEAD)[1])==result['plane_sha256'],'final scale mismatch')
    preflight()
    inputs(full=True)
    print('PASS: chain, reload, frozen codes, scale-only bytes, refit denial and sidecars:',final)


def main():
    global FMT, E, MASK, PACKER
    a = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    a.add_argument('--format',choices=RECIPES,default='q3')
    mode = a.add_mutually_exclusive_group()
    mode.add_argument('--fitq-gpu',action='store_true')
    mode.add_argument('--finish',action='store_true',help=argparse.SUPPRESS)
    a.add_argument('stage',choices=('prepare',*CAPS,*h.STAGES,'repack','verify'))
    a.add_argument('--device',choices=('cpu','cuda:0'),default='cpu')
    args = a.parse_args()
    FMT = args.format
    E, MASK, PACKER = RECIPES[FMT]
    require(not (args.fitq_gpu or args.finish) or (FMT=='fitq_t3' and args.stage=='repack'), 'FITQ repack only')
    start = time.monotonic()
    require(all(not (W/n).is_symlink() for n in ('heal','preKD','.repack','.lock',*CAPS,*('.'+c for c in CAPS))),
            'refuse linked working directories')
    with (W/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cpu = {'prepare':prepare,'repack':lambda: repack(args.fitq_gpu,args.finish),'verify':verify}
        if args.stage in cpu:
            require(args.device=='cpu','host stage')
            cpu[args.stage]()
        else:
            inputs()
            kd.configure(args.device)
            if args.stage in CAPS:
                capture(CAPS.index(args.stage))
            else:
                fit(h.STAGES.index(args.stage))
        device = 'FITQ GPU packer' if args.fitq_gpu else args.device
        print(json.dumps(dict(stage=args.stage,format=FMT,device=device,seconds=time.monotonic()-start,**kd.peak())))


if __name__=='__main__':
    main()
