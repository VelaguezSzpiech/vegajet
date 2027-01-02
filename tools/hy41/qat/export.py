# SPDX-License-Identifier: AGPL-3.0-only
"""Validate one closed Q07 case against an independently pinned collection receipt."""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import numpy as np

LAYERS = (25, 29, 33, 37, 41)
FRAME = np.dtype([('pos','<u4'),('token','<i4'),('dense','<f4',(6,3072)),('kv','<f2',(5,576))])
TEST = 'SYNTHETIC_TEST_ONLY'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(ids):
    h = 14695981039346656037
    for b in np.array(ids,dtype='<u4').tobytes():
        h = (h ^ b) * 1099511628211 % (1 << 64)
    return f'{h:016x}'


def validate_trace(text, name, prompt, made, budget, context, stop):
    lines = [line for line in text.splitlines() if 'HY41V2' in line]
    check(len(lines)==len(made)+2, 'extra or missing trace records')
    first = (f'HY41V2 BEGIN case=ask-{name} input={fingerprint(prompt)} prompt={len(prompt)} '
             f'context={context} budget={budget} kv=')
    check(re.fullmatch(re.escape(first)+r'(5|6|8|16) drafts=0 reused=0 source=miss cache=off reset=[01] detail=0',lines[0]), 'control mode')
    for i, token in enumerate(made):
        prefix = f'HY41V2 ROW case=ask-{name} at={len(prompt)+i} id={token}'
        match = re.fullmatch(re.escape(prefix)+''.join(f' r{r}=([0-9a-f]{{8}}):([0-9]+)' for r in range(3)),lines[i+1])
        check(match, 'not a committed target row')
        scores = []
        for r,(lo,hi) in enumerate(((0,40320),(40320,80576),(80576,120832))):
            v = struct.unpack('>f',bytes.fromhex(match[2*r+1]))[0]
            word = int(match[2*r+2])
            check(np.isfinite(v) and lo<=word<hi, 'invalid rank')
            scores.append((v,word))
        check(max(scores,key=lambda x:x[0])[1]==token, 'not greedy')
    reason = 'stop' if made[-1] in stop else 'length'
    check(not set(made[:-1]).intersection(stop) and (reason=='stop' or len(made)==budget), 'stop boundary')
    check(lines[-1]==f'HY41V2 END case=ask-{name} count={len(made)} reason={reason} offered=0 taken=0', 'stop or offers')
    return lines


def partition(manifest):
    groups = {'train','eval','heldout'}
    check({m['split'] for m in manifest.values()}==groups, 'three partitions required')
    for key in ('repository','source'):
        owners = {}
        for entry in manifest.values():
            check(entry[key] and owners.setdefault(entry[key],entry['split'])==entry['split'],
                  'repository leakage')
    for key in ('turn','request'):
        check(len({m[key] for m in manifest.values()})==len(manifest),'duplicate '+key)
    for name,m in manifest.items():
        check(name.startswith('q07-'+m['split']+'-') and m['language']=='en','corpus origin')
    return {name:m for name,m in manifest.items() if m['split']!='heldout'}


def load(root, pin, *, fixture=False, corpus=None):
    raw = (root/'receipt.json').read_bytes()
    check(sha(raw)==pin,'receipt pin')
    rec = json.loads(raw)
    check(rec['kind']==(TEST if fixture else 'HY41_Q07_REVIEWED') and rec['language']=='en', 'origin')
    check(rec['split'] in ('train','eval') and rec['arm'] in ('stock','overlay'), 'split or arm')
    for key in ('target_manifest','control_build','capture_build','tokenizer','template','turn'):
        check(re.fullmatch('[a-f0-9]{64}',rec[key]),key)
    def read(name):
        data = (root/name).read_bytes()
        check(sha(data)==rec['sha256'][name],name)
        return data
    name,n,*ids = read('request').decode('ascii').split()
    check(re.fullmatch('q07-'+rec['split']+'-[a-z0-9-]+',name), 'case')
    if not fixture:
        check(corpus and name in corpus and rec['control_build']!=rec['capture_build'], 'unregistered case or build')
        for key,value in corpus[name].items():
            actual = rec['sha256']['request'] if key=='request' else rec[key]
            check(actual==value,'corpus mismatch: '+key)
        check(sha(read('turn.txt'))==rec['turn'],'turn mismatch')
    check(type(rec['context']) is int and isinstance(rec['stop'],list) and rec['stop'] and
          all(type(t) is int and 0<=t<120832 for t in rec['stop']), 'context or stops')
    ids = list(map(int,ids))
    data = read('rows.hq07')
    magic,v,p,g,last,budget = struct.unpack_from('<4s5I',data)
    check((magic,v,p,budget)==(b'HQ07',1,len(ids),int(n)) and p and 9<=g<=budget and
          p+budget<=min(2048,rec['context']) and last<120832, 'header or insufficient labels')
    rows = np.frombuffer(data,FRAME,offset=24)
    check(len(rows)==p+g-1 and np.array_equal(rows['pos'],np.arange(len(rows))), 'positions')
    t = rows['token']
    check(t[:p].tolist()==ids and np.all((0<=t)&(t<120832)), 'prompt/token mismatch')
    made = t[p:].tolist()+[last]
    traces = [validate_trace(read(f).decode(),name,ids,made,budget,rec['context'],rec['stop'])
              for f in ('capture.log','control.log')]
    check(traces[0]==traces[1], 'rank bits differ from raw reference')
    for a in (rows['dense'],rows['kv']):
        check(np.isfinite(a).all() and np.any(a!=0,axis=-1).all(), 'nonfinite or missing data')
        for i in range(a.shape[1]):
            for j in range(i):
                check(not np.array_equal(a[:,i],a[:,j]),'duplicated planes')
    rec['receipt_sha256'] = pin
    rec['mode'] = traces[0][0].split(' kv=')[1]
    return rec,name,p,rows


def export(case, out):
    rec,name,p,rows = case
    out.mkdir(mode=0o700)
    prefix = TEST+'-' if rec['kind']==TEST else ''
    path = out/(prefix+name+'.npz')
    # Layer 42 is the output_norm boundary, not a 43rd transformer block.
    np.savez(path,tokens=rows['token'],**{f'h_layer_{l}':rows['dense'][:,j]
                                        for j,l in enumerate((*LAYERS,42))})
    return path


def replay(cases, out):
    """Use native context KV instead of projecting through draft weights. No model load."""
    import torch
    from torchspec.offline.dataset import OfflineDataset
    from torchspec.vegajet.trainer import unpack_loss_mask
    rec = cases[0][0]
    for key in ('target_manifest','arm','kind','tokenizer','template','capture_build','control_build','context','mode','stop'):
        check(all(c[0][key]==rec[key] for c in cases), 'mixed '+key)
    for unique in (lambda c:c[1],lambda c:c[0]['turn'],lambda c:c[0]['sha256']['request'],
                   lambda c:c[3]['token'][:c[2]].tobytes()):
        check(len({unique(c) for c in cases})==len(cases), 'split leakage')
    check({c[0]['split'] for c in cases}=={'train','eval'}, 'missing partition')
    check(not out.exists(), 'new dataset required')
    ds = OfflineDataset(out,create=True,last_hidden_states_prenorm=False,capture={
        'target_model_path':'sha256:'+rec['target_manifest'],'aux_hidden_states_layers':list(LAYERS),
        'store_last_hidden_states':True,'engine':{'type':'vegajet','layer_limit':None,
        'extra_args':{'layout':'hy41_native_kv_halves','origin':rec['kind']}}})
    for meta,name,p,rows in cases:
        kv = rows['kv']
        halves = np.concatenate((kv[:,:,:512],kv[:,:,512::2],kv[:,:,513::2]),axis=-1)
        ts = {'input_ids':torch.from_numpy(rows['token'].astype('int64')),
              'hidden_states':torch.from_numpy(halves.reshape(len(rows),2880)),
              'last_hidden_states':torch.from_numpy(rows['dense'][:,5].copy())}
        if rec['kind']==TEST:
            name = TEST+'-'+name
        check(ds.append(meta['split'],data_id=name,tensors=ts,packed_loss_mask=f'{p},{len(rows)-p}',
                        metadata=meta),'append')
        sample = ds.load(name)
        check(all(torch.equal(sample[k],v) for k,v in ts.items()),'replay values')
        mask = unpack_loss_mask(sample['packed_loss_mask'],len(rows))
        check(mask.tolist()==[0]*p+[1]*(len(rows)-p),'prompt mask')
    print(rec['kind'], 'native KV replay checked',ds.count('train'),ds.count('eval'))


if __name__=='__main__':
    # Reviewed index: corpus pin plus [directory, receipt SHA256] pairs, never auto-discovered.
    import os
    import tempfile
    os.umask(0o077)
    manifest, index, dest = map(Path,sys.argv[1:])
    raw = manifest.read_bytes()
    plan = json.loads(index.read_text())
    check(sha(raw)==plan['corpus_sha256'], 'corpus pin')
    corpus = partition(json.loads(raw))
    check(len(plan['cases'])==len(corpus) and not dest.exists(), 'incomplete plan or existing output')
    cases = [load(Path(root),pin,corpus=corpus) for root,pin in plan['cases']]
    check({c[1] for c in cases}==set(corpus), 'incomplete corpus')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'export'
        stage.mkdir()
        replay(cases,stage/'replay')
        for case in cases:
            export(case,stage/case[1])
        (stage/'corpus.sha256').write_text(sha(raw)+'\n')
        stage.rename(dest)
