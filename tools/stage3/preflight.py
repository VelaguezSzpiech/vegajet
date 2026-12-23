"""Validate producer and consumer contracts BEFORE the expensive pack."""
import hashlib,json,struct,sys
from pathlib import Path

def need(ok,msg):
    if not ok: raise SystemExit('STOP: '+str(msg))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_bytes())
def mask(p,n,total,bank):
    doc=read(p); rows=doc['layers']; ids=[r['keep'] for r in rows]
    need(doc['n_expert']==bank and len(rows)==n and sum(map(len,ids))==total,p)
    for i,(r,a) in enumerate(zip(rows,ids)):
        need(r['layer']==i and len(set(a))==len(a) and all(type(x)==int and 0<=x<bank for x in a),p)
        need(len(a)==44 if n==3 else len(a)>=6,p)
        need(set(r.get('pins',[]))<=set(a),p)
    return ids

def main():
    h,b,m,keep,mirror,engram=map(Path,sys.argv[1:]); done=h/'done.json'
    need(done.is_file(),f'missing producer receipt: {done}')
    d=read(done); files=d['outputs']
    need(d['layers']==40 and d['train_tokens']==16384 and d['ewu_steps']==0 and not d['accepted'] and Path(d['base'])==b and d['sigma']==.01 and d['heldout_tokens']==0,'not the expected no-EWU calibration run')
    for name in ['config.json','model.safetensors.index.json']:
        need(sha(b/name)==d['config_sha256' if name=='config.json' else 'index_sha256'],name)
    # The producer is not executed here. Pin the reviewed producer revision in its receipt.
    need(d['script_sha256']=='f0a2e4157eb4d12974808f03cd806179b780164034ced3ba3b99213207d74e86','producer changed')
    pins=h.parent/'super_experts_ds41_1214.json'
    need(sha(pins)==d['pins_sha256'],'pins changed')
    settings=read(h/'settings.json')
    need(not settings['tiny'] and (settings['n_windows'],settings['win_len'])==(64,256),'wrong calibration')
    windows=read(h/'windows.json')
    for key in ('tokens','records'):
        need(sha(Path(settings[key]))==windows[key+'_sha256'],'changed calibration '+key)
    need(read(h/'layer_39.json')['checkpoint_sha256']==files['h_after_L39.pt'],'final checkpoint')
    expected={'windows.json','settings.json','h_after_L39.pt'}|{f'layer_{i:02}{s}' for i in range(40) for s in ['.json','_H.bin']}
    for mode,num in [('uniform',5440),('spare',5280)]:
        name=f'model.reap_{mode}_{num}_pinned.vjscore'; expected.add(name); mask(h/name,40,num,384)
    need(set(files)==expected,'incomplete/unexpected producer schema')
    for name in expected:
        p=h/name; need(not p.is_symlink() and sha(p)==files[name],p)
        if name.endswith('.bin'):
            raw=p.read_bytes(); need(len(raw)==174100 and struct.unpack_from('<4s4I',raw)==(b'VJH1',int(name[6:8]),5120,16,16384),p)
    if keep.parent!=h:
        s=read(keep.parent/'selection.json'); need(s['arch']=='C' and s['source']=='output-replay' and s['pin_mode']=='all_8sigma' and s['gamma']==.01 and s['codecs']=={'fitq_t3':6248} and s['sha256']['keep.json']==sha(keep),'not a replayed C mask')
        mask(keep,40,6248,384)
    else: need(keep.name in expected and keep.suffix=='.vjscore',keep)
    need(mask(m.with_suffix('.vjscore'),3,132,128)==read(m.with_suffix('.json')),'DSpark ID/order mismatch')
    need(sha(engram)=='e938a7733e7757195f6be1384230c57fd0c599e61471aef906d4a0e034be5459','wrong Engram sidecar')
    for i in (47,48):
        f=f'model-000{i}-of-00048.safetensors'; need((mirror/f).stat().st_size==(b/f).stat().st_size,f)
    for name in ('config.json','tokenizer.json','tokenizer_config.json','encoding'):
        need((b/name).exists(),name)
    print('Producer hashes, VJH1 headers, keep lists, Engram sidecar and mirror sizes OK')
if __name__=='__main__': main()
