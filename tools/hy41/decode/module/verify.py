# SPDX-License-Identifier: AGPL-3.0-only
"""Offline only. Verify original, historical replacement and additive packaging."""
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess as sp
import sys

if not __debug__:
    raise SystemExit('assertions required')
project = Path(os.environ['HY41_PROJECT'])
pin = Path(os.environ['VEGAJET_HY41_PIN'])
math = project/'gate/math_engine'
sys.path.insert(0,str(math/'tools'))
import gfx906 as isa

module = 'vj_hy41_stripe_index.hsaco'
stock = Path('stock-build')/module
full = Path('src-build')/module
addon = Path('vj_hy41_d02.hsaco')
sha = lambda p: sha256(p.read_bytes()).hexdigest()
assert sha(stock) == sha(pin/'mod'/module) == '158dc6b9158519a945a96bc73046200bf941257bff89c8b8a84872642d02eabf'
assert sha(full) == '6620aae0814294bc3a2db210e377934c1ff623f65963e44da4643b03a94a7371'
assert sha(addon) == 'e2d41201f29f20fb53fb5cb765c428e232e6bcd47442523e3977e2f81cb49778'
entries = []
for folder,digest in [('mod','343430e990d0e5542feb1836b6b69b8a226fb81c74b6f2f5b76a85178456412b'),
                      ('pmod','7ff6ddc89edc075954e2894af6dd49a7d9bb7bcd734ee90148082810829ecec5')]:
    manifest = pin/folder/'SHA256SUMS'
    assert sha(manifest)==digest
    files = set()
    for line in manifest.read_text().splitlines():
        digest,size,name = line.split()
        p = manifest.parent/name
        assert p.stat().st_size==int(size) and sha(p)==digest and p not in files
        files.add(p)
    assert files==set(manifest.parent.glob('*.hsaco'))
    entries.extend(sorted(files))
assert len(entries)==198
screen, refine, scan = ('vj_hy41_'+s for s in ('far_screen_rows','far_refine','stripe_scan'))
for p in entries:
    assert all((n+'.kd').encode() not in p.read_bytes() for n in (screen,refine))


def inspect(label,path):
    obj = isa.snapshot(path)  # decodes .text coverage, ELF, metadata, descriptors
    raw = path.read_bytes()
    header,_ = isa.tools(raw)
    _,base,text = isa.section(header,'.text','PROGBITS',raw)
    out = {}
    for k in obj['kernels']:
        name = k['name']
        off,size = k['text_address']-base,k['symbol_bytes']
        k['code_sha256'] = sha256(text[off:off+size]).hexdigest()
        assert 0<size<24576 and k['vgpr_count']<=64 and k['max_flat_workgroup_size']==256
        assert not any(k[x] for x in ('dynamic_stack','scratch_bytes','sgpr_spill_count','vgpr_spill_count'))
        assert k['kernarg_align']==8 and k['wavefront_size']==64
        assert k['kernarg_layout']==[{'.offset':0,'.size':k['kernarg_bytes'],'.value_kind':'by_value'}]
        print(label,name,size,k['kernarg_bytes'],k['vgpr_count'],k['sgpr_count'],k['lds_bytes'],k['code_sha256'])
        out[name]=k
    Path(label+'.json').write_text(json.dumps(obj,indent=2))
    return out


old = inspect('stock',stock)
new = inspect('full',full)
add = inspect('addon',addon)
assert len(old)==7 and set(add)=={screen,refine} and set(new)==set(old)|set(add)
for name,k in old.items():
    assert k['kernarg_layout']==new[name]['kernarg_layout']
    assert (k['code_sha256']!=new[name]['code_sha256'])==(name==scan)
for name,k in add.items():
    # The descriptor's relative entry address changes with placement.
    for field in k.keys()-{'text_address','text_section_bytes','descriptor_sha256'}:
        assert k[field]==new[name][field], (name,field)
assert add[screen]['opcode_histogram']['v_dot4_i32_i8']==32
assert not add[refine]['instruction_mix']['valu_dp4a'] and add[refine]['opcode_histogram']['v_fmac_f32_e32']==528
assert add[refine]['kernarg_layout']==old[scan]['kernarg_layout']


def gate(tree,paths,negative=None):
    r = sp.run([tree+'-build/module_gate',*paths],capture_output=True,text=True)
    print(tree, r.stdout.strip())
    assert r.returncode==(1 if negative else 0)
    assert (negative or f'GATE {len(paths)} modules, 0 refused: PASS') in r.stdout


gate('stock',entries)
gate('src',[full if p==pin/'mod'/module else p for p in entries])
gate('src',entries+[addon])
gate('stock',[addon],'not listed')
gate('stock',[full],'not listed')
for kind,data in [('short',addon.read_bytes()[:48]),('wrong-arch',addon.read_bytes()[:48]+b'\x30'+addon.read_bytes()[49:])]:
    fixture=Path(kind+'.hsaco')
    fixture.write_bytes(data)
    try:
        isa.snapshot(fixture)
    except ValueError as exc:
        print('expected rejection',kind,exc)
    else:
        raise ValueError(kind)
    if kind=='short':
        gate('src',[fixture],'REFUSED')

hw = math/'specs/hw/3x_mi50_gfx906.json'


def iron(label,path,name,grid,count,negative=(),baseline=None,actual=None):
    proposal = dict(verdict='PROVED',kernel_symbol=name,block_size=256,grid=grid,dispatches=count,
                    hw_sha256=sha(hw),hsaco_sha256=sha(path),kernarg_bytes=112 if name==screen else 152,
                    kernarg_align=8,max_vgpr=64,max_sgpr=102,max_text_bytes=24575,max_flat_load=0,
                    max_v_mul_lo_u32=0,max_lds_bytes=4096 if name==screen else 46660,min_waves_per_cu=4)
    args=[]
    if baseline:
        proposal['baseline_sha256']=sha(baseline)
        args=['--baseline-hsaco',baseline]
    contract=Path(label+'.contract.json')
    contract.write_text(json.dumps(proposal,indent=2))
    r=sp.run([sys.executable,'-B',math/'tools/iron_rule_compiler_gate.py','--hw',hw,'--proposal',contract,
              '--hsaco',path,'--actual-block','256','--actual-grid',str(actual or grid),
              '--actual-dispatches',str(count),*args],capture_output=True,text=True)
    Path(label+'.result.json').write_text(r.stdout)
    report=json.loads(r.stdout)
    print(label,report['verdict'],report['drift_items'])
    assert r.returncode==(2 if negative else 0) and not report['promotion_authorized']
    assert set(negative)<={item['metric'] for item in report['drift_items']}
    if not negative:
        assert report['verdict']=='VERIFIED_1TO1' and report['proof_source']=='explicit static contract only'


shapes=json.loads(Path('shapes.json').read_text())
for gx in sorted({s['screen_groups'] for s in shapes if s['screen_groups']}):
    iron('producer-'+str(gx),addon,screen,gx*256,1)
for width in range(1,5):
    iron('refine-'+str(width),addon,refine,60*256,width)
iron('bad-grid',addon,screen,320*256,1,['grid'],actual=319*256)
iron('stock-limit',stock,scan,60*256,4,['text_section_bytes'])
iron('replacement-drift',full,scan,60*256,4,['text_section_bytes','proof_bound_sync_change'],baseline=stock)
print('PASS additive static checks only; replacement NOT cleared')
