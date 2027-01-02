from pathlib import Path
import subprocess, msgpack, re
n = 0
for p in sorted(Path('hsaco').glob('*.hsaco')):
    def run(*cmd): return subprocess.check_output([*cmd, str(p)],text=True)
    code=run('$HOME/therock-7.12/lib/llvm/bin/llvm-objdump','-d','--mcpu=gfx906')
    assert not re.search(r'\b(?:s_bfe_[iu]64|flat_\w+)\b',code)
    size=int(re.search(r'^\.text\s+(\d+)',run('size','-A'),re.M)[1]); assert size <= 16384
    meta=msgpack.unpackb(bytes.fromhex(run('readelf','-n').split('description data: ')[1].strip()),raw=False)
    assert meta['amdhsa.target'].endswith('gfx906')
    for k in meta['amdhsa.kernels']:
        name=k['.name']; a=k['.args'][0]; h=k['.args'][1] if len(k['.args'])>1 else None; n+=1
        assert a['.offset']==0 and a['.value_kind']=='by_value'
        if h: assert h['.value_kind'].startswith('hidden_') and h['.offset']==a['.size']
        else: assert k['.kernarg_segment_size']==a['.size']
        assert not any(k[x] for x in ['.vgpr_spill_count','.sgpr_spill_count','.private_segment_fixed_size'])
        assert k['.vgpr_count']<=40 and k['.group_segment_fixed_size']<=12288
        print(name, 'object .text',size,'by_value',a['.size'],'hidden',h['.offset'] if h else None,'VGPR',k['.vgpr_count'],'LDS',k['.group_segment_fixed_size'])
print('PASS',n,'kernels')
