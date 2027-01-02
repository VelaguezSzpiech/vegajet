from pathlib import Path
import re
s=Path('wave4/dense/vj_m5n_gemm_q8.hip').read_text()
orig=s
i=s.index('#ifdef M5N_GEMM_WIDE',s.index('}  // namespace\n',s.index('router_gemm_sk4_pp_core')))
head=s[:i]
smalls= re.findall(r'extern "C" __global__ __launch_bounds__\(128, 5\)\nvoid vj_m5n_gemm_q8_(?:wide|32x32)\w*\(const GemmQ8KA a\) \{[^}]+\}',s[i:])
assert len(smalls)==10,len(smalls)
for name in ['pr32','prwide']:
 body=[x for x in smalls if '_l2' not in x and ('_wide' in x)==('wide' in name)]
 content=('#define M5N_GEMM_WIDE 1\n' if 'wide' in name else '')+head+'\n'.join(body)+'\n'
 Path(name+'.hip').write_text(content+'} ')
 Path(name+'abi').write_text(''.join(re.search('void (vj_m5n_gemm_q8_\\w+)',x)[1]+'=72\n' for x in body))
 Path('t'+name).write_text(Path('tring').read_text().replace('mtpring.hip',name+'.hip').replace('ringabi',name+'abi').replace('flag=-I','flag=-iquote'))
