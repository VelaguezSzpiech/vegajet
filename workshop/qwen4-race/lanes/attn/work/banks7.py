# Out-of-place RMW comparison: real distinct source and destination allocations.
from pathlib import Path
w=Path('work')
s=(w/'gdn6.inc').read_text().split('extern "C" __global__')[0]
s=s.replace('uint64_t saved;', 'uint64_t saved, second;')
s=s.replace('Stage ? (D-1)*record_stride : 1', 'Stage && D>1 ? (D-1)*record_stride : 1')
s=s.replace('constexpr uint32_t length=(D-1)*record_stride;', 'constexpr uint32_t length=(D==1?1:D-1)*record_stride;')
s=s.replace('const uint32_t n=pos && (token>>2)==pos ? token&3u:0u;', '''const bool valid=pos && (token>>3)==pos;
    const uint32_t n=valid?token&(D-1):0u;
    const bool secondary=valid && (token&4u);''')
s=s.replace('float* S_head = VJ_GLOBAL_PTR(float, a.ssm_state) +','''float* dst_bank = VJ_GLOBAL_PTR(float, secondary?a.ssm_state:ka.second) +
                    (uint64_t(sid) * a.v_heads + hv) * (kLinHeadDim * kLinHeadDim);
    float* S_head = VJ_GLOBAL_PTR(float, secondary?ka.second:a.ssm_state) +''')
s=s.replace('float4* Srow = reinterpret_cast<float4*>(S_head +', 'float4* Srow = reinterpret_cast<float4*>(dst_bank +')
s=s.replace('*tag=commit?0u:((pos+1u)<<2)|(n+1u);', '*tag=((pos+1u)<<3)|(uint32_t(secondary!=commit)<<2)|(commit?0u:n+1u);')
with (w/'banks7.inc').open('w') as f,(w/'banks7.run').open('w') as r:
 f.write(s)
 for D in (1,2,4):
  for stage in range(1 if D==1 else 2):
   name=f'vj_q4_replay_bank_{D}_{stage}'
   f.write(f'extern "C" __global__ __launch_bounds__(1024) void {name}(ReplayKA a) {{replay_body<{D},{stage},true>(a);}}\n')
   r.write(f'RUN({name},{D})\n')
s=(w/'gdn6.cpp').read_text().replace('gdn6.inc','banks7.inc').replace('gdn6.run','banks7.run')
s=s.replace('state,xd,saved;', 'state,xd,saved,second;').replace('sid(M),pos(M)', 'second(M*H*16384,-999.f),sid(M),pos(M)')
s=s.replace('*(d-1)*record_stride','*(d==1?1:d-1)*record_stride')
s=s.replace('U tag=4*pos[m]+n;', 'U tag=8*pos[m]+n;')
s=s.replace('assert(n<d);if(!n)continue;assert((tag>>2)==pos[m]+1);','''assert(n<d);assert((tag>>3)==pos[m]+1);
            if(tag&4u)std::copy_n(second.data()+id*16384,16384,out.data()+id*16384);
            if(!n)continue;''')
s=s.replace('ptr(var.saved)}','ptr(var.saved),ptr(var.second)}').replace('ptr(b.saved)}','ptr(b.saved),ptr(b.second)}')
(w/'banks7.cpp').write_text('#include <algorithm>\n'+s)
