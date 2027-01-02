import re
def one(t,a,b,n=1):
    assert t.count(a)==n,(a[:110],t.count(a)); return t.replace(a,b)
H='stg/core/ds41_iq1m_tile.hpp';t=open(H).read()
t=one(t,'1 the Q5_K products, 2 the routed experts\n','1 the Q5_K products, 2 the routed experts, 4 the Q5_K products also in two planes\n')
t=one(t,'static uint64_t packed(uint64_t rows,uint64_t cols) { return rows/16*(cols/64)*vegajet::ds41_iq1m_tile::kPack64; }','static uint64_t packed(uint64_t rows,uint64_t cols,unsigned planes=1) { return rows/16*(cols/64)*(planes==2?2*vegajet::ds41_iq1m_tile::kPack32x2:vegajet::ds41_iq1m_tile::kPack64); }')
t=one(t,'        const uint64_t T=cap,O=own,A=attn_cap,P=ys_cap,W=wave_cap,E=engram_cap;\n','        const uint64_t T=cap,O=own,A=attn_cap,P=ys_cap,W=wave_cap,E=engram_cap; const unsigned pl=pack&4?2:1;\n')
for a in('packed(T,H)','packed(T,1024)','packed(E,2048)','packed(T,1280)','packed(A,3072)','packed(A,4096)'):
    n=t.count('take('+a+')')+t.count('take(3*'+a+')'); assert n,a
    t=t.replace('take('+a+')','take('+a[:-1]+',pl))').replace('take(3*'+a+')','take(3*'+a[:-1]+',pl))')
t=one(t,'d8_all=255 }; unsigned dot8=0;','d8_all=255 }; unsigned dot8=0,dot16=0; /* dot16: these shapes with 15-bit inputs in two planes, error about 1e-4 instead of 1e-2; goes before dot8 */')
t=one(t,'    // Place of the packed copy of input row x','    unsigned planes(const char* name) const { const unsigned z=d8_bit(name); return dot16&d8_q5k&z?2:dot8&z?1:0; }\n    // Place of the packed copy of input row x')
t=one(t,'uint64_t shadow(unsigned r,uint64_t x,unsigned xs,unsigned nc,uint64_t rows) const {','uint64_t shadow(unsigned r,uint64_t x,unsigned xs,unsigned nc,uint64_t rows,unsigned pl) const {')
t=one(t,'return m(r,q.to)+TileLayout::packed(first,nc); }','return pl==2 && !(at.pack&4)?0:m(r,q.to)+TileLayout::packed(first,nc,pl); }')
t=one(t,'uint64_t to,unsigned t,unsigned gz,unsigned gx,bool wait) {\n        const uint64_t one=TileLayout::packed(t,nc);','uint64_t to,unsigned t,unsigned gz,unsigned gx,bool wait,unsigned pl) {\n        const uint64_t one=TileLayout::packed(t,nc,pl);')
t=one(t,'return launch(b,r,"vj_ds41_tile_pack8",','return launch(b,r,pl==2?"vj_ds41_tile_pack16":"vj_ds41_tile_pack8",')
# dense
t=one(t,'''        if (dot8&d8_bit(name)) {
            if (type!=uint32_t(GgmlType::Q5_K) || (gz>1''','''        if (const unsigned pl=planes(name)) {
            if (type!=uint32_t(GgmlType::Q5_K) || (gz>1''')
t=one(t,'gz>1?uint64_t(gz-1)*(gx/xs)+t:t); if (!pack8(b,r,x,xs,nc,to,t,gz,gx,wait))','gz>1?uint64_t(gz-1)*(gx/xs)+t:t,pl); if (!pack8(b,r,x,xs,nc,to,t,gz,gx,wait,pl))')
t=one(t,'a.gx=uint32_t(TileLayout::packed(t,nc)/4); return launch(b,r,"vj_ds41_tile_q5d",','a.gx=uint32_t(TileLayout::packed(t,nc,pl)/4); return launch(b,r,pl==2?"vj_ds41_tile_q16":"vj_ds41_tile_q5d",')
t=one(t,'''        if (dot8&d8_bit(name)) {
            if (type!=uint32_t(GgmlType::Q5_K)) {''','''        if (const unsigned pl=planes(name)) {
            if (type!=uint32_t(GgmlType::Q5_K)) {''')
t=one(t,'const uint64_t to=shadow(r,x,xs,nc,t); if (!pack8(b,r,x,xs,nc,to,t,1,0,wait)) return false; a.x=to; return launch(b,r,"vj_ds41_tile_q5d_cut",','const uint64_t to=shadow(r,x,xs,nc,t,pl); if (!pack8(b,r,x,xs,nc,to,t,1,0,wait,pl)) return false; a.x=to; return launch(b,r,pl==2?"vj_ds41_tile_q16_cut":"vj_ds41_tile_q5d_cut",')
# jobs
t=one(t,'uint64_t x,uint64_t xs,unsigned type,bool& wait) {','uint64_t x,uint64_t xs,unsigned type,bool& wait,unsigned pl) {')
t=one(t,'shadow(r,x,unsigned(xs/4),nc,16);','shadow(r,x,unsigned(xs/4),nc,16,pl);')
t=one(t,'shadow(r,x+f*xs,unsigned(xs/4),nc,t),t,1,0,wait)','shadow(r,x+f*xs,unsigned(xs/4),nc,t,pl),t,1,0,wait,pl)')
for k in('dn','gu'):
    t=re.sub(r'if \(dot8&d8_bit\(name\.c_str\(\)\)\) \{ if \(!\(a\.x=pack_jobs\(([^;]*?),wait\)\)\) return false; return launch\(b,r,"vj_ds41_tile_q5d_'+k+'"',lambda m:'if (const unsigned pl=planes(name.c_str())) { if (!(a.x=pack_jobs('+m[1]+',wait,pl))) return false; return launch(b,r,pl==2?"vj_ds41_tile_q16_'+k+'":"vj_ds41_tile_q5d_'+k+'"',t)
assert t.count('q16_gu"')==1 and t.count('q16_dn"')==1
t=one(t,'shadow(r,x,unsigned(xs/4),nc,up16(end)); if (!pack8(b,r,x,unsigned(xs/4),nc,a.x,up16(end),1,0,wait))','shadow(r,x,unsigned(xs/4),nc,up16(end),1); if (!pack8(b,r,x,unsigned(xs/4),nc,a.x,up16(end),1,0,wait,1))')
t=one(t,'"gu_q1_0_d8","gu_iq1s_d8"}','"gu_q1_0_d8","gu_iq1s_d8","pack16","q16","q16_cut","q16_gu","q16_dn"}')
t=one(t,'    unsigned replay=0; bool more=false;','    unsigned nudge=0; // noise floor of a comparison: 1.. = flip the last bit of one input (another one per number) of every prompt row\n    unsigned replay=0; bool more=false;')
t=one(t,'                for (unsigned j=1;j<4;j++) std::copy_n(h,H,h+j*H); h[4*H]=1;','                if (nudge) { uint32_t v; float* q=h+(nudge*641)%H; std::memcpy(&v,q,4); v^=1; std::memcpy(q,&v,4); }\n                for (unsigned j=1;j<4;j++) std::copy_n(h,H,h+j*H); h[4*H]=1;')
open(H,'w').write(t)
f='stg/ops/kernels/vj_ds41_iq1m_tile_abi.hpp';u=open(f).read();j=u.index('constexpr unsigned kPackAhead');u=u[:j]+'constexpr uint32_t kPack32x2=1152; // two planes: bytes of 32 inputs of 16 tokens\n'+u[j:];open(f,'w').write(u)
open('stg/ops/kernels/vj_ds41_iq1m_tile_dot.hip','w').write(open('q16/dot.hip').read())
for f,g in(('stg/ops/kernels/hsaco_gates.txt',lambda n:f'vj_ds41_tile_{n} tiled\n'),):
    u=open(f).read();a='vj_ds41_tile_gu_iq1s_d8 tiled\n';assert u.count(a)==1;open(f,'w').write(u.replace(a,a+''.join(g(n) for n in('pack16','q16','q16_cut','q16_gu','q16_dn'))))
f='stg/core/kernarg_pointers.inc';u=open(f).read()
for l in re.findall(r'\{"vj_ds41_tile_(?:q5d|pack8).*\n',u): u=u.replace(l,l+l.replace('q5d','q16').replace('pack8','pack16'))
open(f,'w').write(u)
f='stg/cmake/hsaco_manifest.cmake';u=open(f).read();L=re.findall(r'vj_hsaco_register\(NAME vj_ds41_tile_(?:q5d|pack8)[^\n]*\n',u);assert len(L)==5,len(L)
for l in L: u=u.replace(l,l+l.replace('q5d','q16').replace('pack8','pack16').replace(' -DVJ_TD_H=1','').replace('-DVJ_TD_PART','-DVJ_TD_PLANES=2 -DVJ_TD_PART'))
open(f,'w').write(u)
# tool
f='stg/tools/iq_tile_prefill.cpp';t=open(f).read()
t=one(t,'dot8 && dot8<=255u;','dot8 && dot8<=0xfffffu && !(dot8&0xc000u) && !((dot8>>16) && (dot8&0xffffu));')
t=one(t,'// VJ_IQ_XDUMP=FILE:','// DOT8 bits 8-13: the same shapes in two planes (15 bits). DOT8 = N0000: no 8-bit products, the last bit of one input per prompt token flipped, the noise floor.\n// VJ_IQ_XDUMP=FILE:')
t=one(t,'pack8|=(q.dot8&63u?1u:0u)|(q.dot8&192u?2u:0u);','pack8|=(q.dot8&0x3f3fu?1u:0u)|(q.dot8&192u?2u:0u)|(q.dot8&0x3f00u?4u:0u);')
t=one(t,'ced.size()>12','ced.size()>16')
t=one(t,'step.card.dot8=dot8; step.card.dot8_launches=0;','step.card.dot8=dot8&255u; step.card.dot16=dot8>>8&63u; step.nudge=dot8>>16; step.card.dot8_launches=0;')
t=one(t,'step.replay=0; step.card.dot8=0; if (!ok) break;','step.replay=0; step.card.dot8=step.card.dot16=step.nudge=0; if (!ok) break;')
t=one(t,'(step.card.dot8_launches!=0)!=(dot8!=0)','(step.card.dot8_launches!=0)!=((dot8&0xffffu)!=0)')
open(f,'w').write(t)
# bounds test
f='stg/tests/test_iq_tile_bounds.cpp';t=open(f).read()
t=one(t,'at.pack=3; if (!at.set(cap))','at.pack=7; if (!at.set(cap))')
t=one(t,'t.card.at.pack=3;','t.card.at.pack=7;')
t=one(t,'t.card.dot8=mode==14?85u:mode>11?255u:0u;','t.card.dot8=mode==14?85u:mode>11?255u:0u; t.card.dot16=mode==14?42u:mode==13?33u:0u;')
t=one(t,'t.replay=0; t.card.dot8=0;','t.replay=0; t.card.dot8=t.card.dot16=0;')
a=t.index('        if (n=="pack8") {');b=t.index('        const bool gu=!n.compare(0,3,"gu_")')
s=t[a:b]; s='        const bool two=n=="pack16" || !n.compare(0,3,"q16"); const unsigned pl=two?2:1; if (two) n=n=="pack16"?"pack8":"q5d"+n.substr(3); // two planes: same rules, larger blocks\n'+re.sub(r'packed\(([^()]*?),(a|j)\.cols\)',r'packed(\1,\2.cols,pl)',s)
t=t[:a]+s+t[b:]
t=one(t,'sh=="pack8" || sh=="q5d" || sh=="q5d_cut" ||','sh=="pack8" || sh=="q5d" || sh=="q5d_cut" || sh=="pack16" || sh=="q16" || sh=="q16_cut" ||')
t=one(t,'(n=="pack8" || !n.compare(0,3,"q5d") ||','(n=="pack8" || n=="pack16" || !n.compare(0,3,"q5d") || !n.compare(0,3,"q16") ||')
open(f,'w').write(t)
