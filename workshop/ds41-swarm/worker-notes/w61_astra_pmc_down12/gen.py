from pathlib import Path
src=Path('kernel.in').read_text()
for name,op,fetch,close in [('wave','''#pragma nounroll
    for(unsigned o=0;o<n;o++) {''','fetch(a,activation_slot(own)*24+b+8*j)','}'),('panel','''#pragma nounroll
    for(unsigned start=0;start<n;start+=6) {
        unsigned tt=t;
        asm volatile("" : "+v"(tt));
        unsigned len=min(n-start,6u), loader=tt>>5, k=tt&31;
        if(loader<len && k<24) {
            unsigned slot=activation_slot(p.own[key][start+loader]);
            X x=fetch(a,mul(slot,24)+k);
            unsigned i=mul(loader,24)+k;
            panel->lo[i]=x.lo; panel->hi[i]=x.hi;
            panel->sc[i]=x.sc; panel->sum[i]=x.sum;
        }
        __syncthreads();
#pragma nounroll
        for(unsigned o=start;o<start+len;o++) {''','read_panel(panel,(o-start)*24+b+8*j)','''    }
        __syncthreads();
    }''')]:
 s=src.replace('@OPEN@',op).replace('@FETCH@',fetch).replace('@CLOSE@',close)
 if name=='panel':
  s=s.replace('template<bool S> VJ_V_DEV void tile','''struct Panel { uint4 lo[144],hi[144]; unsigned sc[144],sum[144]; };
VJ_V_DEV X read_panel(const Panel* p,unsigned i) {
    return {p->lo[i],p->hi[i],p->sc[i],p->sum[i]};
}
template<bool S> VJ_V_DEV void tile''').replace('unsigned key,unsigned row)', 'unsigned key,unsigned row,Panel* panel)').replace('__shared__ Plan p;', '__shared__ Plan p;\n    __shared__ Panel panel;').replace('(a,p,key,row);','(a,p,key,row,&panel);')
 Path(name+'.hip').write_text(s)
 import subprocess
 subprocess.run(['clang-format-18','-i','-style={BasedOnStyle: LLVM, IndentWidth: 4, ColumnLimit: 110, SortIncludes: Never}',name+'.hip'],check=True)
