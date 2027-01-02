from pathlib import Path
src=Path('thin.hip').read_text()
s=src.replace('if(blockIdx.y&&b<a->gate_wgs+a->router_wgs)return;', '').replace('unsigned first=(b/128)*8;', 'unsigned first=(b/128)*RB;').replace('router_wide_wg<8>(router,b%128,min(8u', 'router_wide_wg<RB>(router,b%128,min(unsigned(RB)')
s=s.replace('    const unsigned m0=blockIdx.y*4*R+w*R;\n    const unsigned n0=(blockIdx.x-base)*(64u*COLS);\n    if(m0>=a->m)return;', '''    constexpr unsigned COR=4*R;
    const unsigned m=a->m;
    unsigned order=blockIdx.x-base;
    unsigned wave=order*4+w;
    unsigned groups=(m+R-1)/R;
    unsigned nr=wave/groups,m0=(wave%groups)*R;
    const unsigned n0=nr*64;
    if(n0>=g.rows)return;
    const unsigned from=min(m0,m-R);''')
s=s.replace('g.xq+m0*qs','g.xq+from*qs').replace('(m0+r<a->m?r:0)*qs','r*qs').replace('if(m0+r<a->m){','if(from+r>=m0){').replace('[(m0+r)*g.y_stride','[(from+r)*g.y_stride')
s=s.replace('        uint4 xa[R],xb[R];float xs[R];','''        uint4 xa[R],xb[R];float xs[R];''')
s=s.replace('        VJ_SCHED_BARRIER();\n#pragma unroll\n        for(unsigned j=0;j<COLS;j++){\n            uint4 lo','''#if !LOW
        VJ_SCHED_BARRIER();
#endif
#pragma unroll
        for(unsigned j=0;j<COLS;j++){
            uint4 lo''')
s=s.replace('float acc[COLS][R]={};','float acc[COLS][R]={},aux[COLS][R]={};')
s=s.replace('int q=dot4(hi.w,a1.w,dot4(hi.z,a1.z,dot4(hi.y,a1.y,dot4(hi.x,a1.x,p))));','int q=dot4(hi.w,a1.w,dot4(hi.z,a1.z,dot4(hi.y,a1.y,dot4(hi.x,a1.x,TWODOT?0:p))));')
s=s.replace('                acc[j][r]=fmaf(float(q),dw*dx,acc[j][r]);','''                float v=dw*dx;
#if TWODOT
                aux[j][r]=fmaf(float(p),v,aux[j][r]);
#endif
                acc[j][r]=fmaf(float(q),v,acc[j][r]);
#if LOW
                if(r==2)VJ_SCHED_BARRIER();
#endif''')
s=s.replace(']=acc[j][r];', ']=TWODOT?aux[j][r]+acc[j][r]:acc[j][r];')
Path('adj.hip').write_text(s)
Path('tadj').write_text(Path('tune').read_text().replace('thin.hip','adj.hip').replace('"ROWS":[3,4,5],"COLS":[1,2],"PIPE":[0,1]','"ROWS":[3,4,5,6],"TWODOT":[0,1],"RB":[4,8],"PIPE":[0,1],"LOW":[1],"COLS":[1]'))
s=Path('screen.cpp').read_text().replace('for(unsigned m=10;m<=30;m++)for(unsigned variant:{0,1,4,5})','for(unsigned m:{12,16,17,20,24,30})for(unsigned variant=0;variant<32;variant++)').replace('thin/v0','adj1/v0').replace('col=1+(variant/2)%2','col=1').replace('b.router_wgs*=(m+7)/8;', 'unsigned rb=(variant&2)?8:4; b.router_wgs*=(m+rb-1)/rb;')
s=s.replace('b.seg[j].rows/(64*col)', '(b.seg[j].rows/64*((m+variant/8+2)/(variant/8+3))+3)/4').replace('unsigned batch=4*(3+variant/4);q.dispatch(direct,b,true,end,(m+batch-1)/batch);','q.dispatch(direct,b,true,end);')
Path('ascreen.cpp').write_text(s)
Path('abuild').write_text(Path('tab').read_text().replace('screen.cpp -o screen','ascreen.cpp -o ascreen'))
