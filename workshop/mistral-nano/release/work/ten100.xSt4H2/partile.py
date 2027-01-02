from pathlib import Path
src=Path('thin.hip').read_text()
s=src.replace('float acc[COLS][R]={};','float acc[DIV][COLS][R]={};').replace('auto dot=[&](const Weights& b,unsigned u)','auto dot=[&](const Weights& b,unsigned u,unsigned slot)')
s=s.replace('                acc[j][r]=fmaf(float(q),dw*dx,acc[j][r]);','''                float v=dw*dx;
#if TWODOT
                acc[0][j][r]=fmaf(float(p),v,acc[0][j][r]);
                acc[1][j][r]=fmaf(float(q-p),v,acc[1][j][r]);
#else
                acc[slot][j][r]=fmaf(float(q),v,acc[slot][j][r]);
#endif''')
s=s.replace('int q=dot4(hi.w,a1.w,dot4(hi.z,a1.z,dot4(hi.y,a1.y,dot4(hi.x,a1.x,p))));','int q=dot4(hi.w,a1.w,dot4(hi.z,a1.z,dot4(hi.y,a1.y,dot4(hi.x,a1.x,TWODOT?0:p))));').replace('float(q-p)','float(q)')
i=s.index('#if PIPE')
j=s.index('#pragma unroll\n    for(unsigned r=0;',i)
s=s[:i]+'''#if PIPE
    auto b0=load(0),b1=load(1);
#pragma unroll 1
    for(unsigned u=0;u<94;u+=2){
        auto b2=load(u+2);
        VJ_SCHED_BARRIER();
        dot(b0,u,0);
        auto b3=load(u+3);
        VJ_SCHED_BARRIER();
        dot(b1,u+1,1);
        b0=b2;b1=b3;
    }
    dot(b0,94,0);
    dot(b1,95,1);
#else
#pragma unroll 1
    for(unsigned u=0;u<96;u+=2){
        auto b0=load(u),b1=load(u+1);
        VJ_SCHED_BARRIER();
        dot(b0,u,0);
        dot(b1,u+1,1);
    }
#endif
''' + s[j:]
s=s.replace(']=acc[j][r];', ']=acc[0][j][r]+acc[1][j][r];')
Path('par.hip').write_text(s)
Path('tpar').write_text(Path('tune').read_text().replace('thin.hip','par.hip').replace('"ROWS":[3,4,5],"COLS":[1,2],"PIPE":[0,1]','"ROWS":[2,3,4,5],"TWODOT":[0,1],"PIPE":[0,1],"DIV":[2],"COLS":[1]'))
s=Path('screen.cpp').read_text().replace('for(unsigned m=10;m<=30;m++)for(unsigned variant:{0,1,4,5})','for(unsigned m:{12,14,16,17,18,19,20,22,24,30})for(unsigned variant=0;variant<16;variant++)').replace('thin/v0','par1/v0').replace('col=1+(variant/2)%2','col=1').replace('4*(3+variant/4)','4*(2+variant/4)')
Path('pscreen.cpp').write_text(s)
Path('pbuild').write_text(Path('tab').read_text().replace('screen.cpp -o screen','pscreen.cpp -o pscreen'))
