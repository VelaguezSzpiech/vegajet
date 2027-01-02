from pathlib import Path
import re
s=Path('splay.hip').read_text()
i=s.index('    struct Weights')
j=s.index('    auto dot',i)
s=s[:i]+'''    const bool hi32=(l>=32 && n0+32<g.rows);
    const unsigned low=(l&31)*16+(hi32?K*32:0);
    const unsigned ds_off=(l&31)*2+(hi32?K*2:0);
    struct Weights { uint4 lo[1],hi[1];uint16_t d[1]; };
    auto load=[&](unsigned u){
        Weights b;
        b.lo[0]=buf<uint4,0>(wq,low,n0*K+u*1024);
        b.hi[0]=buf<uint4,0>(wq,low,n0*K+u*1024+512);
        b.d[0]=buf<uint16_t,0>(wd,ds_off,n0*(K>>4)+u*64);
        return b;
    };
'''+s[j:]
s=s.replace('if(from+r>=m0&&from+r<m&&n0+l<g.rows)','if(from+r>=m0&&from+r<m&&n0+l<g.rows)')
s=s.replace('    const unsigned K=GENERIC?g.cols:3072u,nb=K/32;', '    const unsigned K=GENERIC?g.cols:3072u,nb=K/32;')
s=s.replace('unsigned groups=(m+R-1)/R;','unsigned groups=(m+R-1)/R;')
Path('blocked.hip').write_text(s)
cmd=Path('tsplay').read_text().replace('splay.hip','blocked.hip').replace('-I"','-iquote"')
cmd=cmd.replace('[4,5,6]', '[2,3,4,5,6,8]')
Path('tblocked').write_text(cmd)
