from pathlib import Path
s=Path('w4.hip').read_text()
s=s.replace('wd = make_srd(g.wd, g.rows * K / 16)','wd = make_srd(g.wd, g.rows * K / 8)').replace('(l & 31) * 2 + ((l & 32) * K / 16)','(l & 31) * 4 + ((l & 32) * K / 8)').replace('uint16_t d;', 'unsigned d;').replace('buf<uint16_t,0>(wd,ds_off,n*(K/16)+u*64)','buf<unsigned,0>(wd,ds_off,n*(K/8)+u*128)').replace('half(b.d)','half(uint16_t(b.d))')
s=s[:s.index('        int sum=0;')]+'''        const int sum=int(b.d)>>16;
''' +s[s.index('#pragma unroll\n        for(unsigned r=0;'):]
s=s[:s.index('                const unsigned a=x[k]')]+'''                unsigned ll=x[k],hh=x[k+4];
''' +s[s.index('                hi=__builtin'): ]
s=s.replace('lo=sum*8','lo=sum')
Path('wp.hip').write_text(s)
s=Path('bench.cpp').read_text().replace('for(int variant:{1,2})','for(int variant:{2})').replace('variant==2?"w"', 'variant==2?"p"')
s=s.replace('std::vector<int8_t> pq','std::vector<uint32_t> meta(r.size());std::vector<int8_t> pq')
s=s.replace('memcpy(&r[h],&new_sf,2);','memcpy(&r[h],&new_sf,2);meta[h]=r[h];').replace('full[ix]=q4;','full[ix]=q4;meta[h]+=uint32_t(q4*8)<<16;')
s=s.replace('oracle.seg[j].wd=low.seg[j].wd=(uint16_t*)put(r);','''oracle.seg[j].wd=(uint16_t*)put(r);low.seg[j].wd=(uint16_t*)put(meta);
        std::vector<uint8_t> a8(30*(K+K/8));
        sys.from_device(a8.data(),seg.xq,a8.size());
        for(unsigned m=0;m<30;++m)for(unsigned b=0;b<K;b+=32)for(unsigned t=0;t<16;t++){
          unsigned i=m*(K+K/8)+b+t;
          unsigned a=a8[i],c=a8[i+16];
          a8[i]=((a&15)|((c&15)<<4))^136;
          a8[i+16]=(a>>4)|(c&240);
        }
        low.seg[j].xq=(int8_t*)put(a8);''')
Path('packed.cpp').write_text(s)
