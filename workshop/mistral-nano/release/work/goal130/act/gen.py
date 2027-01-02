from pathlib import Path
import os
for tag in ['q','p']:
 s=(Path(os.environ['S'])/'ops/kernels/m5n/vj_m5n_strip.hip' if tag=='q' else Path('../k/wp.hip')).read_text()
 start=s.index('    const unsigned qs = K + K / 8;')
 end=s.index('#else',start)
 part=s[start:end].replace('const unsigned qs = K + K / 8;', 'constexpr unsigned qs = 32;')
 if tag=='q':
  part=part.replace('u * 32);','u * 1152);').replace('xq + K + r * qs + u * 4','g.xq + 1024 + (from + r) * 4 + u * 1152')
 else:
  part=part.replace('xq+r*qs+u*32','xq+r*qs+u*1152').replace('xq+r*qs+K+u*4','g.xq+1024+(from+r)*4+u*1152')
 Path(tag+'.hip').write_text(s[:start]+part+s[end:])
bench=Path('../k/packed.cpp').read_text()
bench=bench.replace('auto packed=a,oracle=a,low=a;', 'auto packed=a,oracle=a,low=a,transposed=a;')
loc=bench.index('        for(unsigned m=0;m<30;++m)for(unsigned b=0;b<K;b+=32)')
bench=bench[:loc]+'''        auto tx=[&](auto &a8){
          std::vector<uint8_t> v(1152*96,0xab);
          for(unsigned u=0;u<96;u++)for(unsigned m=0;m<30;m++){
            memcpy(&v[1152*u+m*32], &a8[3456*m+u*32],32);
            memcpy(&v[1152*u+1024+m*4],&a8[3456*m+3072+u*4],4);
          }
          return (int8_t*)put(v);
        };
        transposed.seg[j]=seg;
        transposed.seg[j].xq=tx(a8);
''' +bench[loc:]
bench=bench.replace('low.seg[j].xq=(int8_t*)put(a8);','low.seg[j].xq=tx(a8);')
i=bench.index('   for(unsigned m:{20,30})')
j=bench.index('    double cos=',i)
t=Path('../k/tune.cpp').read_text()
bench=bench[:i]+'   if(!fixed)continue;\n'+t[t.index('   for(unsigned m:{15,20,30})'):t.index('    double cos=')]+bench[j:]
bench=bench.replace('for(int variant:{2})','for(int variant:{1,2})').replace('../goal130/k/','../goal130/act/').replace('checking?oracle:packed):packed;b.m=m;', 'checking?oracle:packed):(id?transposed:packed);b.m=m;')
Path('bench.cpp').write_text(bench)
