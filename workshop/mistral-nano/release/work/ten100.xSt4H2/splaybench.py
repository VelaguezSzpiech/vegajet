from pathlib import Path
src=Path('sph.cpp').read_text()
s=src.replace('if(seg.xd||seg.cols!=3072||N%8||seg.flags)die("tile input");','unsigned K=seg.cols;').replace('N*3072','N*K').replace('N*96','N*(K/32)').replace('u<192','u<K/16').replace('n*192','n*(K/16)').replace('u<96','u<K/32').replace('n*96','n*(K/32)')
s=s.replace('for(unsigned m:{18,20,24,30})for(unsigned variant=0;variant<12;variant++){','''if(up)outputs.resize(1);
   bool xd=a.seg[0].xd!=nullptr;
   for(unsigned m:{1,4,8,10,12,16,18,20,24,30})for(unsigned variant=0;variant<24;variant++){
      if(xd!=(variant>=12))continue;
      if(m<16&&a.seg[0].rows<87000&&m!=10)continue;
      if(m==1&&a.seg[0].rows<87000)continue;
      if(getenv("QUICK")&& (m<10||m==12))continue;
      if(getenv("PMC")&&m!=20&&m!=30)continue;''')
s=s.replace('unsigned rows=variant/4+4, splits=(variant&2)?8:4;','unsigned rows=variant%12/4+4,splits=1u<<(variant&3);').replace('spl2/v','sply1/v')
i=s.index('      int width=')
j=s.index('        auto b=id?',i)
s=s[:i]+'''      bool single=m>=8 && (up || (a.nseg==1&&m<=17&&!(xd&&m<=16&&a.seg[0].cols!=4096)));
      int width=m==17||(!xd&&m==18)||m<=12?6:8;
      auto tg=single?q.load("long20_vj_m5n_reg"+std::to_string(m)+".co","direct",modules):
              q.load("ship/long20_vj_m5n_grid"+std::string(xd?"":"f")+std::to_string(width)+".co","vj_m5n_grid",modules);
      auto run=[&](int id){
        if(!id&&single){
            auto b=a;b.seg[0].wg_end=b.seg[0].rows/8;
            q.dispatch(tg,b,true,b.seg[0].wg_end,1,1,512);return;
        }
'''+s[j:]
s=s.replace('q.dispatch(finish,b,true,endr,m);','if(splits>1)q.dispatch(finish,b,true,endr,m);')
Path('splaybench.cpp').write_text(s)
Path('splbuild').write_text(Path('spbuild').read_text().replace('sph','splaybench'))
Path('spljob').write_text('''set -eu
gpuq verify
export QUICK=1
exec ./splaybench ../wavesplit/group_*.bin
''')
Path('splrun').write_text(Path('sprun').read_text().replace('spsample.py','splsample.py').replace('60 --wait','120 --wait'))
Path('splsample.py').write_text(Path('sample.py').read_text().replace('job.sh','spljob'))
